"""Immutable AgentLab runtime overlay; only one sanitized task is mounted."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from agentlab.evals.swebench.harness import docker_client
from agentlab.evals.swebench.models import GenerationResult, WorkerRequest
from agentlab.storage._atomic import atomic_write_json


def source_digest(project: Path) -> str:
    digest = hashlib.sha256()
    paths = [project / "pyproject.toml", project / "uv.lock", *sorted((project / "agentlab").rglob("*.py"))]
    for path in paths:
        if any(part.startswith(".") for part in path.relative_to(project).parts):
            continue
        digest.update(str(path.relative_to(project)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_harness(root: Path, action: str, dataset: Path, instance_id: str, arch: str, output: Path, *, prediction: Path | None = None, timeout: int = 1800) -> dict:
    output.unlink(missing_ok=True)
    argv = [sys.executable, "-m", "agentlab.evals.swebench.harness", action, "--dataset", str(dataset.resolve()),
            "--instance-id", instance_id, "--arch", arch, "--output", str(output.resolve()), "--timeout", str(timeout)]
    if prediction is not None:
        argv += ["--prediction", str(prediction.resolve())]
    with (output.parent / f"{action}.log").open("w") as log:
        proc = subprocess.run(argv, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"官方框架 {action} 失败，详情：{output.parent / f'{action}.log'}")
    return json.loads(output.read_text())


class DockerBackend:
    def __init__(self, project: Path, root: Path) -> None:
        self.project, self.root = project, root
        self.client = None
        self._relay_runtimes: dict[str, dict] = {}

    def connect(self):
        if self.client is None:
            self.client = docker_client()
        self.client.ping()
        return self.client

    def close(self) -> None:
        if self.client is not None:
            self.client.close()

    def _build(self, context: Path, image: str, arch: str, log_path: Path) -> str:
        platform = "linux/amd64" if arch == "x86_64" else "linux/arm64"
        # BuildKit handles multi-stage copies across platforms on Docker Desktop;
        # the legacy SDK builder can lose content digests with containerd storage.
        (context / ".dockerignore").write_text("build.log\n")
        with log_path.open("w") as log:
            proc = subprocess.run(["docker", "buildx", "build", "--load", "--progress", "plain", "--platform", platform,
                                   "--tag", image, str(context)], stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"构建镜像失败，详情：{log_path}")
        return self.connect().images.get(image).id

    def prepare_runtime(self, arch: str) -> dict:
        import docker

        sha = source_digest(self.project)
        image = f"agentlab-swe-runtime:{arch}-{sha[:20]}"
        context = self.root / "runtime" / f"{arch}-{sha}"
        context.mkdir(parents=True, exist_ok=True)
        try:
            built = self.connect().images.get(image)
        except docker.errors.ImageNotFound:
            export = subprocess.run(["uv", "export", "--frozen", "--no-dev", "--no-emit-project"],
                                    cwd=self.project, check=True, capture_output=True, text=True)
            (context / "requirements.txt").write_text(export.stdout)
            for path in (self.project / "agentlab").rglob("*.py"):
                rel = path.relative_to(self.project)
                if any(part.startswith(".") for part in rel.parts):
                    continue
                target = context / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            (context / "Dockerfile").write_text("""FROM ghcr.io/astral-sh/uv:0.11.14 AS uv
FROM ubuntu:22.04
COPY --from=uv /uv /bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
RUN uv python install --install-dir /opt/agentlab/python 3.12.12
RUN uv venv --python /opt/agentlab/python/cpython-3.12.12-linux-$(uname -m)-gnu/bin/python3.12 /opt/agentlab/venv
COPY requirements.txt /tmp/requirements.txt
RUN uv pip install --python /opt/agentlab/venv/bin/python --require-hashes -r /tmp/requirements.txt
COPY agentlab /opt/agentlab/src/agentlab
""")
            self._build(context, image, arch, context / "build.log")
            built = self.client.images.get(image)
        return {"source_sha256": sha, "image": image, "image_id": built.id}

    def prepare_task(self, row: dict, arch: str, runtime: dict, dataset: Path, artifact: Path) -> dict:
        import docker

        artifact.mkdir(parents=True, exist_ok=True)
        if self.connect().images.get(runtime["image"]).id != runtime["image_id"]:
            raise RuntimeError("运行镜像与已冻结的 image ID 不匹配。")
        official = run_harness(self.root, "image", dataset, row["instance_id"], arch, artifact / "image.json")
        sha = hashlib.sha256((official["image_id"] + runtime["image_id"]).encode()).hexdigest()[:24]
        image = f"agentlab-swe-task:{sha}"
        try:
            built = self.connect().images.get(image)
        except docker.errors.ImageNotFound:
            context = artifact / "overlay"
            context.mkdir(exist_ok=True)
            (context / "Dockerfile").write_text(f"""FROM {runtime['image']} AS runtime
FROM {official['image']}
USER root
RUN apt-get update && apt-get install -y --no-install-recommends zsh ripgrep ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=runtime /opt/agentlab /opt/agentlab
ENV PYTHONPATH=/opt/agentlab/src
WORKDIR /testbed
RUN groupadd -g 10001 agentlab && useradd -m -u 10001 -g agentlab agentlab && chown -R agentlab:agentlab /testbed
USER agentlab
ENV HOME=/home/agentlab AGENTLAB_CONTAINER_SANDBOX=1
""")
            self._build(context, image, arch, artifact / "overlay-build.log")
            built = self.client.images.get(image)
        return {**official, "agent_image": image, "agent_image_id": built.id}

    def generate(self, request: WorkerRequest, image: dict, attempt: Path, key: str = "") -> GenerationResult:
        # The grading dataset, host home and Docker socket are never mounted.
        attempt.mkdir(parents=True, exist_ok=True)
        request_path = attempt / "request.json"
        output = attempt / "output"
        output.mkdir(exist_ok=True)
        output.chmod(0o777)  # Docker Desktop bind mount, writable by isolated UID.
        atomic_write_json(request_path, request.model_dump())
        container = None
        name = "agentlab-swe-" + hashlib.sha256(str(attempt.resolve()).encode()).hexdigest()[:20]
        network = relay = None
        worker_dispatched = False
        stage = "create_network"
        try:
            client = self.connect()
            network = client.networks.create(name + "-isolated", internal=True)
            # The transport can be repaired on resume without changing the
            # frozen solving Runtime. Freeze and record its own source/image ID.
            stage = "prepare_relay"
            if request.config.arch not in self._relay_runtimes:
                self._relay_runtimes[request.config.arch] = self.prepare_runtime(request.config.arch)
            relay_runtime = self._relay_runtimes[request.config.arch]
            atomic_write_json(attempt / "relay-runtime.json", relay_runtime)
            # check_only exercises the same relay startup without making any
            # inference request or supplying a real credential.
            stage = "start_relay"
            relay = client.containers.create(relay_runtime["image_id"],
                ["/opt/agentlab/venv/bin/python", "-m", "agentlab.evals.swebench.relay"],
                name=name + "-relay", network="bridge",
                user="10001:10001",
                platform="linux/amd64" if request.config.arch == "x86_64" else "linux/arm64",
                environment={"PYTHONPATH": "/opt/agentlab/src", "RELAY_API_KEY": key if not request.check_only else "preflight-dummy", "RELAY_PROVIDER": request.config.provider, "RELAY_MODEL": request.config.model},
                cap_drop=["ALL"], security_opt=["no-new-privileges:true"], mem_limit="256m")
            network.connect(relay, aliases=["model-relay"])
            relay.start()
            stage = "relay_health"
            ready = relay.exec_run(["/opt/agentlab/venv/bin/python", "-c",
                "import time,urllib.request\nfor _ in range(300):\n try: urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=1);break\n except OSError: time.sleep(0.1)\nelse: raise RuntimeError('relay not ready')"])
            if ready.exit_code:
                raise RuntimeError("隔离模型 API relay 启动失败：" + ready.output.decode(errors="replace")[-1000:])
            stage = "dispatch_worker"
            atomic_write_json(attempt / "launcher.json", {"stage": stage, "worker_dispatched": True})
            worker_dispatched = True
            container = self.connect().containers.run(image["agent_image_id"],
                ["/bin/bash", "-lc", "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && exec /opt/agentlab/venv/bin/python -m agentlab.evals.swebench.worker --request /request.json --output /output"],
                name=name, detach=True, platform="linux/amd64" if request.config.arch == "x86_64" else "linux/arm64",
                network=network.name,
                environment={"AGENTLAB_SWEBENCH_WORKER": "1", "AGENTLAB_EVAL_API_KEY": "isolated-relay", "AGENTLAB_EVAL_BASE_URL": "http://model-relay:8080/v1"},
                volumes={str(request_path.resolve()): {"bind": "/request.json", "mode": "ro"}, str(output.resolve()): {"bind": "/output", "mode": "rw"}},
                cap_drop=["ALL"], security_opt=["no-new-privileges:true"], pids_limit=512, mem_limit="6g", shm_size="1g")
            container.wait(timeout=request.config.agent_timeout + 120)
            result_path = output / "generation.json"
            if not result_path.exists():
                raise RuntimeError(f"worker 未生成结果，详情：{attempt / 'worker.log'}")
            return GenerationResult.model_validate_json(result_path.read_text())
        except Exception as exc:
            error = str(exc).replace(key, "[REDACTED]") if key else str(exc)
            atomic_write_json(attempt / "launcher.json", {"stage": stage, "worker_dispatched": worker_dispatched, "error": error})
            if not worker_dispatched:
                result = GenerationResult(instance_id=request.task.instance_id, status="error", stop_reason="infrastructure_error",
                    error=f"Launcher {stage}: {error}", usage={"usage_known": True}, behavior={"infrastructure_error": True})
                atomic_write_json(output / "generation.json", result.model_dump())
                return result
            raise
        finally:
            if container is not None:
                try:
                    container.stop(timeout=10)
                    log = container.logs().decode(errors="replace")
                    (attempt / "worker.log").write_text(log.replace(key, "[REDACTED]") if key else log)
                finally:
                    container.remove(force=True)
            if relay is not None:
                try:
                    relay.stop(timeout=5)
                    (attempt / "relay.jsonl").write_text(relay.logs().decode(errors="replace").replace(key, "[REDACTED]") if key else relay.logs().decode(errors="replace"))
                finally:
                    relay.remove(force=True)
            if network is not None:
                network.remove()
