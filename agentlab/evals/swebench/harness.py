"""Official SWE-bench APIs run in a subprocess with an isolated log directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

from agentlab.storage._atomic import atomic_write_json


LEGACY_PIP_TAG = "agentlab-pip-lt25-v1"
PYTHON_ENV_POLICY = "agentlab-python-env-v2"


def compatible_python_spec(spec, client, root: Path):
    """Repair incompatible dependencies in archived Python environments.

    Only dependencies change. The official scripts, repository, test patch and
    scoring lists remain intact. Both solving and grading consume this image.
    A pip constraint also protects the grader's later editable reinstall.
    """
    if spec.language != "py":
        return spec, None
    base = client.images.get(spec.instance_image_key)
    probe_code = """import ctypes, json
try:
    from importlib.metadata import version, PackageNotFoundError
except ImportError:
    from pkg_resources import get_distribution, DistributionNotFound
    def version(package):
        return get_distribution(package).version
    PackageNotFoundError = DistributionNotFound
versions = {}
for package in ('numpy', 'pytest', 'vtk'):
    try: versions[package] = version(package)
    except PackageNotFoundError: versions[package] = None
versions['missing_libgl'] = False
if versions['vtk']:
    try: ctypes.CDLL('libGL.so.1')
    except OSError: versions['missing_libgl'] = True
print(json.dumps(versions))
"""
    probe = client.containers.run(base.id, ["/opt/miniconda3/envs/testbed/bin/python", "-c", probe_code],
        remove=True, network_disabled=True, mem_limit="256m", platform=spec.platform)
    versions = json.loads(probe)
    requirements = []
    if versions['numpy'] and int(versions['numpy'].split('.')[0]) >= 2:
        requirements.append('numpy<2')
    # pytest 8 removed the historical nose-style setup/teardown protocol.
    if versions['pytest'] and int(versions['pytest'].split('.')[0]) >= 8:
        requirements.append('pytest<8')
    missing_gl = versions['missing_libgl']
    if not requirements and not missing_gl:
        return spec, None
    tag = f"{PYTHON_ENV_POLICY}-{base.id.removeprefix('sha256:')[:16]}"
    # A locally derived image is already complete. A distinct namespace makes
    # the official harness consume it directly, without demanding local copies
    # of the remote original's intermediate environment images.
    compatible = replace(spec, namespace="agentlab-compat", instance_image_tag=tag)
    metadata = {"policy": PYTHON_ENV_POLICY, "base_image": spec.instance_image_key,
                "base_image_id": base.id, "original_numpy": versions['numpy'],
                "original_pytest": versions['pytest'], "installed_vtk": versions['vtk'],
                "constraints": requirements, "missing_libgl": missing_gl}
    import docker
    try:
        client.images.get(compatible.instance_image_key)
    except docker.errors.ImageNotFound:
        context = root / "environment_compat" / tag
        context.mkdir(parents=True, exist_ok=True)
        # BuildKit treats a bare image ID in FROM as a registry name. Give the
        # frozen local image a content-addressed alias instead.
        base_alias = f"agentlab-swe-compat-base:{base.id.removeprefix('sha256:')}"
        base.tag(base_alias)
        (context / "constraints.txt").write_text(''.join(r + '\n' for r in requirements))
        lines = [f"FROM {base_alias}", "USER root"]
        if requirements:
            lines += ["COPY constraints.txt /opt/agentlab-swebench/constraints.txt",
                      "ENV PIP_CONSTRAINT=/opt/agentlab-swebench/constraints.txt",
                      "RUN /opt/miniconda3/envs/testbed/bin/python -m pip install --no-cache-dir " +
                      ' '.join(f"'{r}'" for r in requirements)]
        if missing_gl:
            lines += ["RUN apt-get -o Acquire::Retries=3 update && DEBIAN_FRONTEND=noninteractive "
                      "apt-get -o Acquire::Retries=3 install -y --no-install-recommends libgl1 libxrender1 "
                      "&& rm -rf /var/lib/apt/lists/*"]
        (context / "Dockerfile").write_text('\n'.join(lines) + '\n')
        with (context / "build.log").open("w") as log:
            proc = subprocess.run(["docker", "buildx", "build", "--load", "--progress", "plain",
                "--platform", "linux/amd64" if spec.arch == "x86_64" else "linux/arm64", "--tag", compatible.instance_image_key, str(context)],
                stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"历史 Python 依赖兼容镜像构建失败：{context / 'build.log'}")
        client.images.get(compatible.instance_image_key)
    return compatible, metadata


def legacy_editable_spec(spec):
    """Keep historical editable installs usable without changing source/tests.

    New conda environments otherwise pick pip 25.3+, which removed the legacy
    setup.py develop fallback. Use a distinct image tag, never an official tag.
    """
    if getattr(spec, "language", None) != "py" or not any(
        "pip install -e " in line or "pip install --editable " in line
        for line in spec.repo_script_list
    ):
        return None
    lines = list(spec.repo_script_list)
    try:
        index = lines.index("conda activate testbed") + 1
    except ValueError:
        return None
    lines.insert(index, 'python -m pip install "pip<25"')
    return replace(spec, repo_script_list=lines, instance_image_tag=LEGACY_PIP_TAG)


def docker_client():
    import docker

    if os.getenv("DOCKER_HOST"):
        return docker.from_env(timeout=120)
    # Docker Desktop contexts on macOS do not always expose /var/run/docker.sock.
    endpoint = subprocess.run(["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
                              check=True, capture_output=True, text=True).stdout.strip()
    return docker.DockerClient(base_url=endpoint, timeout=120)


def ensure_image(row: dict, arch: str, client):
    import docker
    from swebench.harness.docker_build import build_instance_images
    from swebench.harness.test_spec.test_spec import make_test_spec

    remote = make_test_spec(row, namespace="swebench", arch=arch)
    local = make_test_spec(row, arch=arch)
    compatible = legacy_editable_spec(local)
    for spec in (remote, local, compatible):
        if spec is None:
            continue
        try:
            client.images.get(spec.instance_image_key)
            return spec
        except docker.errors.ImageNotFound:
            pass
    try:
        client.images.pull(remote.instance_image_key, platform=remote.platform)
        return remote
    except docker.errors.APIError as exc:
        # Public dev images may be missing or blocked by a registry mirror.
        print(f"远程评测镜像不可用（HTTP {exc.status_code}），改用官方脚本本地构建。", flush=True)
    local = compatible or local
    build_instance_images(client, [local], max_workers=1)
    client.images.get(local.instance_image_key)  # failures are never a pass
    return local


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["image", "grade"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--arch", choices=["x86_64", "arm64"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prediction", type=Path)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    rows = json.loads(args.dataset.read_text())
    row = next(row for row in rows if row["instance_id"] == args.instance_id)
    client = docker_client()
    try:
        spec = ensure_image(row, args.arch, client)
        spec, compatibility = compatible_python_spec(spec, client, Path("logs"))
        image = client.images.get(spec.instance_image_key)
        if args.action == "image":
            result = {"image": spec.instance_image_key, "image_id": image.id, "arch": args.arch,
                      "build_compatibility": "pip<25 before editable install" if spec.instance_image_tag == LEGACY_PIP_TAG else None,
                      "environment_compatibility": compatibility}
        else:
            from swebench.harness.run_evaluation import run_instance
            prediction = json.loads(args.prediction.read_text())
            # The official grader caches by run_id. Different patches or images
            # must therefore use different IDs, even when rerun in the same folder.
            digest = hashlib.sha256((json.dumps(prediction, sort_keys=True) + image.id + json.dumps(row, sort_keys=True)).encode()).hexdigest()[:20]
            grade_id = f"grade-{digest}"
            outcome = run_instance(spec, prediction, rm_image=False, force_rebuild=False, client=client,
                                   run_id=grade_id, timeout=args.timeout)
            report = Path("logs/run_evaluation") / grade_id / prediction["model_name_or_path"].replace("/", "__") / args.instance_id / "report.json"
            # Use the official report, rather than the agent's completion text.
            if not report.exists():
                raise RuntimeError(f"官方评分未生成 report.json：{outcome}")
            grading = json.loads(report.read_text())[args.instance_id]
            result = {"resolved": grading["resolved"], "grade_id": grade_id, "report_path": str(report.resolve()), "report": grading,
                      "image": spec.instance_image_key, "image_id": image.id, "environment_compatibility": compatibility}
        atomic_write_json(args.output, result)
    finally:
        client.close()


if __name__ == "__main__":
    main()
