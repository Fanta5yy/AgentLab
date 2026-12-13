from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from agentlab.core.models import UsageInfo
from agentlab.evals.cli import app
from agentlab.evals.swebench import runner as runner_module
from agentlab.evals.swebench import worker
from agentlab.evals.swebench.data import data_digest, load_dev
from agentlab.evals.swebench.models import GenerationResult, RunConfig, Task, WorkerRequest, estimated_cost
from agentlab.evals.swebench.runner import SwebenchRunner
from agentlab.providers.base import ToolCall
from agentlab.storage._atomic import atomic_write_json
from tests.conftest import FakeProvider, FakeTurn, init_git_repo


def rows() -> list[dict]:
    return [{"instance_id": f"repo__repo-{i}", "repo": "repo/repo", "base_commit": "a" * 40, "problem_statement": "Fix bug",
             "version": "1", "patch": "REFERENCE_SOLUTION_SECRET", "test_patch": "HELD_OUT_TEST_SECRET", "FAIL_TO_PASS": "[]", "PASS_TO_PASS": "[]"} for i in range(23)]


class FakeBackend:
    def __init__(self):
        self.calls = []

    def prepare_runtime(self, arch):
        return {"image": "runtime", "image_id": "sha-runtime", "source_sha256": "source"}

    def prepare_task(self, row, arch, runtime, dataset, artifact):
        return {"agent_image_id": "sha-worker"}

    def generate(self, request, image, attempt, key=""):
        self.calls.append(request)
        encoded = request.model_dump_json()
        assert "REFERENCE_SOLUTION_SECRET" not in encoded
        assert "HELD_OUT_TEST_SECRET" not in encoded
        assert "fake-private-key" not in encoded
        return GenerationResult(instance_id=request.task.instance_id, status="generated", stop_reason="paused_token_budget",
                                patch="diff --git a/a.py b/a.py\n", usage={"input_tokens": 100, "output_tokens": 20, "cache_hit_tokens": 50, "usage_known": True})


@pytest.fixture
def harness(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "agentlab").mkdir()
    (project / "pyproject.toml").write_text("project")
    (project / "uv.lock").write_text("lock")
    backend = FakeBackend()
    work = SwebenchRunner(project, backend=backend, emit=lambda *_: None)
    monkeypatch.setattr(runner_module, "load_dev", lambda _: rows())
    monkeypatch.setattr(work, "require_key", lambda _: "fake-private-key")
    monkeypatch.setattr(runner_module, "run_harness", lambda *_a, **_k: {"resolved": True, "report_path": "official-report.json"})
    return work, backend


def test_dev_cache_is_revision_and_content_checked(tmp_path):
    from agentlab.evals.swebench.models import DATASET, REVISION

    atomic_write_json(tmp_path / "dataset.json", {"dataset": DATASET, "revision": REVISION, "split": "dev", "sha256": data_digest(rows()), "rows": rows()})
    assert len(load_dev(tmp_path)) == 23
    snapshot = json.loads((tmp_path / "dataset.json").read_text())
    snapshot["rows"][0]["test_patch"] = "changed"
    atomic_write_json(tmp_path / "dataset.json", snapshot)
    with pytest.raises(ValueError, match="校验失败"):
        load_dev(tmp_path)


def test_overlapping_prepare_keeps_each_dataset_snapshot(harness, monkeypatch):
    work, backend = harness
    snapshots = set()
    nested = False

    def prepare_task(row, arch, runtime, dataset, artifact):
        nonlocal nested
        snapshots.add(dataset)
        before = dataset.read_bytes()
        if not nested:
            nested = True
            work.prepare(RunConfig(instance_ids=[rows()[1]["instance_id"]]), images=True)
        # Simulate the delayed Harness read after another prepare has written.
        assert dataset.read_bytes() == before
        assert row["instance_id"] in {item["instance_id"] for item in json.loads(before)}
        return {"agent_image_id": "sha-worker"}

    monkeypatch.setattr(backend, "prepare_task", prepare_task)
    work.prepare(RunConfig(), images=True)
    assert sorted(len(json.loads(path.read_text())) for path in snapshots) == [1, 23]


def test_resume_does_not_call_model_again_and_grades_budget_stopped_patch(harness):
    work, backend = harness
    run_id = work.create_run(RunConfig(input_price=1, cache_price=0.1, output_price=2), limit=2)
    first = work.execute(run_id)
    resumed = work.execute(run_id)
    assert len(backend.calls) == 2
    assert first["resolved"] == resumed["resolved"] == 2
    assert first["results"] == resumed["results"]
    assert resumed["total"] == 2 and resumed["full_dev_count"] == 23
    assert resumed["generation_attempts"] == 2
    assert resumed["input_tokens"] == 200
    assert resumed["estimated_cost_usd"] == pytest.approx(0.00019)
    assert len((work.run_path(run_id) / "predictions.jsonl").read_text().splitlines()) == 2
    assert "fake-private-key" not in (work.run_path(run_id) / "manifest.json").read_text()


def test_failed_grading_retries_without_paid_generation(harness, monkeypatch):
    work, backend = harness
    def unavailable(*_a, **_k):
        raise RuntimeError("Docker unavailable")
    monkeypatch.setattr(runner_module, "run_harness", unavailable)
    run_id = work.create_run(RunConfig(), limit=1)
    assert work.execute(run_id)["errors"] == 1
    monkeypatch.setattr(runner_module, "run_harness", lambda *_a, **_k: {"resolved": False})
    summary = work.execute(run_id, grade_only=True)
    assert len(backend.calls) == 1
    assert summary["errors"] == 0 and summary["unresolved"] == 1


def test_interruption_requires_explicit_retry_and_preserves_unknown_spend(harness):
    work, backend = harness
    run_id = work.create_run(RunConfig(input_price=1, output_price=2), limit=1)
    attempt = work.run_path(run_id) / "instances/repo__repo-0/attempts/1"
    attempt.mkdir(parents=True)
    atomic_write_json(attempt / "started.json", {"started_at": "yesterday"})
    skipped = work.execute(run_id)
    assert not backend.calls
    assert skipped["errors"] == 1 and skipped["unknown_usage_attempts"] == 1
    retried = work.execute(run_id, retry_errors=True)
    assert len(backend.calls) == 1
    assert retried["resolved"] == 1 and retried["generation_attempts"] == 2
    assert retried["estimated_cost_usd"] is None
    assert (attempt / "generation.json").exists()


def test_generation_recovered_from_worker_output_after_host_crash(harness):
    work, backend = harness
    run_id = work.create_run(RunConfig(), limit=1)
    attempt = work.run_path(run_id) / "instances/repo__repo-0/attempts/1"
    attempt.mkdir(parents=True)
    atomic_write_json(attempt / "started.json", {})
    atomic_write_json(attempt / "output/generation.json", GenerationResult(instance_id="repo__repo-0", status="generated", patch="a patch").model_dump())
    assert work.execute(run_id)["resolved"] == 1
    assert not backend.calls


def test_late_worker_output_supersedes_host_interruption_diagnosis(harness):
    work, backend = harness
    run_id = work.create_run(RunConfig(), limit=1)
    attempt = work.run_path(run_id) / "instances/repo__repo-0/attempts/1"
    attempt.mkdir(parents=True)
    atomic_write_json(attempt / "started.json", {})
    assert work.execute(run_id)["errors"] == 1
    atomic_write_json(attempt / "output/generation.json", GenerationResult(instance_id="repo__repo-0", status="generated", patch="a patch").model_dump())
    assert work.execute(run_id)["resolved"] == 1
    assert not backend.calls


def test_explicit_retry_never_regenerates_an_already_resolved_partial_patch(harness):
    work, backend = harness
    run_id = work.create_run(RunConfig(), limit=1)
    attempt = work.run_path(run_id) / "instances/repo__repo-0/attempts/1"
    attempt.mkdir(parents=True)
    atomic_write_json(attempt / "generation.json", GenerationResult(instance_id="repo__repo-0", status="error", patch="a valid partial patch").model_dump())
    assert work.execute(run_id)["resolved"] == 1
    assert work.execute(run_id, retry_errors=True)["resolved"] == 1
    assert not backend.calls


def test_reporting_keeps_missing_and_empty_patches_in_denominator(harness):
    work, backend = harness
    run_id = work.create_run(RunConfig(), limit=3)
    case = work.run_path(run_id) / "instances/repo__repo-0"
    case.mkdir(parents=True)
    generation = GenerationResult(instance_id=case.name, status="generated")
    work.grade_case(work.run_path(run_id), RunConfig(), rows()[0], case, generation)
    report = work.write_report(run_id)
    assert report["total"] == 3 and report["unresolved"] == 1 and report["pending"] == 2
    assert report["resolved"] == 0
    with pytest.raises(ValueError):
        work.run_path("../../somewhere")


def test_patch_export_includes_staged_untracked_and_binary_without_changing_index(tmp_path):
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (tmp_path / "a.py").write_text("before\n")
    git("add", ".")
    git("-c", "user.name=Eval", "-c", "user.email=eval@example.invalid", "commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    (tmp_path / "a.py").write_text("staged\n")
    git("add", "a.py")
    before_index = (tmp_path / ".git/index").read_bytes()
    (tmp_path / "new.bin").write_bytes(b"\x00\x01new")
    (tmp_path / ".agentlab").mkdir()
    (tmp_path / ".agentlab/internal").write_text("private state")
    patch = worker.collect_patch(tmp_path, base)
    assert "staged" in patch and "GIT binary patch" in patch and "new.bin" in patch
    assert ".agentlab" not in patch
    assert (tmp_path / ".git/index").read_bytes() == before_index


@pytest.mark.asyncio
async def test_worker_runs_real_agent_and_exports_fix(tmp_path, monkeypatch):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "bug.py").write_text("value = 1\n")
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    subprocess.run(["git", "add", "."], cwd=workspace, check=True)
    subprocess.run(["git", "-c", "user.name=Eval", "-c", "user.email=eval@example.invalid", "commit", "-qm", "base"], cwd=workspace, check=True)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
    task = Task(instance_id="repo__repo-1", repo="repo/repo", base_commit=base, problem_statement="Set value to 2")
    monkeypatch.setattr(worker, "ensure_container", lambda _: None)
    monkeypatch.setattr(worker, "pin_target_environment", lambda _: None)
    provider = FakeProvider([
        FakeTurn(tool_calls=[ToolCall("read", "Read", {"file_path": str(workspace / "bug.py")})], usage=UsageInfo(input_tokens=3)),
        FakeTurn(tool_calls=[ToolCall("edit", "Edit", {"file_path": str(workspace / "bug.py"), "old_string": "value = 1", "new_string": "value = 2"})], usage=UsageInfo(input_tokens=3)),
        FakeTurn(content="Fixed.", usage=UsageInfo(input_tokens=10, output_tokens=5)),
    ], verification_turns=[FakeTurn(content='{"status":"complete","reason":"done"}', usage=UsageInfo(input_tokens=1))])
    output = tmp_path / "output"
    result = await worker.run_worker(WorkerRequest(task=task, config=RunConfig()), output, workspace=workspace, provider=provider)
    assert result.status == "generated", result.error
    assert result.stop_reason == "success"
    assert "+value = 2" in result.patch
    assert result.usage["output_tokens"] == 5
    assert (output / "generation.json").exists()
    schemas = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
    assert {"Agent", "EnterPlanMode", "TaskCreate"} <= schemas
    assert not schemas.intersection({"web_search", "web_fetch", "AskUserQuestion"})
    assert provider.verification_requests
    assert "REFERENCE_SOLUTION_SECRET" not in json.dumps(provider.requests)


def test_worker_refuses_host_bypass_and_cost_never_assumes_unknown_usage(tmp_path):
    with pytest.raises(RuntimeError, match="只能在隔离"):
        worker.ensure_container(tmp_path)
    assert estimated_cost({"usage_known": False, "input_tokens": 10}, RunConfig(input_price=1, output_price=2)) is None
    assert estimated_cost({"input_tokens": 10}, RunConfig()) is None


def bounded_config(**overrides):
    return RunConfig(currency="CNY", input_price=2, cache_price=0.04, output_price=8,
                     price_source="official price checked for this test", **overrides)


def test_run_budget_stops_before_next_paid_attempt_and_reports_currency(harness):
    work, backend = harness
    run_id = work.create_run(bounded_config(max_cost=0.001, max_run_cost=0.0011), limit=2)
    report = work.execute(run_id)
    assert len(backend.calls) == 1
    assert report["total"] == 2 and report["pending"] == 1
    assert report["currency"] == "CNY" and report["estimated_cost_usd"] is None
    assert report["estimated_cost"] == pytest.approx(0.000262)
    assert "CNY" in (work.run_path(run_id) / "report.md").read_text()


def test_unknown_usage_freezes_remaining_paid_attempts(harness, monkeypatch):
    work, backend = harness
    original = backend.generate
    def unknown(*args, **kwargs):
        result = original(*args, **kwargs)
        result.usage["usage_known"] = False
        return result
    monkeypatch.setattr(backend, "generate", unknown)
    run_id = work.create_run(bounded_config(max_cost=1, max_run_cost=30), limit=2)
    report = work.execute(run_id)
    assert len(backend.calls) == 1
    assert report["pending"] == 1 and report["unknown_usage_attempts"] == 1
    assert report["estimated_cost"] is None


def test_small_batches_resume_without_repeating_paid_generation(harness):
    work, backend = harness
    run_id = work.create_run(RunConfig(max_new_attempts=1, stop_on_failure=True), limit=3)
    first = work.execute(run_id)
    assert len(backend.calls) == 1 and first["pending"] == 2
    second = work.execute(run_id)
    assert len(backend.calls) == 2 and second["pending"] == 1
    third = work.execute(run_id)
    assert len(backend.calls) == 3 and third["resolved"] == 3


def test_failure_checkpoint_stops_before_spending_on_remaining_tasks(harness, monkeypatch):
    work, backend = harness
    monkeypatch.setattr(runner_module, "run_harness", lambda *_a, **_k: {"resolved": False})
    run_id = work.create_run(RunConfig(stop_on_failure=True), limit=3)
    report = work.execute(run_id)
    assert len(backend.calls) == 1
    assert report["unresolved"] == 1 and report["pending"] == 2


def test_agent_checkout_has_no_future_git_objects(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "a.py").write_text("value = 1\n")
    init_git_repo(workspace)
    def git(*args, check=True):
        return subprocess.run(["git", *args], cwd=workspace, check=check, capture_output=True, text=True)
    base = git("rev-parse", "HEAD").stdout.strip()
    (workspace / "a.py").write_text("value = 2\n")
    git("add", ".")
    git("commit", "-qm", "future reference fix")
    future = git("rev-parse", "HEAD").stdout.strip()
    git("checkout", "--detach", base)

    worker.isolate_git_history(workspace, base)

    assert git("rev-parse", "HEAD").stdout.strip() == base
    assert git("cat-file", "-e", future, check=False).returncode != 0
    assert git("log", "--format=%H", "--all").stdout.splitlines() == [base]
    assert git("status", "--porcelain").stdout == ""
    (workspace / "a.py").write_text("value = 3\n")
    patch = worker.collect_patch(workspace, base)
    assert "-value = 1" in patch and "+value = 3" in patch
    assert "value = 2" not in patch


@pytest.mark.parametrize("kwargs", [
    {"max_cost": 1},
    {"max_cost": 1, "max_run_cost": 30},
    {"max_cost": 1, "max_run_cost": 0.5, "input_price": 2, "output_price": 8, "price_source": "official"},
])
def test_cost_limits_require_complete_prices_and_paired_budgets(kwargs):
    with pytest.raises(ValueError):
        RunConfig(**kwargs)


def test_registry_proxy_error_falls_back_to_official_local_image(monkeypatch):
    docker = pytest.importorskip("docker")
    builds = pytest.importorskip("swebench.harness.docker_build")
    specs = pytest.importorskip("swebench.harness.test_spec.test_spec")
    from agentlab.evals.swebench.harness import ensure_image

    remote = SimpleNamespace(instance_image_key="remote", platform="linux/amd64")
    local = SimpleNamespace(instance_image_key="local", platform="linux/amd64")
    built = []
    monkeypatch.setattr(specs, "make_test_spec", lambda row, **kwargs: remote if kwargs.get("namespace") else local)
    monkeypatch.setattr(builds, "build_instance_images", lambda client, instances, **kwargs: built.extend(instances))
    def get(name):
        if name == "local" and built:
            return object()
        raise docker.errors.ImageNotFound("missing")
    def pull(*args, **kwargs):
        raise docker.errors.APIError("public registry proxy denied the request")
    client = SimpleNamespace(images=SimpleNamespace(get=get, pull=pull))

    assert ensure_image({}, "x86_64", client) is local
    assert built == [local]


def test_legacy_editable_compatibility_preserves_source_and_grading():
    specs = pytest.importorskip("swebench.harness.test_spec.test_spec")
    from agentlab.evals.swebench.harness import LEGACY_PIP_TAG, legacy_editable_spec

    spec = specs.TestSpec(instance_id="example__repo-1", repo="example/repo", version="1", arch="x86_64",
        repo_script_list=["git reset --hard BASE", "conda activate testbed", "python -m pip install -e ."],
        env_script_list=["conda create -n testbed python=3.9 -y"], eval_script_list=["pytest hidden_tests.py"],
        FAIL_TO_PASS=["new_test"], PASS_TO_PASS=["old_test"], language="py", docker_specs={}, namespace=None)
    compatible = legacy_editable_spec(spec)
    assert compatible.instance_image_tag == LEGACY_PIP_TAG
    assert compatible.repo_script_list == ["git reset --hard BASE", "conda activate testbed",
        'python -m pip install "pip<25"', "python -m pip install -e ."]
    assert spec.repo_script_list == ["git reset --hard BASE", "conda activate testbed", "python -m pip install -e ."]
    assert compatible.eval_script_list == spec.eval_script_list
    assert compatible.FAIL_TO_PASS == spec.FAIL_TO_PASS and compatible.PASS_TO_PASS == spec.PASS_TO_PASS
    assert compatible.env_script_list == spec.env_script_list
    assert compatible.instance_image_key != spec.instance_image_key


def test_cached_local_image_does_not_retry_unavailable_registry(monkeypatch):
    docker = pytest.importorskip("docker")
    specs = pytest.importorskip("swebench.harness.test_spec.test_spec")
    from agentlab.evals.swebench.harness import ensure_image

    remote = SimpleNamespace(instance_image_key="remote", platform="linux/amd64")
    local = SimpleNamespace(instance_image_key="local", platform="linux/amd64")
    monkeypatch.setattr(specs, "make_test_spec", lambda row, **kwargs: remote if kwargs.get("namespace") else local)
    def get(name):
        if name == "local":
            return object()
        raise docker.errors.ImageNotFound("missing")
    def pull(*args, **kwargs):
        pytest.fail("已缓存的本地镜像不应再次访问远程 registry")
    client = SimpleNamespace(images=SimpleNamespace(get=get, pull=pull))
    assert ensure_image({}, "x86_64", client) is local


@pytest.mark.parametrize("numpy,pytest_version,vtk,missing_gl", [(None,"7.4.4",None,False), ("1.26.4","7.4.4",None,False), ("2.0.2","7.4.4",None,False), (None,"8.4.2",None,False), ("1.24.3","7.4.4","9.2.6",True), ("1.24.3","7.4.4","9.2.6",False)])
def test_python_compatibility_is_environment_only(tmp_path, monkeypatch, numpy, pytest_version, vtk, missing_gl):
    docker = pytest.importorskip("docker")
    specs = pytest.importorskip("swebench.harness.test_spec.test_spec")
    from agentlab.evals.swebench import harness as official

    spec = specs.TestSpec(instance_id="example__repo-1", repo="example/repo", version="1", arch="x86_64",
        repo_script_list=["original install"], env_script_list=["original env"],
        eval_script_list=["original grading"], FAIL_TO_PASS=["new"], PASS_TO_PASS=["old"],
        language="py", docker_specs={}, namespace="swebench")
    base = SimpleNamespace(id="sha256:" + "a" * 64, tag=lambda name: True)
    built = []
    probes = []
    def get(name):
        if name == spec.instance_image_key or built:
            return base
        raise docker.errors.ImageNotFound("missing")
    def run(image, command, **kwargs):
        probes.append((image, command, kwargs))
        return json.dumps({"numpy":numpy,"pytest":pytest_version,"vtk":vtk,"missing_libgl":missing_gl}).encode()
    def build(argv, **kwargs):
        built.append(argv)
        return SimpleNamespace(returncode=0)
    client = SimpleNamespace(images=SimpleNamespace(get=get), containers=SimpleNamespace(run=run))
    monkeypatch.setattr(official.subprocess, "run", build)
    result, metadata = official.compatible_python_spec(spec, client, tmp_path)
    assert probes[0][2]["network_disabled"] is True
    expected = (["numpy<2"] if numpy=="2.0.2" else []) + (["pytest<8"] if pytest_version=="8.4.2" else [])
    if not expected and not missing_gl:
        assert result is spec and metadata is None and not built
        return
    assert result.instance_image_key != spec.instance_image_key
    assert result.eval_script_list == spec.eval_script_list
    assert result.repo_script_list == spec.repo_script_list and result.env_script_list == spec.env_script_list
    assert result.FAIL_TO_PASS == spec.FAIL_TO_PASS and result.PASS_TO_PASS == spec.PASS_TO_PASS
    assert result.is_remote_image and result.namespace=="agentlab-compat"
    assert metadata["original_numpy"] == numpy and metadata["base_image_id"] == base.id
    assert metadata["constraints"] == expected
    context = Path(built[0][-1])
    assert (context / "constraints.txt").read_text() == "".join(r+"\n" for r in expected)
    recipe=(context / "Dockerfile").read_text()
    assert ("ENV PIP_CONSTRAINT=" in recipe) is bool(expected)
    assert ("libgl1 libxrender1" in recipe) is missing_gl
    assert ("pip install --no-cache-dir" in recipe) is bool(expected)
    # Reusing a cached compatibility image must keep the same metadata/policy.
    again, recorded = official.compatible_python_spec(spec, client, tmp_path)
    assert again.instance_image_key == result.instance_image_key and recorded == metadata and len(built) == 1


def test_dependency_probe_supports_python_without_importlib_metadata(tmp_path, monkeypatch):
    import builtins
    import contextlib
    import io
    import sys

    from agentlab.evals.swebench.harness import compatible_python_spec

    class MissingDistribution(Exception):
        pass
    queried = []
    def distribution(name):
        queried.append(name)
        if name == "pytest":
            return SimpleNamespace(version="7.4.4")
        raise MissingDistribution(name)
    monkeypatch.setitem(sys.modules, "pkg_resources", SimpleNamespace(
        get_distribution=distribution, DistributionNotFound=MissingDistribution))
    original_import = builtins.__import__
    def legacy_import(name, *args, **kwargs):
        if name == "importlib.metadata":
            raise ImportError("Python < 3.8")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", legacy_import)
    def run(image, command, **kwargs):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(command[-1], {})
        return output.getvalue().encode()
    spec = SimpleNamespace(language="py", instance_image_key="official", platform="linux/amd64")
    client = SimpleNamespace(images=SimpleNamespace(get=lambda name: SimpleNamespace(id="base")),
        containers=SimpleNamespace(run=run))
    result, metadata = compatible_python_spec(spec, client, tmp_path)
    assert result is spec and metadata is None
    assert queried == ["numpy", "pytest", "vtk"]


def test_outer_worker_failure_does_not_erase_usage_or_patch(tmp_path):
    request = WorkerRequest(task=Task.from_row(rows()[0]), config=RunConfig())
    setup = worker.recover_fatal_worker_error(request, tmp_path, RuntimeError("setup failed"))
    assert setup.usage["usage_known"] is True and setup.model_calls == 0
    atomic_write_json(tmp_path / "provider-phase-started.json", {"started": True})
    uncertain = worker.recover_fatal_worker_error(request, tmp_path, RuntimeError("late failure"))
    assert uncertain.usage["usage_known"] is False
    saved = GenerationResult(instance_id=request.task.instance_id, status="generated", patch="saved patch",
        model_calls=7, usage={"usage_known": True, "input_tokens": 100})
    atomic_write_json(tmp_path / "generation.json", saved.model_dump())
    recovered = worker.recover_fatal_worker_error(request, tmp_path, RuntimeError("close failed"))
    assert recovered.model_calls == 7 and recovered.patch == "saved patch"
    assert recovered.usage == saved.usage and recovered.status == "generated"
    assert "close failed" in recovered.error


@pytest.mark.parametrize("bound,run_limit,new_calls", [(0.7, 3, 1), (None, 3, 0), (0.7, 1.5, 0)])
def test_unknown_usage_can_continue_other_tasks_only_with_affordable_bound(harness, bound, run_limit, new_calls):
    work, backend = harness
    config = RunConfig(max_cost=1, max_run_cost=run_limit, input_price=1, output_price=2, price_source="official")
    run_id = work.create_run(config, limit=2)
    attempt = work.run_path(run_id) / "instances/repo__repo-0/attempts/1"
    atomic_write_json(attempt / "generation.json", GenerationResult(instance_id="repo__repo-0", status="error",
        usage={"usage_known": False}, reserved_cost_upper_bound=bound).model_dump())
    report = work.execute(run_id)
    assert len(backend.calls) == new_calls
    assert all(call.task.instance_id == "repo__repo-1" for call in backend.calls)
    assert report["unknown_usage_attempts"] == 1 and report["estimated_cost"] is None
    assert report["cost_upper_bound"] is None if bound is None else report["cost_upper_bound"] >= bound
    assert len(list(attempt.parent.glob("*"))) == 1


def test_relay_retries_only_dns_before_request(monkeypatch):
    import socket

    from agentlab.evals.swebench import relay

    monkeypatch.setattr(relay.time, "sleep", lambda _: None)
    class Connection:
        calls = 0
        closed = 0
        def connect(self):
            self.calls += 1
            if self.calls < 3:
                raise socket.gaierror("temporary DNS failure")
        def close(self):
            self.closed += 1
    connection = Connection()
    relay.connect_before_request(connection)
    assert connection.calls == 3 and connection.closed == 2
    failing = SimpleNamespace(connect=lambda: (_ for _ in ()).throw(ConnectionResetError("not DNS")))
    with pytest.raises(ConnectionResetError):
        relay.connect_before_request(failing)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_cost,expected_calls", [(0.000001, 0), (1, 2)])
async def test_worker_cost_boundary_counts_actual_requests(tmp_path, monkeypatch, max_cost, expected_calls):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "a.py").write_text("value = 1\n")
    init_git_repo(workspace)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
    monkeypatch.setattr(worker, "ensure_container", lambda _: None)
    monkeypatch.setattr(worker, "pin_target_environment", lambda _: None)
    provider = FakeProvider([FakeTurn(content="done", usage=UsageInfo(input_tokens=100, output_tokens=5))],
        verification_turns=[FakeTurn(content='{"status":"complete","reason":"done"}', usage=UsageInfo(input_tokens=10, output_tokens=1))])
    task = Task(instance_id="repo__repo-1", repo="repo/repo", base_commit=base, problem_statement="Inspect value")
    result = await worker.run_worker(WorkerRequest(task=task, config=bounded_config(max_cost=max_cost, max_run_cost=30)),
                                     tmp_path / "output", workspace=workspace, provider=provider)
    assert len(provider.requests) + len(provider.verification_requests) == result.model_calls == expected_calls
    assert result.usage["usage_known"] is True
    assert result.reserved_cost_upper_bound <= max_cost
    if not expected_calls:
        assert result.stop_reason == "paused_cost_budget"
    else:
        assert result.stop_reason == "success"
        assert result.usage["input_tokens"] == 110
        assert (tmp_path / "output/provider_calls.jsonl").exists()


def test_official_setup_commit_is_baseline_and_other_commits_rejected(tmp_path):
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    def commit(message):
        git("add", ".")
        git("-c", "user.name=Eval", "-c", "user.email=eval@example.invalid", "commit", "-qm", message)
    git("init", "-q")
    (tmp_path / "a.py").write_text("base\n")
    commit("base")
    base = git("rev-parse", "HEAD")
    assert worker.checkout_baseline(tmp_path, base) == base
    (tmp_path / "setup.txt").write_text("environment only\n")
    commit("SWE-bench")
    baseline = worker.checkout_baseline(tmp_path, base)
    (tmp_path / "a.py").write_text("fixed\n")
    patch = worker.collect_patch(tmp_path, baseline)
    assert "+fixed" in patch and "setup.txt" not in patch
    commit("unexpected change")
    with pytest.raises(RuntimeError, match="base_commit"):
        worker.checkout_baseline(tmp_path, base)


def test_estimation_requires_complete_finite_prices():
    with pytest.raises(ValueError, match="同时提供"):
        RunConfig(input_price=1)
    with pytest.raises(ValueError):
        RunConfig(input_price=float("inf"), output_price=1)


def test_model_relay_cannot_be_used_as_web_proxy_or_switch_model():
    from agentlab.evals.swebench.relay import allowed_request

    assert allowed_request("/v1/chat/completions", {"model": "deepseek-flash"}, "deepseek", "deepseek-flash")
    for path in ("https://github.com/repo/pull/1", "/v1/chat/completions?url=https://github.com", "/v1/models"):
        assert not allowed_request(path, {"model": "deepseek-flash"}, "deepseek", "deepseek-flash")
    assert not allowed_request("/v1/chat/completions", {"model": "other"}, "deepseek", "deepseek-flash")


def test_container_sandbox_fails_closed_on_host(monkeypatch):
    from agentlab.shell.sandbox import ContainerBackend

    monkeypatch.delenv("AGENTLAB_CONTAINER_SANDBOX", raising=False)
    assert not ContainerBackend().status().available


def test_worker_preserves_production_mechanisms_without_web_or_bypass():
    config = worker.make_run_config(WorkerRequest(task=Task.from_row(rows()[0]), config=RunConfig()))
    assert config.verification_mode == "always"
    assert config.agent_tool_allowlist is None
    assert not config.permission_context.dangerous_bypass
    assert config.shell_config.sandbox_backend == "container"
    assert not config.shell_config.allow_unsandboxed_fallback
    assert {"web_search", "web_fetch"} <= set(config.agent_tool_disallowlist)


def test_launcher_failure_before_worker_preserves_cause_and_known_zero_usage(tmp_path, monkeypatch):
    from agentlab.evals.swebench.docker import DockerBackend

    backend = DockerBackend(tmp_path, tmp_path / "cache")
    def fail(*_a, **_k):
        raise RuntimeError("network create failure fake-private-key")
    monkeypatch.setattr(backend, "connect", lambda: SimpleNamespace(networks=SimpleNamespace(create=fail)))
    request = WorkerRequest(task=Task.from_row(rows()[0]), config=RunConfig())
    result = backend.generate(request, {"agent_image_id": "fake"}, tmp_path / "attempt", "fake-private-key")
    assert result.stop_reason == "infrastructure_error"
    assert result.usage["usage_known"] is True and result.model_calls == 0
    assert "network create failure" in result.error and "fake-private-key" not in result.error
    assert json.loads((tmp_path / "attempt/launcher.json").read_text())["worker_dispatched"] is False


def test_host_exception_is_not_erased_by_provisional_recovery(harness, monkeypatch):
    work, backend = harness
    def fail(*_a, **_k):
        raise RuntimeError("specific Docker launcher failure")
    monkeypatch.setattr(backend, "generate", fail)
    run_id = work.create_run(RunConfig(), limit=1)
    report = work.execute(run_id)
    error = report["results"][0]["generation"]["error"]
    assert "specific Docker launcher failure" in error


def test_worker_pins_active_conda_path_in_scrubbed_snapshot(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from agentlab.shell.environment import ShellEnvironmentSnapshot

    prefix = "/opt/miniconda3/envs/testbed"
    monkeypatch.setenv("CONDA_PREFIX", prefix)
    monkeypatch.setenv("PATH", prefix + "/bin:/usr/bin:/bin")
    monkeypatch.setenv("AGENTLAB_EVAL_API_KEY", "fake-private-key")
    monkeypatch.setattr(ShellEnvironmentSnapshot, "capture", lambda **_: ShellEnvironmentSnapshot("/bin/zsh", {"PATH": "/wrong/bin"}, ""))
    store = SimpleNamespace(session_dir=tmp_path)
    worker.pin_target_environment(store)
    saved = ShellEnvironmentSnapshot.for_session(store)
    assert saved.environment["PATH"].startswith(prefix + "/bin")
    assert saved.environment["CONDA_DEFAULT_ENV"] == "testbed"
    assert "fake-private-key" not in (tmp_path / "shell-runtime/environment.json").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("executable, expected", [("/opt/miniconda3/envs/testbed/bin/python", "check"), ("/opt/miniconda3/bin/python", "error")])
async def test_container_check_requires_target_python_and_never_creates_provider(tmp_path, monkeypatch, executable, expected):
    from agentlab.tools.base import ToolResult, ToolStatus

    monkeypatch.setattr(worker, "ensure_container", lambda _: None)
    monkeypatch.setattr(worker, "checkout_baseline", lambda *_: "a" * 40)
    monkeypatch.setattr(worker, "pin_target_environment", lambda _: None)
    monkeypatch.setattr(worker, "collect_patch", lambda *_: "")
    def forbidden(*_a, **_k):
        raise AssertionError("检查不能创建模型 provider")
    monkeypatch.setattr(worker, "DeepSeekProvider", forbidden)
    class Registry:
        async def run_validated(self, name, args, ctx):
            assert name == "Bash"
            assert "sys.executable" in args["command"]
            return ToolResult(ToolStatus.OK, executable)
    monkeypatch.setattr(worker, "create_default_registry", lambda *_a, **_k: Registry())
    task = Task.from_row(rows()[0])
    result = await worker.run_worker(WorkerRequest(task=task, config=RunConfig(), check_only=True), tmp_path / "output", workspace=tmp_path)
    assert result.status == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("reason, expected, known", [
    ("success", "generated", True),
    ("paused_token_budget", "generated", True),
    ("paused_time_budget", "timeout", True),
    ("error", "error", True),
    ("provider_retry_exhausted", "error", False),
    ("budget_measurement_unavailable", "error", False),
    ("cancelled", "interrupted", True),
])
async def test_worker_classifies_terminal_reasons_for_explicit_retry(tmp_path, monkeypatch, reason, expected, known):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from agentlab.core.models import StopReason

    monkeypatch.setattr(worker, "ensure_container", lambda _: None)
    monkeypatch.setattr(worker, "checkout_baseline", lambda *_: "a" * 40)
    monkeypatch.setattr(worker, "isolate_git_history", lambda *_: None)
    monkeypatch.setattr(worker, "pin_target_environment", lambda _: None)
    monkeypatch.setattr(worker, "collect_patch", lambda *_: "a patch")
    class Agent:
        def __init__(self, **_):
            self.agent_supervisor = SimpleNamespace(pause_all=AsyncMock())
        async def run(self, _):
            return SimpleNamespace(stop_reason=StopReason(reason), final_text="done", model_calls=1, tool_steps=0, usage=UsageInfo(input_tokens=1))
    monkeypatch.setattr(worker, "CodingAgent", Agent)
    result = await worker.run_worker(WorkerRequest(task=Task.from_row(rows()[0]), config=RunConfig()), tmp_path / "output", workspace=tmp_path, provider=object())
    assert result.status == expected and result.usage["usage_known"] is known
    assert result.patch == "a patch"


def test_cli_help_exposes_no_paid_default_action():
    result = CliRunner().invoke(app, ["swebench", "--help"])
    assert result.exit_code == 0
    assert "prepare" in result.output and "resume" in result.output
    result = CliRunner().invoke(app, ["swebench", "run", "--help"], terminal_width=200, env={"COLUMNS": "200"})
    assert result.exit_code == 0
    assert "--max-total-tokens" in result.output and "--input-price" in result.output


def test_pinned_official_spec_supports_every_dev_task_when_extra_installed():
    pytest.importorskip("swebench")
    from swebench.harness.test_spec.test_spec import make_test_spec
    # No network in tests: only inspect the local, pinned data if prepared.
    snapshot = Path(__file__).resolve().parents[1] / ".agentlab/evals/swebench/cache/dataset.json"
    if not snapshot.exists():
        pytest.skip("development snapshot has not been prepared")
    actual_rows = json.loads(snapshot.read_text())["rows"]
    for row in actual_rows:
        spec = make_test_spec(row, arch="x86_64")
        assert spec.instance_id == row["instance_id"]
        assert spec.platform == "linux/x86_64"
        assert "testbed" in spec.install_repo_script
