"""Guard dependency direction, including function-local imports."""

import ast
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def imports(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                yield node.lineno, f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name


def check_imports(package, forbidden_for):
    violations = []
    for path in (ROOT / package).rglob("*.py"):
        relative = path.relative_to(ROOT / package)
        forbidden = forbidden_for(relative)
        for line, name in imports(path):
            if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
                violations.append(f"{package}/{relative}:{line} imports {name}")
    assert not violations, violations


def test_backend_has_no_terminal_dependency_or_reverse_runtime_import():
    def forbidden(relative):
        layer = relative.parts[0]
        limits = ["agentlab_server", "fastapi", "uvicorn", "sse_starlette"]
        if layer not in {"cli.py", "tui", "evals"}:
            limits.extend(["textual", "agentlab.tui", "agentlab.cli"])
            if layer != "runtime":
                limits.append("agentlab.runtime")
        return limits

    check_imports("agentlab", forbidden)


def test_server_accesses_harness_only_through_execution():
    def forbidden(relative):
        if relative == Path("execution.py"):
            return ["textual", "agentlab.tui", "agentlab.cli"]
        return ["textual", "agentlab"]

    check_imports("agentlab_server", forbidden)


def test_runtime_import_is_headless():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from agentlab.runtime import AgentLabRuntime, PromptSubmission; "
            "import sys; assert 'textual' not in sys.modules and 'agentlab.tui' not in sys.modules",
        ],
        check=True,
    )
