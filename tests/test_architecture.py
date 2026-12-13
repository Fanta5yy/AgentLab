"""Guard dependency direction, including function-local imports."""

import ast
import subprocess
import sys
from pathlib import Path


def test_backend_has_no_terminal_dependency_or_reverse_runtime_import():
    package = Path(__file__).resolve().parents[1] / "agentlab"
    violations = []
    for path in package.rglob("*.py"):
        relative = path.relative_to(package)
        layer = relative.parts[0]
        if layer in {"cli.py", "tui", "evals"}:
            continue
        forbidden = ["textual", "agentlab.tui", "agentlab.cli"]
        if layer != "runtime":
            forbidden.append("agentlab.runtime")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                modules = [f"{node.module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for module in modules:
                if any(module == prefix or module.startswith(prefix + ".") for prefix in forbidden):
                    violations.append(f"{relative}:{node.lineno} imports {module}")
    assert not violations, violations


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
