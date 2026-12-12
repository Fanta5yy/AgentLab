"""Download once, pin both the HF revision and the exact grading data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agentlab.evals.swebench.models import DATASET, REVISION, Task
from agentlab.storage._atomic import atomic_write_json


def data_digest(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_rows(rows: list[dict]) -> list[dict]:
    if len(rows) != 23:
        raise ValueError(f"Lite dev 应有 23 题，实际得到 {len(rows)} 题。")
    tasks = [Task.from_row(row) for row in rows]
    if len({task.instance_id for task in tasks}) != 23:
        raise ValueError("开发集存在重复任务。")
    for row in rows:
        for name in ("version", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS"):
            if name not in row:
                raise ValueError(f"任务缺少评分字段：{name}")
    return rows


def load_dev(root: Path) -> list[dict]:
    path = root / "dataset.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["dataset"] != DATASET or saved["revision"] != REVISION or saved["split"] != "dev":
            raise ValueError("开发集缓存的版本不匹配。")
        rows = validate_rows(saved["rows"])
        if saved["sha256"] != data_digest(rows):
            raise ValueError("开发集缓存校验失败，请移走 dataset.json 后重新准备。")
        return rows
    from datasets import load_dataset

    rows = validate_rows(list(load_dataset(DATASET, revision=REVISION, split="dev")))
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, {"dataset": DATASET, "revision": REVISION, "split": "dev", "sha256": data_digest(rows), "rows": rows})
    return rows


def select_rows(rows: list[dict], instance_ids: list[str], limit: int | None = None) -> list[dict]:
    requested = set(instance_ids)
    unknown = requested - {row["instance_id"] for row in rows}
    if unknown:
        raise ValueError(f"开发集没有这些题目：{', '.join(sorted(unknown))}")
    selected = [row for row in rows if not requested or row["instance_id"] in requested]
    return selected if limit is None else selected[:limit]
