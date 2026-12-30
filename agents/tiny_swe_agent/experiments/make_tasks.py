"""把 catalog 里的任务物化成 bench/<id>/ 目录，并更新 reference_fixes.json 与 manifest.json。

    python -m experiments.make_tasks          # 生成/更新（幂等）
    python -m experiments.run_baseline --selfcheck   # 然后自检全部任务

bench/ 里最早手写的 8 个任务保持不变，只是登记进 manifest（带难度标签）。
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

from .catalog import ALL

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "bench"

# 早期手写任务的元数据：(难度, 类别)
LEGACY = {
    "median_even": (1, "logic"), "chunk_list": (1, "boundary"), "palindrome": (1, "string"),
    "parse_kv": (1, "string"), "fizzbuzz": (1, "logic"), "flatten": (1, "logic"),
    "textstats": (2, "multifile"), "bank": (2, "multifile"),
}


def main():
    fixes_path = ROOT / "reference_fixes.json"
    fixes = json.loads(fixes_path.read_text(encoding="utf-8")) if fixes_path.exists() else {}
    manifest = {k: {"level": lv, "cat": cat, "handwritten": True} for k, (lv, cat) in LEGACY.items()}

    for t in ALL:
        d = BENCH / t["id"]
        if d.exists():
            shutil.rmtree(d)
        for rel, content in t["files"].items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        (d / "TASK.md").write_text(t["task"] + "\n", encoding="utf-8")
        fixes[t["id"]] = t["fixes"]
        manifest[t["id"]] = {
            "level": t["level"], "cat": t["cat"], "handwritten": False,
            "n_edits": len(t["fixes"]), "n_files": len([f for f in t["files"] if not f.startswith("test_")]),
        }

    fixes_path.write_text(json.dumps(fixes, indent=2, ensure_ascii=False), encoding="utf-8")
    (BENCH / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    lv = Counter(m["level"] for m in manifest.values())
    print(f"共 {len(manifest)} 个任务：L1={lv[1]} L2={lv[2]} L3={lv[3]}")


if __name__ == "__main__":
    main()
