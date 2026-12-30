"""任务集的筛选/抽样/清单一致性测试。运行： python tests/test_bench_selection.py"""
import json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_baseline import BENCH, list_tasks, load_manifest

man = load_manifest()
all_tasks = list_tasks()
assert len(all_tasks) >= 60 and set(all_tasks) == set(man), (len(all_tasks), len(man))
fixes = json.loads((ROOT / "experiments" / "reference_fixes.json").read_text())
assert set(all_tasks) <= set(fixes)

lv = Counter(man[t]["level"] for t in all_tasks)
assert lv[1] >= 15 and lv[2] >= 15 and lv[3] >= 8, lv

assert set(Counter(man[t]["level"] for t in list_tasks(levels=[3]))) == {3}
a, b = list_tasks(sample=12, seed=0), list_tasks(sample=12, seed=0)
assert a == b and len(a) == 12                                    # 固定 seed → 同一批题
assert len({man[t]["level"] for t in a}) == 3                      # 分层：三个难度都有
assert list_tasks(sample=12, seed=1) != a                          # 换 seed → 换一批
assert list_tasks(selected=["clamp", "slugify"]) == ["clamp", "slugify"]

# 长输出压力：padded 任务里的无关文件应明显超过默认的单条输出上限(4000 字符)
for t in ("phone_padded_core", "wrap_padded_inner", "parse_bool_padded"):
    assert (BENCH / t / "helpers.py").stat().st_size > 6000, t
# 每个任务目录都有 TASK.md 和至少一个测试文件，且没有泄漏参考答案
for t in all_tasks:
    d = BENCH / t
    assert (d / "TASK.md").read_text().strip() and list(d.rglob("test_*.py")), t
    assert not any("reference" in p.name.lower() or "solution" in p.name.lower() for p in d.rglob("*")), t
print(f"OK  任务集：{len(all_tasks)} 题，L1/L2/L3 = {lv[1]}/{lv[2]}/{lv[3]}；筛选与分层抽样正确")
