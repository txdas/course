"""任务目录：每个任务 = 源码文件 + 测试文件 + 参考修复（用于自检）+ 难度标签。

难度：
    L1  单个函数内的小 bug，症状和位置都很明确
    L2  多函数/类/多文件，需要先定位；或需要两处修改
    L3  跨文件推理、在大文件里定位（长输出压力）、规格藏在别处
"""
from textwrap import dedent


def src(s: str) -> str:
    return dedent(s).lstrip("\n")


def T(id, level, cat, symptom, files, fixes, tail="请修复源码，不要修改测试文件，修复并用 pytest 验证后提交。"):
    return {
        "id": id, "level": level, "cat": cat,
        "task": symptom + tail,
        "files": {k: src(v) for k, v in files.items()},
        "fixes": [{"file": f, "old": o, "new": n} for f, o, n in fixes],
    }


def padded(n: int, inject: str = "", at: int | None = None) -> str:
    """生成 n 个与任务无关的辅助函数，制造"cat 整个文件输出很长"的压力；可在中间插入一个真正相关的函数。"""
    funcs = [
        f'def util_{i:03d}(x):\n    """辅助函数 {i}：与当前任务无关。"""\n    return (x * {i % 7 + 2} + {i}) % {97 + i}\n'
        for i in range(1, n + 1)
    ]
    if inject:
        funcs.insert(n // 2 if at is None else at, src(inject))
    return '"""通用辅助函数集合。"""\n\n\n' + "\n\n".join(funcs)


from .l1 import TASKS as L1  # noqa: E402
from .l2 import TASKS as L2  # noqa: E402
from .l3 import TASKS as L3  # noqa: E402

ALL = L1 + L2 + L3
