"""把 ACI 工具安装成"PATH 上的命令"：每个命令是个 3 行的 shell shim，转调 aci.py。

shell-only 对照臂只装 `submit`（论文的 shell-only 基线同样保留提交命令）。
"""
from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEWER = ["open", "goto", "scroll_down", "scroll_up", "create"]
SEARCH = ["find_file", "search_dir", "search_file"]
EDIT = ["edit"]

SUBMIT_SHIM = """#!/bin/sh
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT
git add -A >/dev/null 2>&1
git diff --cached
"""


def _write_exec(path: Path, text: str):
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def install_tools(tools_dir, state_dir, *, aci: bool = True, window: int = 100,
                  search: bool = True, edit: bool = True, lint: bool = True) -> dict:
    """在 tools_dir 里生成命令；返回需要注入到执行环境的环境变量（含已前置 tools_dir 的 PATH）。"""
    tools, state = Path(tools_dir), Path(state_dir)
    tools.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
    names = []
    if aci:
        shutil.copy(HERE / "aci.py", tools / "aci.py")
        names = VIEWER + (SEARCH if search else []) + (EDIT if edit else [])
        for n in names:
            _write_exec(tools / n, f'#!/bin/sh\nexec "${{TSA_PYTHON:-python}}" "$TSA_TOOLS/aci.py" {n} "$@"\n')
    _write_exec(tools / "submit", SUBMIT_SHIM)
    return {
        "TSA_TOOLS": str(tools), "TSA_STATE": str(state), "TSA_WINDOW": str(window),
        "TSA_LINT": "1" if lint else "0",
        "PATH": str(tools) + os.pathsep + os.environ.get("PATH", ""),
        "_installed": ",".join(names + ["submit"]),
    }
