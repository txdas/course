"""ACI 在 agent 一侧的配套逻辑：多行 edit 块改写、提示词、轨迹里的命令使用统计。"""
from __future__ import annotations

import re

_EDIT_HEAD = re.compile(r"^edit\s+\d+:\d+\s*$")
ACI_COMMANDS = ["open", "goto", "scroll_down", "scroll_up", "create", "edit",
                "find_file", "search_dir", "search_file", "submit"]

EDIT_MISSING_END = (
    "Format error: an `edit` command must look like this, with `end_of_edit` alone on its final line:\n"
    "edit <start_line>:<end_line>\n<replacement lines>\nend_of_edit"
)


def rewrite_edit(command: str):
    """SWE-agent 风格的多行 `edit a:b ... end_of_edit` 改写成 heredoc；返回 (新命令, 错误信息或 None)。

    其他命令原样返回；已经自带 heredoc 的 `edit a:b <<EOF` 也原样返回。
    """
    lines = command.split("\n")
    if not _EDIT_HEAD.match(lines[0].strip()):
        return command, None
    end = next((i for i, l in enumerate(lines) if l.strip() == "end_of_edit"), None)
    if end is None:
        return command, EDIT_MISSING_END
    body, rest = lines[1:end], lines[end + 1:]
    new = [f"{lines[0].strip()} <<'TSA_EDIT_EOF'"] + body + ["TSA_EDIT_EOF"] + rest
    return "\n".join(new), None


def build_instance_prompt(interface: str, *, window: int = 100, search: bool = True, edit: bool = True) -> str:
    """生成任务提示词模板，保留 {task} {timeout} {sentinel} 三个占位符（其余不含花括号）。"""
    if interface == "shell":
        return SHELL_PROMPT
    win = "the whole file" if window == 0 else f"{window} lines"
    step = "a window" if window == 0 else f"{max(1, window - 2)} lines"
    parts = [ACI_HEAD.format(win=win, step=step)]
    if edit:
        parts.append(EDIT_DOC)
    if search:
        parts.append(SEARCH_DOC)
    parts.append(SUBMIT_DOC)
    parts.append(ACI_TASK + (ACI_TIPS_EDIT if edit else ACI_TIPS_SED))
    return "".join(parts)


# ---- 提示词文本（按 SWE-agent 论文的 ACI 设计自行撰写）----
SHELL_PROMPT = """\
Please solve the following task in the current working directory.

<task>
{task}
</task>

## Response format
Every response MUST contain a short THOUGHT followed by EXACTLY ONE ```bash code block with ONE command.

## Rules
- Each command runs in a fresh subshell: `cd` and environment variables do NOT persist.
- No interactive programs (vim, nano, python REPL, less).
- A command times out after {timeout} seconds.

## Submitting
When you are done, run the command `submit` (alone). After submitting you cannot continue working.
"""

ACI_HEAD = """\
SETTING: You are an autonomous programmer working directly in the command line through a special interface.
The interface includes a file viewer that shows you {win} of a file at a time (with line numbers).
In addition to normal bash commands you can use these commands:

open <path> [<line_number>] - opens the file in the viewer; with a line number the window is centered near it
goto <line_number> - moves the window to show <line_number>
scroll_down - moves the window down {step}
scroll_up - moves the window up {step}
create <path> - creates a new empty file and opens it
"""

EDIT_DOC = """\
edit <start_line>:<end_line>
<replacement_text>
end_of_edit - replaces lines <start_line> through <end_line> (inclusive) of the OPEN file with <replacement_text>.
  The replacement lines are used verbatim, so they must have correct indentation. Python files are checked for syntax
  errors: if your edit would introduce one, it is rejected and the file stays unchanged.
"""

SEARCH_DOC = """\
find_file <file_name> [<dir>] - finds files by name (wildcards allowed), default dir is the current directory
search_dir <search_term> [<dir>] - lists which files contain the term and how many matches each has
search_file <search_term> [<file>] - shows every matching line (with line number) in the file; default is the open file
"""

SUBMIT_DOC = """\
submit - submits your current changes and ends the task

"""

ACI_TASK = """\
Please solve the following task in the current working directory.

<task>
{task}
</task>

## Response format
Every response MUST contain a short THOUGHT followed by EXACTLY ONE ```bash code block with ONE command
(for `edit`, the whole edit block counts as one command).
Example:

THOUGHT: I will open the file that the failing test imports.

```bash
open calc.py
```

## Tips
- Each shell command runs in a fresh subshell (`cd` does not persist), but the viewer remembers the open file and position.
- Do not use interactive programs (vim, nano, python REPL, less). A command times out after {timeout} seconds.
- If you need a line far from the window, use `goto <line>` instead of many `scroll_down` calls.
- Do not modify the test files. Run the tests (for example `python -m pytest -q`) before you submit.
- Line numbers shift after an edit: re-check the window that the edit command prints.
"""

ACI_TIPS_EDIT = """\
- Use `edit` for changes. After an edit, review the printed window for indentation mistakes or duplicated lines.
"""

ACI_TIPS_SED = """\
- There is no `edit` command: change files with sed, `cat <<'EOF' > file`, or small python scripts.
"""


_BLOCK = re.compile(r"```bash\s*\n(.*?)\n\s*```", re.DOTALL)


def command_counts(messages: list[dict]) -> dict:
    """从轨迹里统计每类命令的使用次数（取每条助手回复里 bash 块的第一个词）。"""
    counts: dict = {}
    for m in messages:
        if m["role"] != "assistant":
            continue
        blocks = _BLOCK.findall(m["content"])
        if len(blocks) != 1:
            continue
        tok = (blocks[0].strip().split() or ["?"])[0]
        key = tok if tok in ACI_COMMANDS else "bash"
        counts[key] = counts.get(key, 0) + 1
    return counts
