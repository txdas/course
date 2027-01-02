#!/usr/bin/env python
"""ACI 工具（仿 SWE-agent 论文的 Agent-Computer Interface），只依赖标准库，Python 3.6+。

每条命令是一次独立进程调用；"当前打开的文件/窗口位置"保存在状态文件里，
所以 open / goto / scroll / edit 之间状态是连续的，即使每次 bash 都是新 shell。

命令：
    open <path> [<line>]        在查看器中打开文件（带行号，一次最多显示 WINDOW 行）
    goto <line>                 把窗口移到某行附近
    scroll_down / scroll_up     窗口上下翻动
    create <path>               新建空文件并打开
    edit <a>:<b>  (stdin=新内容)  用新内容替换当前文件的 a..b 行；Python 文件有语法检查
    find_file <name> [<dir>]    按文件名查找（支持通配符）
    search_dir <term> [<dir>]   目录内搜索，只返回"哪些文件有几处匹配"（摘要式）
    search_file <term> [<file>] 在文件内搜索，返回行号和内容

环境变量：TSA_WINDOW（0 表示显示整个文件）、TSA_LINT（1/0）、TSA_STATE（状态目录）。
"""
import ast
import fnmatch
import json
import os
import re
import sys

WINDOW = int(os.environ.get("TSA_WINDOW", "100"))
LINT = os.environ.get("TSA_LINT", "1") == "1"
STATE_DIR = os.environ.get("TSA_STATE", "/tmp/tsa_state")
STATE_FILE = os.path.join(STATE_DIR, "state.json")
OVERLAP = 2          # 翻页时保留的重叠行数
MAX_FILES = 50       # 摘要式搜索：匹配文件数超过它就要求缩小范围（论文的做法）
MAX_LINES = 100      # 文件内搜索的行数上限
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".pytest_cache", ".tox", ".venv", "venv", ".mypy_cache"}


# ---------------------------------------------------------------- 状态与文件读写
def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {"file": None, "first": 1}


def save_state(st):
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(st, f)


def read_file(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    ends_nl = text.endswith("\n") or text == ""
    lines = text.split("\n")
    if text.endswith("\n"):
        lines = lines[:-1]
    if text == "":
        lines = [""]
    return lines, ends_nl


def write_file(path, lines, ends_nl=True):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if ends_nl else ""))


def shown(path):
    try:
        return os.path.relpath(path)
    except ValueError:
        return path


def win(total):
    return max(1, WINDOW if WINDOW > 0 else total)


def clamp_first(first, total, w):
    return max(1, min(first, max(1, total - w + 1)))


def render(path, lines, first, w):
    """带行号的窗口 + 上下剩余行数提示。返回 (文本, 实际 first)。"""
    total = len(lines)
    first = clamp_first(first, total, w)
    last = min(total, first + w - 1)
    out = ["[File: %s (%d lines total)]" % (shown(path), total), "(%d more lines above)" % (first - 1)]
    out += ["%d:%s" % (i, lines[i - 1]) for i in range(first, last + 1)]
    out.append("(%d more lines below)" % (total - last))
    return "\n".join(out), first


def need_open():
    st = load_state()
    if not st.get("file") or not os.path.isfile(st["file"]):
        print("No file open. Use the `open` command first.")
        return None
    return st


# ---------------------------------------------------------------- 查看器
def cmd_open(args):
    if not args or len(args) > 2 or (len(args) == 2 and not args[1].isdigit()):
        print("Usage: open <path> [<line_number>]")
        return 1
    path = args[0]
    if os.path.isdir(path):
        print("Error: %s is a directory. You can only open files. Use find_file or ls to explore directories." % path)
        return 1
    if not os.path.exists(path):
        print("File %s not found" % path)
        return 1
    lines, _ = read_file(path)
    total, w = len(lines), win(len(lines))
    first = 1
    if len(args) == 2:
        line = int(args[1])
        if line > total:
            print("Warning: <line_number> (%d) is greater than the number of lines in the file (%d)" % (line, total))
            print("Warning: Setting <line_number> to %d" % total)
            line = total
        first = max(1, line - w // 2)
    text, first = render(path, lines, first, w)
    save_state({"file": os.path.abspath(path), "first": first})
    print(text)
    return 0


def _view_at(st, first):
    lines, _ = read_file(st["file"])
    text, first = render(st["file"], lines, first, win(len(lines)))
    st["first"] = first
    save_state(st)
    print(text)


def cmd_goto(args):
    if len(args) != 1 or not args[0].isdigit():
        print("Usage: goto <line_number>")
        return 1
    st = need_open()
    if not st:
        return 1
    lines, _ = read_file(st["file"])
    line = int(args[0])
    if line > len(lines) or line < 1:
        print("Error: <line_number> must be between 1 and %d" % len(lines))
        return 1
    _view_at(st, max(1, line - win(len(lines)) // 2))
    return 0


def _scroll(sign):
    st = need_open()
    if not st:
        return 1
    lines, _ = read_file(st["file"])
    step = max(1, win(len(lines)) - OVERLAP)
    _view_at(st, st.get("first", 1) + sign * step)
    return 0


def cmd_scroll_down(args):
    return _scroll(+1)


def cmd_scroll_up(args):
    return _scroll(-1)


def cmd_create(args):
    if len(args) != 1:
        print("Usage: create <path>")
        return 1
    path = args[0]
    if os.path.exists(path):
        print("Error: File '%s' already exists." % path)
        return 1
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    write_file(path, [""], ends_nl=False)
    text, first = render(path, [""], 1, 1)
    save_state({"file": os.path.abspath(path), "first": 1})
    print(text)
    print("[File created. Use `edit 1:1` to add content.]")
    return 0


# ---------------------------------------------------------------- 编辑（含 lint 护栏）
def syntax_error(path, text):
    try:
        ast.parse(text)
        return None
    except SyntaxError as e:
        return "%s:%s:%s: E999 %s: %s" % (shown(path), e.lineno, e.offset, type(e).__name__, e.msg)


def _snippet(path, lines, start, count):
    first = max(1, start - 8)
    text, _ = render(path, lines, first, count + 16)
    return text


def cmd_edit(args):
    m = re.match(r"^(\d+):(\d+)$", args[0]) if len(args) == 1 else None
    if not m:
        print("Usage: edit <start_line>:<end_line>\n<replacement_text>\nend_of_edit")
        return 1
    st = need_open()
    if not st:
        return 1
    start, end = int(m.group(1)), int(m.group(2))
    path = st["file"]
    lines, ends_nl = read_file(path)
    total = len(lines)
    append = (start == total + 1 and end == start)
    if not append and not (1 <= start <= end <= total):
        print("Error: line range %d:%d is invalid for a file with %d lines. "
              "Use 1 <= start <= end <= %d (or %d:%d to append)." % (start, end, total, total, total + 1, total + 1))
        return 1

    raw = sys.stdin.read()
    if raw == "":
        repl = []
    else:
        body = raw[:-1] if raw.endswith("\n") else raw
        repl = body.split("\n")
    new_lines = lines[:start - 1] + repl + (lines[end:] if not append else [])

    if LINT and path.endswith(".py"):
        before = syntax_error(path, "\n".join(lines))
        after = syntax_error(path, "\n".join(new_lines))
        if after and not before:
            print("Your proposed edit has introduced new syntax error(s). "
                  "Please read this error message carefully and then retry editing the file.\n")
            print("ERRORS:\n- %s\n" % after)
            print("This is how your edit would have looked if applied")
            print("-" * 48)
            print(_snippet(path, new_lines, start, len(repl)))
            print("-" * 48)
            print("\nThis is the original code before your edit")
            print("-" * 48)
            print(_snippet(path, lines, start, end - start + 1))
            print("-" * 48)
            print("\nYour changes have NOT been applied. Please fix your edit command and try again.")
            print("You either need to 1) Specify the correct start/end line arguments or 2) Correct your edit code.")
            print("DO NOT re-run the same failed edit command. Running it again will lead to the same error.")
            return 1

    write_file(path, new_lines, ends_nl)
    w = win(len(new_lines))
    text, first = render(path, new_lines, max(1, start - w // 2), w)
    st["first"] = first
    save_state(st)
    print(text)
    print("File updated. Please review the changes and make sure they are correct "
          "(correct indentation, no duplicate lines, etc). Edit the file again if necessary.")
    return 0


# ---------------------------------------------------------------- 搜索
def _iter_files(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(filenames):
            yield os.path.join(dirpath, fn)


def cmd_find_file(args):
    if not args or len(args) > 2:
        print("Usage: find_file <file_name> [<dir>]")
        return 1
    name, root = args[0], (args[1] if len(args) == 2 else ".")
    if not os.path.isdir(root):
        print("Directory %s not found" % root)
        return 1
    hits = [p for p in _iter_files(root) if fnmatch.fnmatch(os.path.basename(p), name)]
    if not hits:
        print('No matches found for "%s" in %s' % (name, root))
        return 0
    if len(hits) > MAX_FILES:
        print('More than %d files matched for "%s" in %s. Please narrow your search.' % (MAX_FILES, name, root))
        return 0
    print('Found %d matches for "%s" in %s:' % (len(hits), name, root))
    print("\n".join(hits))
    return 0


def cmd_search_dir(args):
    if not args or len(args) > 2:
        print("Usage: search_dir <search_term> [<dir>]")
        return 1
    term, root = args[0], (args[1] if len(args) == 2 else ".")
    if not os.path.isdir(root):
        print("Directory %s not found" % root)
        return 1
    per_file, total = [], 0
    for p in _iter_files(root):
        try:
            lines, _ = read_file(p)
        except Exception:
            continue
        n = sum(1 for l in lines if term in l)
        if n:
            per_file.append((p, n))
            total += n
    if not per_file:
        print('No matches found for "%s" in %s' % (term, root))
        return 0
    if len(per_file) > MAX_FILES:
        print('More than %d files matched for "%s" in %s. Please narrow your search.' % (MAX_FILES, term, root))
        return 0
    print('Found %d matches for "%s" in %s:' % (total, term, root))
    for p, n in per_file:
        print("%s (%d matches)" % (p, n))
    print('End of matches for "%s" in %s' % (term, root))
    return 0


def cmd_search_file(args):
    if not args or len(args) > 2:
        print("Usage: search_file <search_term> [<file>]")
        return 1
    term = args[0]
    if len(args) == 2:
        path = args[1]
    else:
        st = need_open()
        if not st:
            return 1
        path = st["file"]
    if not os.path.isfile(path):
        print("File %s not found" % path)
        return 1
    lines, _ = read_file(path)
    hits = [(i + 1, l) for i, l in enumerate(lines) if term in l]
    if not hits:
        print('No matches found for "%s" in %s' % (term, shown(path)))
        return 0
    if len(hits) > MAX_LINES:
        print('More than %d lines matched for "%s" in %s. Please narrow your search.' % (MAX_LINES, term, shown(path)))
        return 0
    print('Found %d matches for "%s" in %s:' % (len(hits), term, shown(path)))
    for i, l in hits:
        print("Line %d:%s" % (i, l))
    print('End of matches for "%s" in %s' % (term, shown(path)))
    return 0


COMMANDS = {
    "open": cmd_open, "goto": cmd_goto, "scroll_down": cmd_scroll_down, "scroll_up": cmd_scroll_up,
    "create": cmd_create, "edit": cmd_edit, "find_file": cmd_find_file,
    "search_dir": cmd_search_dir, "search_file": cmd_search_file,
}


def main(argv):
    if not argv or argv[0] not in COMMANDS:
        print("Usage: aci.py <%s> [args]" % "|".join(sorted(COMMANDS)))
        return 2
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
