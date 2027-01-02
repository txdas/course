"""ACI 工具（查看器/编辑+lint/搜索/submit）单元测试。运行： python tests/test_aci_tools.py"""
import os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tiny_swe_agent.aci.install import install_tools
from tiny_swe_agent.aci.interface import rewrite_edit

BASE = Path(tempfile.mkdtemp())


def setup(window=100, lint=True, search=True, edit=True):
    work = BASE / f"w{len(list(BASE.iterdir()))}"
    work.mkdir()
    ev = install_tools(work.parent / (work.name + "_tools"), work.parent / (work.name + "_state"),
                       window=window, lint=lint, search=search, edit=edit)
    env = {**os.environ, **{k: v for k, v in ev.items() if not k.startswith("_")}}
    env["TSA_PYTHON"] = sys.executable

    def sh(cmd, stdin=None):
        r = subprocess.run(["bash", "-c", cmd], cwd=work, env=env, input=stdin, capture_output=True, text=True)
        return (r.stdout + r.stderr).rstrip("\n")
    return work, sh, ev


# ---------- 查看器 ----------
work, sh, _ = setup()
(work / "big.py").write_text("\n".join(f"x{i} = {i}" for i in range(1, 251)) + "\n")
(work / "small.py").write_text("a = 1\nb = 2\n")

o = sh("open small.py")
assert o.startswith("[File: small.py (2 lines total)]") and "(0 more lines above)" in o and "1:a = 1" in o and "(0 more lines below)" in o, o
o = sh("open big.py")
assert "(250 lines total)" in o and "100:x100 = 100" in o and "101:" not in o and "(150 more lines below)" in o, o
o = sh("open big.py 200")                       # 以 200 行为中心：显示 150..249
assert "150:x150 = 150" in o and "200:x200 = 200" in o and "249:x249" in o and "250:x250" not in o, o
assert "(149 more lines above)" in o and "(1 more lines below)" in o, o
o = sh("open big.py 5 && goto 120")             # 状态跨命令保留
assert "120:x120" in o and "70:" in o and "(69 more lines above)" in o, o
o = sh("open big.py && scroll_down")            # 翻页步长 = 窗口 - 2（重叠 2 行）
assert "99:x99" in o and "198:x198" in o, o
o = sh("open big.py 250")                       # 中心在末尾时窗口被夹到文件尾：151..250
assert "151:x151" in o and "250:x250" in o and "(0 more lines below)" in o, o
o = sh("open big.py 250 && scroll_up")          # 上翻 98 行：53..152
last = o.split("[File:")[-1]                    # 只看 scroll_up 打印的最后一个窗口
assert "53:x53" in last and "152:x152" in last and "153:x153" not in last and "(98 more lines below)" in last, last
o = sh("open nope.py"); assert "not found" in o, o
_, sh_fresh, _ = setup()                        # 全新状态目录：还没有打开任何文件
o = sh_fresh("goto 3"); assert "No file open" in o, o
o = sh_fresh("scroll_down"); assert "No file open" in o, o
o = sh("open big.py 999"); assert "greater than the number of lines" in o and "250:x250" in o, o

# 窗口大小消融：30 行 / 整个文件
w30, sh30, _ = setup(window=30); (w30 / "big.py").write_text("\n".join(f"x{i}" for i in range(1, 251)) + "\n")
o = sh30("open big.py"); assert "30:x30" in o and "31:" not in o and "(220 more lines below)" in o, o
wf, shf, _ = setup(window=0); (wf / "big.py").write_text("\n".join(f"x{i}" for i in range(1, 251)) + "\n")
o = shf("open big.py"); assert "250:x250" in o and "(0 more lines below)" in o, o
print("OK  viewer")

# ---------- 编辑 + lint ----------
work, sh, _ = setup()
(work / "m.py").write_text("def f(x):\n    return x + 1\n\n\ndef g():\n    return 2\n")
o = sh("open m.py && edit 2:2", "    return x + 100\n")
assert "File updated" in o and "2:    return x + 100" in o, o
assert (work / "m.py").read_text() == "def f(x):\n    return x + 100\n\n\ndef g():\n    return 2\n"

before = (work / "m.py").read_text()
o = sh("open m.py && edit 2:2", "    return (x +\n")          # 语法错误 → 驳回，文件不变
assert "introduced new syntax error" in o and "E999" in o and "NOT been applied" in o and "original code before your edit" in o, o
assert (work / "m.py").read_text() == before

o = sh("open m.py && edit 2:2", "    return x\n      y = 1\n")   # 意外缩进同样被拦截（IndentationError）
assert "introduced new syntax error" in o and "IndentationError" in o, o
assert (work / "m.py").read_text() == before

o = sh("open m.py && edit 9:9", "x\n"); assert "invalid" in o, o          # 越界
o = sh("open m.py && edit 3:2", "x\n"); assert "invalid" in o, o          # start > end
o = sh("open m.py && edit 7:7", "h = 3\n")                                  # 末尾追加
assert "File updated" in o and (work / "m.py").read_text().endswith("    return 2\nh = 3\n"), (work / "m.py").read_text()
o = sh("open m.py && edit 7:7", "")                                         # 空内容 = 删除这几行
assert "File updated" in o and "h = 3" not in (work / "m.py").read_text()
_, sh_fresh2, _ = setup()
o = sh_fresh2("edit 1:1", "x\n"); assert "No file open" in o, o
o = sh("open m.py && edit abc", "x\n"); assert "Usage: edit" in o, o

# 原文件本身已有语法错误：不应拦截（只拦"新引入"的错误）
(work / "bad.py").write_text("def f(:\n    pass\n")
o = sh("open bad.py && edit 2:2", "    return 1\n"); assert "File updated" in o, o

# 关闭 lint（消融臂 aci-nolint）：同样的坏编辑会被放行
wn, shn, _ = setup(lint=False); (wn / "m.py").write_text("def f(x):\n    return x\n")
o = shn("open m.py && edit 2:2", "    return (x +\n"); assert "File updated" in o, o
# 非 .py 文件不做语法检查
(work / "note.txt").write_text("hello\n")
o = sh("open note.txt && edit 1:1", "def (:\n"); assert "File updated" in o, o
print("OK  edit + lint")

# ---------- 创建 ----------
o = sh("create pkg/new.py"); assert "pkg/new.py" in o and "1:" in o, o
o = sh("edit 1:1", "x = 1\n"); assert "File updated" in o and (work / "pkg/new.py").read_text() == "x = 1\n", o
o = sh("create pkg/new.py"); assert "already exists" in o, o

# ---------- 搜索（摘要式） ----------
work, sh, _ = setup()
(work / "a.py").write_text("foo = 1\nfoo2 = foo\n"); (work / "sub").mkdir(); (work / "sub/b.py").write_text("foo\n")
(work / ".git").mkdir(); (work / ".git/x").write_text("foo\n")
o = sh("search_dir foo")
assert 'Found 3 matches for "foo" in .' in o and "./a.py (2 matches)" in o and "./sub/b.py (1 matches)" in o, o
assert ".git" not in o, o
o = sh("search_dir zzz"); assert 'No matches found for "zzz"' in o, o
o = sh("search_dir foo nodir"); assert "not found" in o, o
o = sh("find_file b.py"); assert "./sub/b.py" in o and 'Found 1 matches' in o, o
o = sh("find_file '*.py' sub"); assert "sub/b.py" in o, o
o = sh("open a.py && search_file foo2"); assert "Line 2:foo2 = foo" in o, o
o = sh("search_file foo a.py"); assert 'Found 2 matches for "foo" in a.py' in o, o
for i in range(60): (work / f"f{i}.txt").write_text("needle\n")     # 超过 50 个文件 → 要求缩小范围（论文的做法）
o = sh("search_dir needle"); assert "More than 50 files matched" in o and "narrow your search" in o, o
print("OK  search")

# ---------- submit ----------
work, sh, _ = setup()
sh("git init -q && git config user.email a@b && git config user.name t && echo 1 > a.txt && git add -A && git commit -qm base")
sh("echo 2 > a.txt")
o = sh("submit")
first, rest = o.split("\n", 1)
assert first == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and "+2" in rest, o
print("OK  submit")

# ---------- 多行 edit 块改写 ----------
cmd, err = rewrite_edit("edit 3:4\n    a = 1\n\n    b = 2\nend_of_edit")
assert err is None and cmd == "edit 3:4 <<'TSA_EDIT_EOF'\n    a = 1\n\n    b = 2\nTSA_EDIT_EOF", cmd
assert rewrite_edit("ls -la") == ("ls -la", None)
assert rewrite_edit("edit 1:1 <<'EOF'\nx\nEOF")[1] is None
assert rewrite_edit("edit 1:1\nx")[1] is not None                            # 缺 end_of_edit → 格式错误
# 改写后经 bash 真正执行（含空行和 $ 等 shell 敏感字符必须原样保留）
work, sh, _ = setup(); (work / "m.py").write_text("x = 1\ny = 2\n")
cmd, _ = rewrite_edit("edit 1:1\ns = '$HOME `x`'\n\nt = 3\nend_of_edit")
o = sh("open m.py && " + cmd)
assert (work / "m.py").read_text() == "s = '$HOME `x`'\n\nt = 3\ny = 2\n", (work / "m.py").read_text()
print("OK  edit block rewrite")
