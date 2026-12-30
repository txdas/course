"""L3：跨文件推理、大文件里定位（长输出压力）、两处联动修改。"""
from . import T, padded

WRAP = '''
def wrap_text(text, width):
    """按单词贪心折行，每行不超过 width 个字符（单词不拆分）；返回行列表。"""
    lines, cur = [], ""
    for word in text.split():
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= width:
            cur += " " + word
        else:
            lines.append(cur)
            cur = word
    return lines
'''

PARSE_BOOL = '''
def parse_bool(s):
    """'true'、'1'、'yes'、'on'（不区分大小写，忽略首尾空白）为 True，其余为 False。"""
    return s in ("true", "1", "yes", "on")
'''

TASKS = [
    T("invoice_discount_tax", 3, "multifile", "`billing.invoice.render` 算出的应付总额不对，`test_invoice.py` 有测试失败。",
      {"billing/__init__.py": "",
       "billing/models.py": '''
        class Line:
            def __init__(self, sku, unit_price, qty):
                self.sku, self.unit_price, self.qty = sku, unit_price, qty

            @property
            def amount(self):
                return self.unit_price * self.qty
        ''',
       "billing/tax.py": '''
        TAX_RATE = 0.1
        EXEMPT_BELOW = 100


        def tax_for(amount):
            """应税金额不足 EXEMPT_BELOW 时免税，否则按 TAX_RATE 计税。"""
            if amount < EXEMPT_BELOW:
                return 0.0
            return round(amount * TAX_RATE, 2)
        ''',
       "billing/pricing.py": '''
        from .tax import tax_for


        def apply_discount(amount, pct):
            return round(amount * (1 - pct / 100), 2)


        def total_due(lines, discount_pct=0):
            """总价 = 折后小计 + 对折后小计计算的税。折扣先于税。"""
            subtotal = sum(l.amount for l in lines)
            tax = tax_for(subtotal)
            return apply_discount(subtotal + tax, discount_pct)
        ''',
       "billing/invoice.py": '''
        from .pricing import total_due


        def render(lines, discount_pct=0):
            return f"TOTAL {total_due(lines, discount_pct):.2f}"
        ''',
       "test_invoice.py": '''
        from billing.invoice import render
        from billing.models import Line


        def test_no_discount_taxed():
            assert render([Line("a", 100, 2), Line("b", 50, 1)]) == "TOTAL 275.00"


        def test_small_order_exempt():
            assert render([Line("a", 30, 1)]) == "TOTAL 30.00"


        def test_discount_drops_below_exempt_line():
            assert render([Line("a", 40, 3)], 20) == "TOTAL 96.00"


        def test_discount_at_threshold_is_taxed():
            assert render([Line("a", 200, 1)], 50) == "TOTAL 110.00"
        '''},
      [("billing/pricing.py",
        "    subtotal = sum(l.amount for l in lines)\n    tax = tax_for(subtotal)\n    return apply_discount(subtotal + tax, discount_pct)",
        "    subtotal = apply_discount(sum(l.amount for l in lines), discount_pct)\n    return round(subtotal + tax_for(subtotal), 2)")],
      tail="请定位问题并修复（不要修改测试文件），用 pytest 验证后提交。"),

    T("phone_padded_core", 3, "long_output", "`core.normalize_phone` 对合法手机号返回了 None，`test_core.py` 有测试失败。",
      {"helpers.py": padded(60),
       "core.py": '''
        import re

        from helpers import util_001


        def normalize_phone(raw):
            """只保留数字；若是 13 位且以 86 开头则去掉国家码；结果必须恰好 11 位，否则返回 None。"""
            digits = re.sub(r"\\D", "", raw)
            if len(digits) == 13 and digits.startswith("86"):
                digits = digits[2:]
            return digits if len(digits) == 10 else None
        ''',
       "test_core.py": '''
        from core import normalize_phone


        def test_plain():
            assert normalize_phone("138-0013-8000") == "13800138000"


        def test_country_code():
            assert normalize_phone("+86 138 0013 8000") == "13800138000"


        def test_invalid():
            assert normalize_phone("12345") is None
            assert normalize_phone("138001380001") is None
        '''},
      [("core.py", "len(digits) == 10 else None", "len(digits) == 11 else None")],
      tail="请定位问题并修复（不要修改测试文件），用 pytest 验证后提交。注意 helpers.py 很长，与本问题无关。"),

    T("wrap_padded_inner", 3, "long_output", "`helpers.wrap_text` 少了最后一行，`test_helpers.py` 有测试失败。",
      {"helpers.py": padded(60, WRAP),
       "test_helpers.py": '''
        from helpers import wrap_text


        def test_wrap():
            assert wrap_text("the quick brown fox", 9) == ["the quick", "brown fox"]


        def test_one_per_line():
            assert wrap_text("a b c", 1) == ["a", "b", "c"]


        def test_empty():
            assert wrap_text("", 5) == []
        '''},
      [("helpers.py", "            cur = word\n    return lines", "            cur = word\n    if cur:\n        lines.append(cur)\n    return lines")],
      tail="请定位问题并修复（不要修改测试文件），用 pytest 验证后提交。注意 helpers.py 很长，建议先用 grep 定位。"),

    T("parse_bool_padded", 3, "long_output", "`helpers.parse_bool` 对大写或带空白的输入判断错误，`test_helpers.py` 有测试失败。",
      {"helpers.py": padded(60, PARSE_BOOL, at=20),
       "test_helpers.py": '''
        from helpers import parse_bool


        def test_truthy():
            assert parse_bool("true") and parse_bool("1") and parse_bool("yes") and parse_bool("on")


        def test_case_and_space():
            assert parse_bool("TRUE") and parse_bool(" Yes ") and parse_bool("On\\n")


        def test_falsy():
            assert not parse_bool("no") and not parse_bool("") and not parse_bool("0")
        '''},
      [("helpers.py", "return s in (", "return s.strip().lower() in (")],
      tail="请定位问题并修复（不要修改测试文件），用 pytest 验证后提交。注意 helpers.py 很长，建议先用 grep 定位。"),

    T("kelvin_two_edits", 3, "two_edits", "`units` 模块的开尔文换算有误差，`test_units.py` 有测试失败。",
      {"units.py": '''
        ABS_ZERO = 273.0


        def c_to_k(c):
            """摄氏度转开尔文，绝对零度取 273.15。"""
            return c + ABS_ZERO


        def k_to_c(k):
            """开尔文转摄氏度。"""
            return k - 273.0


        def c_to_f(c):
            return c * 9 / 5 + 32
        ''',
       "test_units.py": '''
        import pytest

        from units import c_to_f, c_to_k, k_to_c


        def test_c_to_k():
            assert c_to_k(0) == pytest.approx(273.15)


        def test_k_to_c():
            assert k_to_c(273.15) == pytest.approx(0)


        def test_roundtrip():
            assert k_to_c(c_to_k(25)) == pytest.approx(25)


        def test_f():
            assert c_to_f(100) == 212
        '''},
      [("units.py", "ABS_ZERO = 273.0", "ABS_ZERO = 273.15"),
       ("units.py", "return k - 273.0", "return k - ABS_ZERO")],
      tail="请定位问题并修复（不要修改测试文件），用 pytest 验证后提交。"),

    T("topo_cycle", 3, "logic", "`graph.topo_sort` 遇到有环的依赖时不抛出 ValueError，而是崩溃，`test_graph.py` 有测试失败。",
      {"graph.py": '''
        def topo_sort(graph):
            """依赖在前的拓扑序。graph: {节点: [依赖的节点, ...]}；存在环时抛出 ValueError。"""
            order, seen = [], set()

            def visit(n):
                if n in seen:
                    return
                for d in graph.get(n, []):
                    visit(d)
                seen.add(n)
                order.append(n)

            for n in graph:
                visit(n)
            return order
        ''',
       "test_graph.py": '''
        import pytest

        from graph import topo_sort


        def test_diamond():
            g = {"app": ["lib", "util"], "lib": ["core"], "util": ["core"], "core": []}
            order = topo_sort(g)
            assert sorted(order) == sorted(g)
            assert order.index("core") < order.index("lib") < order.index("app")
            assert order.index("core") < order.index("util") < order.index("app")


        def test_cycle():
            with pytest.raises(ValueError):
                topo_sort({"a": ["b"], "b": ["a"]})


        def test_self_loop():
            with pytest.raises(ValueError):
                topo_sort({"a": ["a"]})
        '''},
      [("graph.py",
        "    order, seen = [], set()\n\n    def visit(n):\n        if n in seen:\n            return\n        for d in graph.get(n, []):\n            visit(d)\n        seen.add(n)\n        order.append(n)",
        "    order, seen, visiting = [], set(), set()\n\n    def visit(n):\n        if n in seen:\n            return\n        if n in visiting:\n            raise ValueError(f\"cycle detected at {n}\")\n        visiting.add(n)\n        for d in graph.get(n, []):\n            visit(d)\n        visiting.discard(n)\n        seen.add(n)\n        order.append(n)")],
      tail="请定位问题并修复（不要修改测试文件），用 pytest 验证后提交。"),

    T("transfer_atomic", 3, "multifile", "`transfer.transfer` 在目标账户已关闭时，转出方的钱却被扣掉了，`test_transfer.py` 有测试失败。",
      {"account.py": '''
        class ClosedAccount(Exception):
            pass


        class Account:
            def __init__(self, balance=0, closed=False):
                self.balance = balance
                self.closed = closed

            def deposit(self, amount):
                if self.closed:
                    raise ClosedAccount("account is closed")
                self.balance += amount

            def withdraw(self, amount):
                if self.closed:
                    raise ClosedAccount("account is closed")
                if amount > self.balance:
                    raise ValueError("insufficient funds")
                self.balance -= amount
        ''',
       "transfer.py": '''
        from account import Account


        def transfer(src: Account, dst: Account, amount):
            """原子转账：任何一步失败，两个账户的余额都必须保持不变。"""
            src.withdraw(amount)
            dst.deposit(amount)
        ''',
       "test_transfer.py": '''
        import pytest

        from account import Account, ClosedAccount
        from transfer import transfer


        def test_ok():
            a, b = Account(100), Account(0)
            transfer(a, b, 30)
            assert (a.balance, b.balance) == (70, 30)


        def test_dst_closed_rolls_back():
            a, b = Account(100), Account(0, closed=True)
            with pytest.raises(ClosedAccount):
                transfer(a, b, 30)
            assert (a.balance, b.balance) == (100, 0)


        def test_insufficient():
            a, b = Account(10), Account(0)
            with pytest.raises(ValueError):
                transfer(a, b, 30)
            assert (a.balance, b.balance) == (10, 0)
        '''},
      [("transfer.py", "    src.withdraw(amount)\n    dst.deposit(amount)",
        "    src.withdraw(amount)\n    try:\n        dst.deposit(amount)\n    except Exception:\n        src.deposit(amount)\n        raise")],
      tail="请定位问题并修复（不要修改测试文件），用 pytest 验证后提交。"),

    T("log_levels", 3, "multifile", "`report.render` 统计出的错误数总是 0，`test_report.py` 有测试失败。",
      {"logparser.py": '''
        def parse_line(line):
            """'2024-01-01 12:00:00 ERROR something broke' -> {'ts', 'level', 'msg'}，level 保持原样（大写）。"""
            date, time, level, msg = line.split(" ", 3)
            return {"ts": f"{date} {time}", "level": level.lower(), "msg": msg}
        ''',
       "stats.py": '''
        def count_level(records, level):
            return sum(1 for r in records if r["level"] == level)


        def error_rate(records):
            return count_level(records, "ERROR") / len(records) if records else 0.0
        ''',
       "report.py": '''
        from logparser import parse_line
        from stats import count_level, error_rate


        def render(lines):
            recs = [parse_line(l) for l in lines]
            return f"errors={count_level(recs, 'ERROR')} total={len(recs)} rate={error_rate(recs) * 100:.1f}%"
        ''',
       "test_report.py": '''
        from report import render

        LINES = [
            "2024-01-01 12:00:00 INFO started",
            "2024-01-01 12:00:01 ERROR disk full",
            "2024-01-01 12:00:02 WARN slow",
            "2024-01-01 12:00:03 ERROR timeout",
        ]


        def test_render():
            assert render(LINES) == "errors=2 total=4 rate=50.0%"


        def test_empty():
            assert render([]) == "errors=0 total=0 rate=0.0%"
        '''},
      [("logparser.py", '"level": level.lower()', '"level": level')],
      tail="请定位问题并修复（不要修改测试文件），用 pytest 验证后提交。"),

    T("intervals_merge", 3, "two_edits", "`intervals.merge_intervals` 对未排序或首尾相接的区间合并错误，`test_intervals.py` 有测试失败。",
      {"intervals.py": '''
        def merge_intervals(intervals):
            """合并重叠或相接的区间。[[1,3],[3,5]] -> [[1,5]]；输入可能未排序，且不应被修改。"""
            out = []
            for start, end in intervals:
                if out and start < out[-1][1]:
                    out[-1][1] = max(out[-1][1], end)
                else:
                    out.append([start, end])
            return out
        ''',
       "test_intervals.py": '''
        from intervals import merge_intervals


        def test_sorted_overlap():
            assert merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]


        def test_unsorted():
            assert merge_intervals([[8, 10], [1, 3], [2, 6]]) == [[1, 6], [8, 10]]


        def test_touching():
            assert merge_intervals([[1, 3], [3, 5]]) == [[1, 5]]


        def test_input_not_mutated():
            data = [[5, 6], [1, 2]]
            merge_intervals(data)
            assert data == [[5, 6], [1, 2]]
        '''},
      [("intervals.py", "for start, end in intervals:", "for start, end in sorted(intervals):"),
       ("intervals.py", "start < out[-1][1]", "start <= out[-1][1]")],
      tail="请定位问题并修复（不要修改测试文件），用 pytest 验证后提交。"),

    T("etl_boundary", 3, "multifile", "`load.run` 把刚好 18 岁的人漏掉了，`test_etl.py` 有测试失败。",
      {"extract.py": '''
        def extract(text):
            """每行 'name,age' -> {'name': str, 'age': int}，忽略空行。"""
            rows = []
            for line in text.splitlines():
                if not line.strip():
                    continue
                name, age = line.split(",")
                rows.append({"name": name.strip(), "age": int(age)})
            return rows
        ''',
       "transform.py": '''
        def adults(rows):
            """年满 18 岁（含 18）的成年人。"""
            return [r for r in rows if r["age"] > 18]
        ''',
       "load.py": '''
        from extract import extract
        from transform import adults


        def run(text):
            return sorted(r["name"] for r in adults(extract(text)))
        ''',
       "test_etl.py": '''
        from load import run


        def test_boundary():
            assert run("ann,18\\nbob,17\\ncid,30\\n\\n") == ["ann", "cid"]


        def test_none():
            assert run("x,3\\ny,5") == []
        '''},
      [("transform.py", 'r["age"] > 18', 'r["age"] >= 18')],
      tail="请定位问题并修复（不要修改测试文件），用 pytest 验证后提交。"),
]
