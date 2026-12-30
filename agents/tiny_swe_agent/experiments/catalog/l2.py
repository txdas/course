"""L2：多函数/类/多文件，需要先定位，部分需要两处修改。"""
from . import T

TASKS = [
    T("stack_peek", 2, "state", "`stack.Stack.peek` 调用后栈顶元素消失了，`test_stack.py` 有测试失败。",
      {"stack.py": '''
        class Stack:
            def __init__(self):
                self.items = []

            def push(self, x):
                self.items.append(x)

            def pop(self):
                if not self.items:
                    raise IndexError("pop from empty stack")
                return self.items.pop()

            def peek(self):
                """查看栈顶元素但不弹出。"""
                if not self.items:
                    raise IndexError("peek from empty stack")
                return self.items.pop()

            def size(self):
                return len(self.items)
        ''',
       "test_stack.py": '''
        from stack import Stack


        def test_peek_keeps_item():
            s = Stack()
            s.push(1)
            s.push(2)
            assert s.peek() == 2
            assert s.size() == 2


        def test_pop_then_peek():
            s = Stack()
            s.push(1)
            s.push(2)
            assert s.pop() == 2
            assert s.peek() == 1
        '''},
      [("stack.py", 'raise IndexError("peek from empty stack")\n        return self.items.pop()',
        'raise IndexError("peek from empty stack")\n        return self.items[-1]')]),

    T("bag_default", 2, "state", "`bag.Bag` 的不同实例之间共享了数据，`test_bag.py` 有测试失败。",
      {"bag.py": '''
        class Bag:
            def __init__(self, items=[]):
                self.items = items

            def add(self, x):
                self.items.append(x)

            def count(self):
                return len(self.items)
        ''',
       "test_bag.py": '''
        from bag import Bag


        def test_instances_independent():
            a = Bag()
            a.add(1)
            b = Bag()
            assert b.count() == 0


        def test_initial_items_not_mutated():
            data = [1]
            Bag(data).add(2)
            assert data == [1]
        '''},
      [("bag.py", "    def __init__(self, items=[]):\n        self.items = items\n",
        "    def __init__(self, items=None):\n        self.items = list(items) if items is not None else []\n")]),

    T("cart_discount", 2, "multifile", "`cart.Cart.total` 计算折扣后的总价不对，`test_cart.py` 有测试失败。",
      {"models.py": '''
        class Item:
            def __init__(self, name, price, qty=1):
                self.name = name
                self.price = price
                self.qty = qty
        ''',
       "cart.py": '''
        class Cart:
            def __init__(self):
                self.items = []

            def add(self, item):
                self.items.append(item)

            def subtotal(self):
                return sum(i.price * i.qty for i in self.items)

            def total(self, discount=0.0):
                """discount 为折扣比例，如 0.1 表示打九折。"""
                return self.subtotal() * discount
        ''',
       "test_cart.py": '''
        import pytest

        from cart import Cart
        from models import Item


        def make():
            c = Cart()
            c.add(Item("a", 10, 2))
            c.add(Item("b", 5))
            return c


        def test_no_discount():
            assert make().total() == 25


        def test_discount():
            assert make().total(0.2) == pytest.approx(20.0)
        '''},
      [("cart.py", "return self.subtotal() * discount", "return self.subtotal() * (1 - discount)")]),

    T("queue_two_stacks", 2, "state", "`queue2.Queue` 在入队和出队交替进行时顺序错乱，`test_queue2.py` 有测试失败。",
      {"queue2.py": '''
        class Queue:
            """用两个栈实现的先进先出队列。"""

            def __init__(self):
                self._in = []
                self._out = []

            def enqueue(self, x):
                self._in.append(x)

            def dequeue(self):
                while self._in:
                    self._out.append(self._in.pop())
                return self._out.pop()

            def __len__(self):
                return len(self._in) + len(self._out)
        ''',
       "test_queue2.py": '''
        from queue2 import Queue


        def test_fifo():
            q = Queue()
            for i in (1, 2, 3):
                q.enqueue(i)
            assert [q.dequeue() for _ in range(3)] == [1, 2, 3]


        def test_interleaved():
            q = Queue()
            q.enqueue(1)
            q.enqueue(2)
            assert q.dequeue() == 1
            q.enqueue(3)
            assert q.dequeue() == 2
            assert q.dequeue() == 3
            assert len(q) == 0
        '''},
      [("queue2.py", "        while self._in:\n            self._out.append(self._in.pop())\n",
        "        if not self._out:\n            while self._in:\n                self._out.append(self._in.pop())\n")]),

    T("ledger_balance", 2, "multifile", "`report.summary` 输出的余额不对，`test_report.py` 有测试失败。",
      {"ledger.py": '''
        from collections import namedtuple

        Entry = namedtuple("Entry", ["kind", "amount"])  # kind: "deposit" 或 "withdraw"


        def balance(entries):
            """存入为正，取出为负，返回账户余额。"""
            total = 0
            for e in entries:
                if e.kind == "deposit":
                    total += e.amount
                else:
                    total += e.amount
            return total
        ''',
       "report.py": '''
        from ledger import balance


        def summary(entries):
            return f"entries={len(entries)} balance={balance(entries)}"
        ''',
       "test_report.py": '''
        from ledger import Entry
        from report import summary


        def test_summary():
            entries = [Entry("deposit", 100), Entry("withdraw", 30)]
            assert summary(entries) == "entries=2 balance=70"


        def test_only_withdraw():
            assert summary([Entry("withdraw", 5)]) == "entries=1 balance=-5"
        '''},
      [("ledger.py", "        else:\n            total += e.amount", "        else:\n            total -= e.amount")]),

    T("lru_get", 2, "state", "`lru.LRU` 在读取之后仍把该元素当作最久未使用，`test_lru.py` 有测试失败。",
      {"lru.py": '''
        from collections import OrderedDict


        class LRU:
            def __init__(self, capacity):
                self.capacity = capacity
                self.data = OrderedDict()

            def get(self, key):
                if key not in self.data:
                    return None
                return self.data[key]

            def put(self, key, value):
                if key in self.data:
                    self.data.move_to_end(key)
                self.data[key] = value
                if len(self.data) > self.capacity:
                    self.data.popitem(last=False)
        ''',
       "test_lru.py": '''
        from lru import LRU


        def test_get_refreshes():
            c = LRU(2)
            c.put("a", 1)
            c.put("b", 2)
            assert c.get("a") == 1
            c.put("c", 3)
            assert c.get("b") is None
            assert c.get("a") == 1
            assert c.get("c") == 3


        def test_evict_oldest():
            c = LRU(1)
            c.put("a", 1)
            c.put("b", 2)
            assert c.get("a") is None
        '''},
      [("lru.py", "        return self.data[key]\n\n    def put",
        "        self.data.move_to_end(key)\n        return self.data[key]\n\n    def put")]),

    T("leap_cross", 2, "multifile", "`dates.days_in_month(2000, 2)` 的结果不对，`test_dates.py` 有测试失败。",
      {"leap.py": '''
        def is_leap(year):
            return year % 4 == 0 and year % 100 != 0
        ''',
       "dates.py": '''
        from leap import is_leap

        DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


        def days_in_month(year, month):
            if month == 2 and is_leap(year):
                return 29
            return DAYS[month - 1]
        ''',
       "test_dates.py": '''
        from dates import days_in_month


        def test_leap_400():
            assert days_in_month(2000, 2) == 29


        def test_century_not_leap():
            assert days_in_month(1900, 2) == 28


        def test_normal():
            assert days_in_month(2024, 2) == 29
            assert days_in_month(2023, 4) == 30
        '''},
      [("leap.py", "return year % 4 == 0 and year % 100 != 0",
        "return (year % 4 == 0 and year % 100 != 0) or year % 400 == 0")]),

    T("inventory_remove", 2, "edge", "`inventory.Inventory.remove` 允许库存变成负数，`test_inventory.py` 有测试失败。",
      {"inventory.py": '''
        class Inventory:
            def __init__(self):
                self.stock = {}

            def add(self, item, qty):
                self.stock[item] = self.stock.get(item, 0) + qty

            def remove(self, item, qty):
                """取出 qty 件；库存不足时抛出 ValueError，且库存保持不变。"""
                self.stock[item] = self.stock.get(item, 0) - qty
                return self.stock[item]
        ''',
       "test_inventory.py": '''
        import pytest

        from inventory import Inventory


        def test_remove():
            inv = Inventory()
            inv.add("x", 5)
            assert inv.remove("x", 3) == 2


        def test_insufficient():
            inv = Inventory()
            inv.add("x", 2)
            with pytest.raises(ValueError):
                inv.remove("x", 10)
            assert inv.stock["x"] == 2
        '''},
      [("inventory.py", "        self.stock[item] = self.stock.get(item, 0) - qty\n        return self.stock[item]",
        '        have = self.stock.get(item, 0)\n        if qty > have:\n            raise ValueError("insufficient stock")\n        self.stock[item] = have - qty\n        return self.stock[item]')]),

    T("transpose_rect", 2, "boundary", "`matrix.transpose` 对非方阵结果不对，`test_matrix.py` 有测试失败。",
      {"matrix.py": '''
        def transpose(m):
            """转置矩阵（行数与列数可以不同）。"""
            return [[row[i] for row in m] for i in range(len(m))]
        ''',
       "test_matrix.py": '''
        from matrix import transpose


        def test_rect():
            assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]


        def test_square():
            assert transpose([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]
        '''},
      [("matrix.py", "range(len(m))", "range(len(m[0]))")]),

    T("apostrophe_tokens", 2, "multifile", "`counter.top` 把 don't 拆成了 don 和 t，`test_counter.py` 有测试失败。",
      {"tokenizer.py": '''
        import re


        def tokenize(text):
            """小写化并切出单词；保留词内撇号，如 don't。"""
            return re.findall(r"[a-z]+", text.lower())
        ''',
       "counter.py": '''
        from collections import Counter

        from tokenizer import tokenize


        def top(text, n):
            return Counter(tokenize(text)).most_common(n)
        ''',
       "test_counter.py": '''
        from counter import top


        def test_apostrophe():
            assert top("Don't stop. Don't!", 2) == [("don't", 2), ("stop", 1)]


        def test_plain():
            assert top("a b a", 1) == [("a", 2)]
        '''},
      [("tokenizer.py", 'r"[a-z]+"', 'r"[a-z]+(?:\'[a-z]+)?"')]),

    T("rate_limiter", 2, "boundary", "`rate.RateLimiter` 在窗口边界上的行为不对，`test_rate.py` 有测试失败。",
      {"rate.py": '''
        class RateLimiter:
            """滑动窗口限流：任意长度为 window 的时间窗口内最多允许 limit 次。"""

            def __init__(self, limit, window):
                self.limit = limit
                self.window = window
                self.calls = []

            def allow(self, now):
                self.calls = [t for t in self.calls if now - t <= self.window]
                if len(self.calls) >= self.limit:
                    return False
                self.calls.append(now)
                return True
        ''',
       "test_rate.py": '''
        from rate import RateLimiter


        def test_window_boundary():
            r = RateLimiter(2, 10)
            assert r.allow(0)
            assert r.allow(5)
            assert not r.allow(9)
            assert r.allow(10)
            assert not r.allow(14)
            assert r.allow(15)
        '''},
      [("rate.py", "now - t <= self.window", "now - t < self.window")]),

    T("pagination", 2, "two_edits", "`page` 模块的分页函数有两处问题（取页内容和总页数），`test_page.py` 有测试失败。",
      {"page.py": '''
        def paginate(items, page, size):
            """第 page 页（从 1 开始）的元素。"""
            start = page * size
            return items[start:start + size]


        def total_pages(n_items, size):
            """总页数（向上取整）。"""
            return n_items // size
        ''',
       "test_page.py": '''
        from page import paginate, total_pages


        def test_first_page():
            assert paginate(list(range(10)), 1, 4) == [0, 1, 2, 3]


        def test_last_page():
            assert paginate(list(range(10)), 3, 4) == [8, 9]


        def test_total_pages():
            assert total_pages(10, 4) == 3
            assert total_pages(8, 4) == 2
        '''},
      [("page.py", "start = page * size", "start = (page - 1) * size"),
       ("page.py", "return n_items // size", "return -(-n_items // size)")]),

    T("roman_numerals", 2, "data", "`roman.to_roman` 对某些数字转换错误，`test_roman.py` 有测试失败。",
      {"roman.py": '''
        TABLE = [
            (1000, "M"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
            (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
        ]


        def to_roman(n):
            out = []
            for value, sym in TABLE:
                while n >= value:
                    out.append(sym)
                    n -= value
            return "".join(out)
        ''',
       "test_roman.py": '''
        from roman import to_roman


        def test_small():
            assert to_roman(4) == "IV"
            assert to_roman(9) == "IX"


        def test_1994():
            assert to_roman(1994) == "MCMXCIV"


        def test_max():
            assert to_roman(3999) == "MMMCMXCIX"
        '''},
      [("roman.py", '(1000, "M"), (500, "D"),', '(1000, "M"), (900, "CM"), (500, "D"),')]),

    T("emitter_off", 2, "state", "`events.Emitter.off` 取消一个处理函数时把其他处理函数也删掉了，`test_events.py` 有测试失败。",
      {"events.py": '''
        class Emitter:
            def __init__(self):
                self.handlers = {}

            def on(self, event, fn):
                self.handlers.setdefault(event, []).append(fn)

            def off(self, event, fn):
                """取消注册某个处理函数，其他处理函数保留。"""
                self.handlers[event] = []

            def emit(self, event, *args):
                for fn in list(self.handlers.get(event, [])):
                    fn(*args)
        ''',
       "test_events.py": '''
        from events import Emitter


        def test_off_only_removes_one():
            calls = []
            a = lambda x: calls.append(("a", x))
            b = lambda x: calls.append(("b", x))
            e = Emitter()
            e.on("go", a)
            e.on("go", b)
            e.off("go", a)
            e.emit("go", 1)
            assert calls == [("b", 1)]


        def test_off_unknown_is_noop():
            e = Emitter()
            e.off("nothing", print)
        '''},
      [("events.py", "        self.handlers[event] = []",
        "        if fn in self.handlers.get(event, []):\n            self.handlers[event].remove(fn)")]),

    T("deep_merge", 2, "logic", "`config.deep_merge` 合并嵌套配置时把整个子字典覆盖掉了，`test_config.py` 有测试失败。",
      {"config.py": '''
        def deep_merge(a, b):
            """递归合并字典：b 覆盖 a；双方都是字典的键要递归合并，而不是整体覆盖。不修改入参。"""
            result = dict(a)
            for k, v in b.items():
                result[k] = v
            return result
        ''',
       "test_config.py": '''
        from config import deep_merge


        def test_nested():
            a = {"db": {"host": "x", "port": 1}, "debug": False}
            b = {"db": {"port": 2}}
            assert deep_merge(a, b) == {"db": {"host": "x", "port": 2}, "debug": False}
            assert a["db"]["port"] == 1


        def test_override_scalar():
            assert deep_merge({"a": 1}, {"a": 2}) == {"a": 2}
        '''},
      [("config.py", "        result[k] = v",
        "        if isinstance(v, dict) and isinstance(result.get(k), dict):\n            result[k] = deep_merge(result[k], v)\n        else:\n            result[k] = v")]),

    T("rpn_order", 2, "logic", "`rpn.eval_rpn` 对减法和除法结果不对，`test_rpn.py` 有测试失败。",
      {"rpn.py": '''
        import operator

        OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


        def eval_rpn(tokens):
            """计算逆波兰表达式，如 ["3", "4", "-"] -> -1。"""
            stack = []
            for t in tokens:
                if t in OPS:
                    a = stack.pop()
                    b = stack.pop()
                    stack.append(OPS[t](a, b))
                else:
                    stack.append(float(t))
            return stack[0]
        ''',
       "test_rpn.py": '''
        from rpn import eval_rpn


        def test_sub():
            assert eval_rpn(["3", "4", "-"]) == -1


        def test_div():
            assert eval_rpn(["8", "2", "/"]) == 4


        def test_mixed():
            assert eval_rpn(["2", "3", "+", "4", "*"]) == 20
        '''},
      [("rpn.py", "            a = stack.pop()\n            b = stack.pop()\n",
        "            b = stack.pop()\n            a = stack.pop()\n")]),

    T("slugify", 2, "string", "`slug.slugify` 对含标点和多个空格的标题生成的结果不对，`test_slug.py` 有测试失败。",
      {"slug.py": '''
        import re


        def slugify(text):
            """转小写，非字母数字的连续字符替换成单个连字符，并去掉首尾连字符。"""
            s = re.sub(r"[^A-Za-z0-9]", "-", text)
            return s.lower()
        ''',
       "test_slug.py": '''
        from slug import slugify


        def test_punct():
            assert slugify("Hello,  World!") == "hello-world"


        def test_numbers():
            assert slugify("  Python 3.12 ") == "python-3-12"


        def test_dashes():
            assert slugify("a--b") == "a-b"
        '''},
      [("slug.py", '    s = re.sub(r"[^A-Za-z0-9]", "-", text)\n    return s.lower()',
        '    s = re.sub(r"[^A-Za-z0-9]+", "-", text)\n    return s.strip("-").lower()')]),

    T("rank_students", 2, "logic", "`sortutil.rank` 在成绩相同时姓名顺序反了，`test_sortutil.py` 有测试失败。",
      {"sortutil.py": '''
        def rank(students):
            """按成绩从高到低排序；成绩相同时按姓名字母序从小到大。"""
            return sorted(students, key=lambda s: (s["grade"], s["name"]), reverse=True)
        ''',
       "test_sortutil.py": '''
        from sortutil import rank


        def test_tie_break():
            students = [{"name": "b", "grade": 90}, {"name": "a", "grade": 90}, {"name": "c", "grade": 95}]
            assert [s["name"] for s in rank(students)] == ["c", "a", "b"]
        '''},
      [("sortutil.py", 'key=lambda s: (s["grade"], s["name"]), reverse=True)', 'key=lambda s: (-s["grade"], s["name"]))')]),

    T("moving_avg", 2, "boundary", "`stats2.moving_average` 少算了最后一个窗口，`test_stats2.py` 有测试失败。",
      {"stats2.py": '''
        def moving_average(nums, w):
            """长度为 w 的滑动窗口平均值列表。"""
            return [sum(nums[i:i + w]) / w for i in range(len(nums) - w)]
        ''',
       "test_stats2.py": '''
        from stats2 import moving_average


        def test_w2():
            assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]


        def test_full_window():
            assert moving_average([1, 2, 3, 4], 4) == [2.5]
        '''},
      [("stats2.py", "range(len(nums) - w)", "range(len(nums) - w + 1)")]),

    T("flatten_dict", 2, "logic", "`flat.flatten_dict` 对三层嵌套的键名拼接不对，`test_flat.py` 有测试失败。",
      {"flat.py": '''
        def flatten_dict(d, prefix=""):
            """{"a": {"b": 1}} -> {"a.b": 1}。"""
            out = {}
            for k, v in d.items():
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    out.update(flatten_dict(v, k))
                else:
                    out[key] = v
            return out
        ''',
       "test_flat.py": '''
        from flat import flatten_dict


        def test_two_levels():
            assert flatten_dict({"a": {"b": 1}}) == {"a.b": 1}


        def test_three_levels():
            assert flatten_dict({"a": {"b": {"c": 1}}, "d": 2}) == {"a.b.c": 1, "d": 2}
        '''},
      [("flat.py", "flatten_dict(v, k)", "flatten_dict(v, key)")]),

    T("retry_times", 2, "boundary", "`retry.retry(times)` 实际尝试的次数比 times 少一次，`test_retry.py` 有测试失败。",
      {"retry.py": '''
        def retry(times):
            """失败时最多尝试 times 次；全部失败则抛出最后一次的异常。"""
            def deco(fn):
                def wrapper(*args, **kwargs):
                    last = None
                    for _ in range(times - 1):
                        try:
                            return fn(*args, **kwargs)
                        except Exception as e:
                            last = e
                    raise last
                return wrapper
            return deco
        ''',
       "test_retry.py": '''
        import pytest

        from retry import retry


        def test_succeeds_after_failures():
            calls = {"n": 0}

            @retry(3)
            def f():
                calls["n"] += 1
                if calls["n"] < 3:
                    raise ValueError("x")
                return "ok"

            assert f() == "ok"


        def test_always_fails_exact_attempts():
            calls = {"n": 0}

            @retry(3)
            def f():
                calls["n"] += 1
                raise ValueError("boom")

            with pytest.raises(ValueError):
                f()
            assert calls["n"] == 3


        def test_once():
            @retry(1)
            def f():
                return 7

            assert f() == 7
        '''},
      [("retry.py", "for _ in range(times - 1):", "for _ in range(times):")]),

    T("parse_query", 2, "logic", "`query.parse_query` 遇到重复的键时丢掉了前面的值，`test_query.py` 有测试失败。",
      {"query.py": '''
        def parse_query(qs):
            """'a=1&b=2&a=3' -> {'a': ['1', '3'], 'b': ['2']}；值中可能含 '='。"""
            out = {}
            for pair in qs.split("&"):
                if not pair:
                    continue
                k, v = pair.split("=", 1)
                out[k] = [v]
            return out
        ''',
       "test_query.py": '''
        from query import parse_query


        def test_repeated():
            assert parse_query("a=1&b=2&a=3") == {"a": ["1", "3"], "b": ["2"]}


        def test_equal_in_value():
            assert parse_query("x=a=b") == {"x": ["a=b"]}


        def test_empty():
            assert parse_query("") == {}
        '''},
      [("query.py", "        out[k] = [v]", "        out.setdefault(k, []).append(v)")]),

    T("recipe_qty", 2, "logic", "`recipe.parse_quantity` 无法正确解析带整数部分的分数，`test_recipe.py` 有测试失败。",
      {"recipe.py": '''
        from fractions import Fraction


        def parse_quantity(s):
            """解析配方用量："2" -> 2.0, "1/4" -> 0.25, "1 1/2" -> 1.5。"""
            parts = s.split()
            total = 0.0
            for p in parts[:1]:
                total += float(Fraction(p))
            return total


        def scale(qty, factor):
            return qty * factor
        ''',
       "test_recipe.py": '''
        from recipe import parse_quantity, scale


        def test_forms():
            assert parse_quantity("2") == 2.0
            assert parse_quantity("1/4") == 0.25
            assert parse_quantity("1 1/2") == 1.5


        def test_scale():
            assert scale(parse_quantity("1 1/2"), 2) == 3.0
        '''},
      [("recipe.py", "for p in parts[:1]:", "for p in parts:")]),

    T("store_cache", 2, "state", "`store.Store.keys` 在新增键之后仍返回旧结果，`test_store.py` 有测试失败。",
      {"store.py": '''
        class Store:
            def __init__(self):
                self._data = {}
                self._keys_cache = None

            def set(self, key, value):
                self._data[key] = value

            def delete(self, key):
                self._data.pop(key, None)
                self._keys_cache = None

            def keys(self):
                """返回按字母序排序的键列表（结果会被缓存）。"""
                if self._keys_cache is None:
                    self._keys_cache = sorted(self._data)
                return list(self._keys_cache)

            def get(self, key, default=None):
                return self._data.get(key, default)
        ''',
       "test_store.py": '''
        from store import Store


        def test_set_invalidates_cache():
            s = Store()
            s.set("b", 1)
            assert s.keys() == ["b"]
            s.set("a", 2)
            assert s.keys() == ["a", "b"]


        def test_delete():
            s = Store()
            s.set("a", 1)
            s.keys()
            s.delete("a")
            assert s.keys() == []
        '''},
      [("store.py", "    def set(self, key, value):\n        self._data[key] = value\n",
        "    def set(self, key, value):\n        self._data[key] = value\n        self._keys_cache = None\n")]),

    T("csv_quotes", 2, "two_edits", "`csvparse.parse_csv` 不能处理带引号且含逗号的字段，`test_csvparse.py` 有测试失败。",
      {"csvparse.py": '''
        def parse_csv(text):
            """解析 CSV：支持双引号包裹且含逗号的字段，返回行列表。"""
            return [line.split(",") for line in text.splitlines()]
        ''',
       "test_csvparse.py": '''
        from csvparse import parse_csv


        def test_quoted():
            assert parse_csv('a,"b,c",d\\n1,2,3') == [["a", "b,c", "d"], ["1", "2", "3"]]


        def test_plain():
            assert parse_csv("x,y") == [["x", "y"]]
        '''},
      [("csvparse.py", "def parse_csv(text):", "import csv\n\n\ndef parse_csv(text):"),
       ("csvparse.py", 'return [line.split(",") for line in text.splitlines()]', "return list(csv.reader(text.splitlines()))")]),

    T("tier_discount", 2, "spec", "`pricing.tier_discount` 的折扣档位不对，规则见 `README.md`，`test_pricing.py` 有测试失败。",
      {"README.md": '''
        # 折扣规则
        订单金额达到以下档位享受对应价格系数（取最高适用档）：

        | 金额 | 系数 |
        |---|---|
        | < 100 | 1.0 |
        | >= 100 | 0.9 |
        | >= 500 | 0.8 |
        | >= 1000 | 0.7 |
        ''',
       "pricing.py": '''
        def tier_discount(amount):
            """返回价格系数，规则见 README.md。"""
            if amount >= 100:
                return 0.9
            elif amount >= 500:
                return 0.8
            elif amount >= 1000:
                return 0.7
            return 1.0
        ''',
       "test_pricing.py": '''
        from pricing import tier_discount


        def test_tiers():
            assert tier_discount(50) == 1.0
            assert tier_discount(100) == 0.9
            assert tier_discount(499) == 0.9
            assert tier_discount(500) == 0.8
            assert tier_discount(999) == 0.8
            assert tier_discount(1000) == 0.7
        '''},
      [("pricing.py", "    if amount >= 100:\n        return 0.9\n    elif amount >= 500:\n        return 0.8\n    elif amount >= 1000:\n        return 0.7\n    return 1.0",
        "    if amount >= 1000:\n        return 0.7\n    elif amount >= 500:\n        return 0.8\n    elif amount >= 100:\n        return 0.9\n    return 1.0")]),

    T("to_cents", 2, "numeric", "`money.to_cents` 对某些价格少算了 1 分，`test_money.py` 有测试失败。",
      {"money.py": '''
        def to_cents(price):
            """把以元为单位的浮点价格转成整数分。"""
            return int(price * 100)


        def sum_cents(prices):
            return sum(to_cents(p) for p in prices)
        ''',
       "test_money.py": '''
        from money import sum_cents, to_cents


        def test_to_cents():
            assert to_cents(19.99) == 1999
            assert to_cents(0.1 + 0.2) == 30


        def test_sum():
            assert sum_cents([19.99, 5.01]) == 2500
        '''},
      [("money.py", "return int(price * 100)", "return round(price * 100)")]),

    T("tictactoe_anti", 2, "logic", "`ttt.Board.winner` 检测不到沿反对角线获胜，`test_ttt.py` 有测试失败。",
      {"ttt.py": '''
        class Board:
            def __init__(self, cells):
                self.cells = cells  # 3x3 列表，元素为 "X"、"O" 或 " "

            def lines(self):
                rows = [list(r) for r in self.cells]
                cols = [[self.cells[r][c] for r in range(3)] for c in range(3)]
                diag = [self.cells[i][i] for i in range(3)]
                anti = [self.cells[i][i] for i in range(3)]
                return rows + cols + [diag, anti]

            def winner(self):
                for line in self.lines():
                    if line[0] != " " and line.count(line[0]) == 3:
                        return line[0]
                return None
        ''',
       "test_ttt.py": '''
        from ttt import Board


        def test_row_and_diag():
            assert Board([["X", "X", "X"], [" ", "O", " "], ["O", " ", " "]]).winner() == "X"
            assert Board([["O", "X", " "], ["X", "O", " "], [" ", " ", "O"]]).winner() == "O"


        def test_anti_diagonal():
            assert Board([[" ", " ", "X"], [" ", "X", "O"], ["X", "O", " "]]).winner() == "X"


        def test_no_winner():
            assert Board([["X", "O", "X"], ["X", "O", "O"], ["O", "X", "X"]]).winner() is None
        '''},
      [("ttt.py", "anti = [self.cells[i][i] for i in range(3)]", "anti = [self.cells[i][2 - i] for i in range(3)]")]),

    T("memoize_kwargs", 2, "state", "`memo.memoize` 对只有关键字参数不同的调用返回了缓存的旧结果，`test_memo.py` 有测试失败。",
      {"memo.py": '''
        def memoize(fn):
            """缓存函数结果；位置参数和关键字参数都要参与缓存键。"""
            cache = {}

            def wrapper(*args, **kwargs):
                key = args
                if key not in cache:
                    cache[key] = fn(*args, **kwargs)
                return cache[key]

            return wrapper
        ''',
       "test_memo.py": '''
        from memo import memoize


        def test_kwargs_distinguish():
            calls = []

            @memoize
            def f(a, x=0):
                calls.append((a, x))
                return a + x

            assert f(1, x=2) == 3
            assert f(1, x=3) == 4


        def test_cached():
            calls = []

            @memoize
            def f(a):
                calls.append(a)
                return a * 2

            f(2)
            f(2)
            assert calls == [2]
        '''},
      [("memo.py", "        key = args", "        key = (args, tuple(sorted(kwargs.items())))")]),
]
