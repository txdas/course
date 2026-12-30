"""L1：单函数小 bug。"""
from . import T

TASKS = [
    T("clamp", 1, "operator", "`mathutil.clamp` 的结果不对，`test_mathutil.py` 有测试失败。",
      {"mathutil.py": '''
        def clamp(x, lo, hi):
            """把 x 限制在 [lo, hi] 区间内。"""
            return min(lo, max(x, hi))
        ''',
       "test_mathutil.py": '''
        from mathutil import clamp


        def test_inside():
            assert clamp(5, 0, 10) == 5


        def test_low():
            assert clamp(-1, 0, 10) == 0


        def test_high():
            assert clamp(11, 0, 10) == 10
        '''},
      [("mathutil.py", "return min(lo, max(x, hi))", "return max(lo, min(x, hi))")]),

    T("count_vowels", 1, "case", "`strutil.count_vowels` 对大写字母统计不对，`test_strutil.py` 有测试失败。",
      {"strutil.py": '''
        def count_vowels(s):
            """统计字符串中元音字母(aeiou)的个数，不区分大小写。"""
            return sum(1 for c in s if c in "aeiou")
        ''',
       "test_strutil.py": '''
        from strutil import count_vowels


        def test_lower():
            assert count_vowels("hello") == 2


        def test_upper():
            assert count_vowels("AEIOU") == 5


        def test_empty():
            assert count_vowels("") == 0
        '''},
      [("strutil.py", 'if c in "aeiou"', 'if c.lower() in "aeiou"')]),

    T("second_largest", 1, "logic", "`ranking.second_largest` 遇到重复数字时结果不对，`test_ranking.py` 有测试失败。",
      {"ranking.py": '''
        def second_largest(nums):
            """返回列表中第二大的不同数值。"""
            return sorted(nums)[1]
        ''',
       "test_ranking.py": '''
        from ranking import second_largest


        def test_simple():
            assert second_largest([1, 2, 3]) == 2


        def test_duplicates():
            assert second_largest([5, 5, 3]) == 3


        def test_mixed():
            assert second_largest([10, 9, 9, 8]) == 9
        '''},
      [("ranking.py", "return sorted(nums)[1]", "return sorted(set(nums), reverse=True)[1]")]),

    T("avg_empty", 1, "edge", "`stats.average` 传入空列表时报错，`test_stats.py` 有测试失败。",
      {"stats.py": '''
        def average(nums):
            """返回平均值；空列表返回 0.0。"""
            return sum(nums) / len(nums)
        ''',
       "test_stats.py": '''
        from stats import average


        def test_normal():
            assert average([1, 2, 3]) == 2


        def test_empty():
            assert average([]) == 0.0
        '''},
      [("stats.py", "    return sum(nums) / len(nums)", "    if not nums:\n        return 0.0\n    return sum(nums) / len(nums)")]),

    T("c_to_f", 1, "operator", "`temp.to_fahrenheit` 换算结果不对，`test_temp.py` 有测试失败。",
      {"temp.py": '''
        def to_fahrenheit(c):
            """摄氏度转华氏度。"""
            return c * 9 / 5 - 32
        ''',
       "test_temp.py": '''
        from temp import to_fahrenheit


        def test_freezing():
            assert to_fahrenheit(0) == 32


        def test_boiling():
            assert to_fahrenheit(100) == 212


        def test_equal_point():
            assert to_fahrenheit(-40) == -40
        '''},
      [("temp.py", "c * 9 / 5 - 32", "c * 9 / 5 + 32")]),

    T("is_leap", 1, "logic", "`cal.is_leap` 对某些年份判断错误，`test_cal.py` 有测试失败。",
      {"cal.py": '''
        def is_leap(year):
            """判断是否闰年：能被4整除且不能被100整除，或者能被400整除。"""
            return year % 4 == 0 and year % 100 != 0
        ''',
       "test_cal.py": '''
        from cal import is_leap


        def test_common():
            assert is_leap(2024) and not is_leap(2023)


        def test_century():
            assert not is_leap(1900)


        def test_400():
            assert is_leap(2000)
        '''},
      [("cal.py", "return year % 4 == 0 and year % 100 != 0",
        "return (year % 4 == 0 and year % 100 != 0) or year % 400 == 0")]),

    T("reverse_words", 1, "string", "`textutil.reverse_words` 的行为不对，`test_textutil.py` 有测试失败。",
      {"textutil.py": '''
        def reverse_words(s):
            """反转单词顺序："hello big world" -> "world big hello"。"""
            return s[::-1]
        ''',
       "test_textutil.py": '''
        from textutil import reverse_words


        def test_basic():
            assert reverse_words("hello big world") == "world big hello"


        def test_single():
            assert reverse_words("a") == "a"


        def test_spaces():
            assert reverse_words("  x  y ") == "y x"
        '''},
      [("textutil.py", "return s[::-1]", 'return " ".join(s.split()[::-1])')]),

    T("unique_order", 1, "logic", "`dedupe.unique` 去重后顺序被打乱，`test_dedupe.py` 有测试失败。",
      {"dedupe.py": '''
        def unique(items):
            """去重并保持首次出现的顺序。"""
            return list(set(items))
        ''',
       "test_dedupe.py": '''
        from dedupe import unique


        def test_ints():
            assert unique([3, 1, 3, 2, 1]) == [3, 1, 2]


        def test_empty():
            assert unique([]) == []
        '''},
      [("dedupe.py", "return list(set(items))", "return list(dict.fromkeys(items))")]),

    T("last_n", 1, "edge", "`listutil.last_n` 在 n 为 0 时结果不对，`test_listutil.py` 有测试失败。",
      {"listutil.py": '''
        def last_n(lst, n):
            """返回列表最后 n 个元素；n 为 0 返回空列表；n 超过长度返回整个列表。"""
            return lst[-n:]
        ''',
       "test_listutil.py": '''
        from listutil import last_n


        def test_normal():
            assert last_n([1, 2, 3, 4], 2) == [3, 4]


        def test_zero():
            assert last_n([1, 2, 3], 0) == []


        def test_too_many():
            assert last_n([1, 2], 5) == [1, 2]
        '''},
      [("listutil.py", "return lst[-n:]", "return lst[max(len(lst) - n, 0):] if n > 0 else []")]),

    T("title_case", 1, "string", "`fmt.title_case` 只处理了整句的首字母，`test_fmt.py` 有测试失败。",
      {"fmt.py": '''
        def title_case(s):
            """每个单词首字母大写，其余小写。"""
            return s.capitalize()
        ''',
       "test_fmt.py": '''
        from fmt import title_case


        def test_basic():
            assert title_case("hello world") == "Hello World"


        def test_mixed():
            assert title_case("mIxEd cAsE") == "Mixed Case"


        def test_one():
            assert title_case("one") == "One"
        '''},
      [("fmt.py", "return s.capitalize()", 'return " ".join(w.capitalize() for w in s.split())')]),

    T("percent", 1, "numeric", "`ratio.percent` 的结果总是 0 或整数百分比，`test_ratio.py` 有测试失败。",
      {"ratio.py": '''
        def percent(part, total):
            """返回 part 占 total 的百分比，保留 1 位小数。"""
            return part // total * 100
        ''',
       "test_ratio.py": '''
        from ratio import percent


        def test_quarter():
            assert percent(1, 4) == 25.0


        def test_third():
            assert percent(1, 3) == 33.3


        def test_zero():
            assert percent(0, 5) == 0.0
        '''},
      [("ratio.py", "return part // total * 100", "return round(part / total * 100, 1)")]),

    T("sum_digits", 1, "edge", "`digits.sum_digits` 对负数返回 0，`test_digits.py` 有测试失败。",
      {"digits.py": '''
        def sum_digits(n):
            """返回整数各位数字之和，负数按绝对值计算。"""
            total = 0
            while n > 0:
                total += n % 10
                n //= 10
            return total
        ''',
       "test_digits.py": '''
        from digits import sum_digits


        def test_positive():
            assert sum_digits(123) == 6


        def test_negative():
            assert sum_digits(-45) == 9


        def test_zero():
            assert sum_digits(0) == 0
        '''},
      [("digits.py", "    total = 0\n    while n > 0:", "    n = abs(n)\n    total = 0\n    while n > 0:")]),

    T("merge_dicts", 1, "logic", "`dictutil.merge` 在键冲突时用了错误的一方，`test_dictutil.py` 有测试失败。",
      {"dictutil.py": '''
        def merge(a, b):
            """合并两个字典，键冲突时以 b 为准。"""
            return {**b, **a}
        ''',
       "test_dictutil.py": '''
        from dictutil import merge


        def test_conflict():
            assert merge({"x": 1, "y": 2}, {"y": 3}) == {"x": 1, "y": 3}


        def test_disjoint():
            assert merge({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}
        '''},
      [("dictutil.py", "return {**b, **a}", "return {**a, **b}")]),

    T("binary_search", 1, "boundary", "`search.binary_search` 有时找不到存在的元素，`test_search.py` 有测试失败。",
      {"search.py": '''
        def binary_search(arr, target):
            """在升序列表中查找 target，返回下标；找不到返回 -1。"""
            lo, hi = 0, len(arr) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if arr[mid] == target:
                    return mid
                if arr[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid - 1
            return -1
        ''',
       "test_search.py": '''
        from search import binary_search


        def test_found_middle():
            assert binary_search([1, 3, 5, 7, 9], 5) == 2


        def test_found_last():
            assert binary_search([1, 3, 5, 7], 7) == 3


        def test_single():
            assert binary_search([5], 5) == 0


        def test_missing():
            assert binary_search([1, 3, 5], 4) == -1
        '''},
      [("search.py", "while lo < hi:", "while lo <= hi:")]),

    T("compress_rle", 1, "boundary", "`rle.compress` 的结果缺少最后一组字符，`test_rle.py` 有测试失败。",
      {"rle.py": '''
        def compress(s):
            """游程编码："aaabb" -> "a3b2"。"""
            if not s:
                return ""
            out, cur, n = [], s[0], 1
            for c in s[1:]:
                if c == cur:
                    n += 1
                else:
                    out.append(f"{cur}{n}")
                    cur, n = c, 1
            return "".join(out)
        ''',
       "test_rle.py": '''
        from rle import compress


        def test_basic():
            assert compress("aaabb") == "a3b2"


        def test_singles():
            assert compress("abc") == "a1b1c1"


        def test_empty():
            assert compress("") == ""


        def test_one_group():
            assert compress("zzzz") == "z4"
        '''},
      [("rle.py", '    return "".join(out)', '    out.append(f"{cur}{n}")\n    return "".join(out)')]),

    T("get_default", 1, "logic", "`lookup.get_or_default` 对值为 0 或空串的键返回了默认值，`test_lookup.py` 有测试失败。",
      {"lookup.py": '''
        def get_or_default(d, key, default=None):
            """返回 d[key]；键不存在时返回 default（值为 0、空串等"假值"时也应原样返回）。"""
            return d.get(key) or default
        ''',
       "test_lookup.py": '''
        from lookup import get_or_default


        def test_zero():
            assert get_or_default({"a": 0}, "a", 5) == 0


        def test_missing():
            assert get_or_default({}, "a", 5) == 5


        def test_empty_string():
            assert get_or_default({"a": ""}, "a", "x") == ""
        '''},
      [("lookup.py", "return d.get(key) or default", "return d.get(key, default)")]),
]
