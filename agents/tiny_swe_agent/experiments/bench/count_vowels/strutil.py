def count_vowels(s):
    """统计字符串中元音字母(aeiou)的个数，不区分大小写。"""
    return sum(1 for c in s if c in "aeiou")
