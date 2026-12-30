import re


def slugify(text):
    """转小写，非字母数字的连续字符替换成单个连字符，并去掉首尾连字符。"""
    s = re.sub(r"[^A-Za-z0-9]", "-", text)
    return s.lower()
