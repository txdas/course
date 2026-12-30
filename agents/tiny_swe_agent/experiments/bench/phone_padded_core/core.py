import re

from helpers import util_001


def normalize_phone(raw):
    """只保留数字；若是 13 位且以 86 开头则去掉国家码；结果必须恰好 11 位，否则返回 None。"""
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 13 and digits.startswith("86"):
        digits = digits[2:]
    return digits if len(digits) == 10 else None
