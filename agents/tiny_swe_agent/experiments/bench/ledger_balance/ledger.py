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
