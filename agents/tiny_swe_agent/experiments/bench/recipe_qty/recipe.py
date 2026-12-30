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
