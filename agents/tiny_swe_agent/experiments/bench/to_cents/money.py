def to_cents(price):
    """把以元为单位的浮点价格转成整数分。"""
    return int(price * 100)


def sum_cents(prices):
    return sum(to_cents(p) for p in prices)
