def tier_discount(amount):
    """返回价格系数，规则见 README.md。"""
    if amount >= 100:
        return 0.9
    elif amount >= 500:
        return 0.8
    elif amount >= 1000:
        return 0.7
    return 1.0
