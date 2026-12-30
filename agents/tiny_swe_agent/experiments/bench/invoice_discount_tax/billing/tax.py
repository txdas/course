TAX_RATE = 0.1
EXEMPT_BELOW = 100


def tax_for(amount):
    """应税金额不足 EXEMPT_BELOW 时免税，否则按 TAX_RATE 计税。"""
    if amount < EXEMPT_BELOW:
        return 0.0
    return round(amount * TAX_RATE, 2)
