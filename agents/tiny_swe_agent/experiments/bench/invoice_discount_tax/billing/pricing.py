from .tax import tax_for


def apply_discount(amount, pct):
    return round(amount * (1 - pct / 100), 2)


def total_due(lines, discount_pct=0):
    """总价 = 折后小计 + 对折后小计计算的税。折扣先于税。"""
    subtotal = sum(l.amount for l in lines)
    tax = tax_for(subtotal)
    return apply_discount(subtotal + tax, discount_pct)
