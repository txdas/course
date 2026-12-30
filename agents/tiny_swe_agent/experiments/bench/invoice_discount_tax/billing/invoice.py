from .pricing import total_due


def render(lines, discount_pct=0):
    return f"TOTAL {total_due(lines, discount_pct):.2f}"
