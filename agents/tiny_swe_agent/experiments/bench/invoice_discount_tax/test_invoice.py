from billing.invoice import render
from billing.models import Line


def test_no_discount_taxed():
    assert render([Line("a", 100, 2), Line("b", 50, 1)]) == "TOTAL 275.00"


def test_small_order_exempt():
    assert render([Line("a", 30, 1)]) == "TOTAL 30.00"


def test_discount_drops_below_exempt_line():
    assert render([Line("a", 40, 3)], 20) == "TOTAL 96.00"


def test_discount_at_threshold_is_taxed():
    assert render([Line("a", 200, 1)], 50) == "TOTAL 110.00"
