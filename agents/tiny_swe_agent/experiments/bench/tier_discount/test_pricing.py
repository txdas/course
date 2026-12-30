from pricing import tier_discount


def test_tiers():
    assert tier_discount(50) == 1.0
    assert tier_discount(100) == 0.9
    assert tier_discount(499) == 0.9
    assert tier_discount(500) == 0.8
    assert tier_discount(999) == 0.8
    assert tier_discount(1000) == 0.7
