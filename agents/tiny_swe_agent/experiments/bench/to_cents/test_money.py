from money import sum_cents, to_cents


def test_to_cents():
    assert to_cents(19.99) == 1999
    assert to_cents(0.1 + 0.2) == 30


def test_sum():
    assert sum_cents([19.99, 5.01]) == 2500
