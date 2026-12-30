from digits import sum_digits


def test_positive():
    assert sum_digits(123) == 6


def test_negative():
    assert sum_digits(-45) == 9


def test_zero():
    assert sum_digits(0) == 0
