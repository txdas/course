from dates import days_in_month


def test_leap_400():
    assert days_in_month(2000, 2) == 29


def test_century_not_leap():
    assert days_in_month(1900, 2) == 28


def test_normal():
    assert days_in_month(2024, 2) == 29
    assert days_in_month(2023, 4) == 30
