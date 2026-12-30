from ratio import percent


def test_quarter():
    assert percent(1, 4) == 25.0


def test_third():
    assert percent(1, 3) == 33.3


def test_zero():
    assert percent(0, 5) == 0.0
