from stats import average


def test_normal():
    assert average([1, 2, 3]) == 2


def test_empty():
    assert average([]) == 0.0
