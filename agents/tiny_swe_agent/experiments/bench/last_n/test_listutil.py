from listutil import last_n


def test_normal():
    assert last_n([1, 2, 3, 4], 2) == [3, 4]


def test_zero():
    assert last_n([1, 2, 3], 0) == []


def test_too_many():
    assert last_n([1, 2], 5) == [1, 2]
