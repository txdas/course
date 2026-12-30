from dictutil import merge


def test_conflict():
    assert merge({"x": 1, "y": 2}, {"y": 3}) == {"x": 1, "y": 3}


def test_disjoint():
    assert merge({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}
