from lookup import get_or_default


def test_zero():
    assert get_or_default({"a": 0}, "a", 5) == 0


def test_missing():
    assert get_or_default({}, "a", 5) == 5


def test_empty_string():
    assert get_or_default({"a": ""}, "a", "x") == ""
