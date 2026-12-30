from helpers import wrap_text


def test_wrap():
    assert wrap_text("the quick brown fox", 9) == ["the quick", "brown fox"]


def test_one_per_line():
    assert wrap_text("a b c", 1) == ["a", "b", "c"]


def test_empty():
    assert wrap_text("", 5) == []
