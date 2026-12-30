from textutil import reverse_words


def test_basic():
    assert reverse_words("hello big world") == "world big hello"


def test_single():
    assert reverse_words("a") == "a"


def test_spaces():
    assert reverse_words("  x  y ") == "y x"
