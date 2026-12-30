from rle import compress


def test_basic():
    assert compress("aaabb") == "a3b2"


def test_singles():
    assert compress("abc") == "a1b1c1"


def test_empty():
    assert compress("") == ""


def test_one_group():
    assert compress("zzzz") == "z4"
