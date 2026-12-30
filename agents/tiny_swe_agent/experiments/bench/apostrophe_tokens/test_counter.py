from counter import top


def test_apostrophe():
    assert top("Don't stop. Don't!", 2) == [("don't", 2), ("stop", 1)]


def test_plain():
    assert top("a b a", 1) == [("a", 2)]
