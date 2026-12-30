from ranking import second_largest


def test_simple():
    assert second_largest([1, 2, 3]) == 2


def test_duplicates():
    assert second_largest([5, 5, 3]) == 3


def test_mixed():
    assert second_largest([10, 9, 9, 8]) == 9
