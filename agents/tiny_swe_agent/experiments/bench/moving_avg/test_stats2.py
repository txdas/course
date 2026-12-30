from stats2 import moving_average


def test_w2():
    assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]


def test_full_window():
    assert moving_average([1, 2, 3, 4], 4) == [2.5]
