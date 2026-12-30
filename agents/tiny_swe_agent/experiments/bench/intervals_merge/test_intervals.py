from intervals import merge_intervals


def test_sorted_overlap():
    assert merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]


def test_unsorted():
    assert merge_intervals([[8, 10], [1, 3], [2, 6]]) == [[1, 6], [8, 10]]


def test_touching():
    assert merge_intervals([[1, 3], [3, 5]]) == [[1, 5]]


def test_input_not_mutated():
    data = [[5, 6], [1, 2]]
    merge_intervals(data)
    assert data == [[5, 6], [1, 2]]
