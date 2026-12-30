from page import paginate, total_pages


def test_first_page():
    assert paginate(list(range(10)), 1, 4) == [0, 1, 2, 3]


def test_last_page():
    assert paginate(list(range(10)), 3, 4) == [8, 9]


def test_total_pages():
    assert total_pages(10, 4) == 3
    assert total_pages(8, 4) == 2
