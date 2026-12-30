from query import parse_query


def test_repeated():
    assert parse_query("a=1&b=2&a=3") == {"a": ["1", "3"], "b": ["2"]}


def test_equal_in_value():
    assert parse_query("x=a=b") == {"x": ["a=b"]}


def test_empty():
    assert parse_query("") == {}
