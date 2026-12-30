from csvparse import parse_csv


def test_quoted():
    assert parse_csv('a,"b,c",d\n1,2,3') == [["a", "b,c", "d"], ["1", "2", "3"]]


def test_plain():
    assert parse_csv("x,y") == [["x", "y"]]
