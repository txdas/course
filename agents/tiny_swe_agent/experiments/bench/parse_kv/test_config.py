from config import parse_kv


def test_basic():
    assert parse_kv("name = tom") == ("name", "tom")


def test_value_contains_equal():
    assert parse_kv("url = http://x.com/?a=1&b=2") == ("url", "http://x.com/?a=1&b=2")
