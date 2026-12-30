from config import deep_merge


def test_nested():
    a = {"db": {"host": "x", "port": 1}, "debug": False}
    b = {"db": {"port": 2}}
    assert deep_merge(a, b) == {"db": {"host": "x", "port": 2}, "debug": False}
    assert a["db"]["port"] == 1


def test_override_scalar():
    assert deep_merge({"a": 1}, {"a": 2}) == {"a": 2}
