import pytest

from retry import retry


def test_succeeds_after_failures():
    calls = {"n": 0}

    @retry(3)
    def f():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("x")
        return "ok"

    assert f() == "ok"


def test_always_fails_exact_attempts():
    calls = {"n": 0}

    @retry(3)
    def f():
        calls["n"] += 1
        raise ValueError("boom")

    with pytest.raises(ValueError):
        f()
    assert calls["n"] == 3


def test_once():
    @retry(1)
    def f():
        return 7

    assert f() == 7
