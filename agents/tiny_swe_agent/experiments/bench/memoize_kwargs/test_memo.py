from memo import memoize


def test_kwargs_distinguish():
    calls = []

    @memoize
    def f(a, x=0):
        calls.append((a, x))
        return a + x

    assert f(1, x=2) == 3
    assert f(1, x=3) == 4


def test_cached():
    calls = []

    @memoize
    def f(a):
        calls.append(a)
        return a * 2

    f(2)
    f(2)
    assert calls == [2]
