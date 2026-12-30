from rate import RateLimiter


def test_window_boundary():
    r = RateLimiter(2, 10)
    assert r.allow(0)
    assert r.allow(5)
    assert not r.allow(9)
    assert r.allow(10)
    assert not r.allow(14)
    assert r.allow(15)
