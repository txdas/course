from lru import LRU


def test_get_refreshes():
    c = LRU(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1
    c.put("c", 3)
    assert c.get("b") is None
    assert c.get("a") == 1
    assert c.get("c") == 3


def test_evict_oldest():
    c = LRU(1)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") is None
