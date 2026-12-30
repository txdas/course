from store import Store


def test_set_invalidates_cache():
    s = Store()
    s.set("b", 1)
    assert s.keys() == ["b"]
    s.set("a", 2)
    assert s.keys() == ["a", "b"]


def test_delete():
    s = Store()
    s.set("a", 1)
    s.keys()
    s.delete("a")
    assert s.keys() == []
