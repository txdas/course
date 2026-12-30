import pytest

from graph import topo_sort


def test_diamond():
    g = {"app": ["lib", "util"], "lib": ["core"], "util": ["core"], "core": []}
    order = topo_sort(g)
    assert sorted(order) == sorted(g)
    assert order.index("core") < order.index("lib") < order.index("app")
    assert order.index("core") < order.index("util") < order.index("app")


def test_cycle():
    with pytest.raises(ValueError):
        topo_sort({"a": ["b"], "b": ["a"]})


def test_self_loop():
    with pytest.raises(ValueError):
        topo_sort({"a": ["a"]})
