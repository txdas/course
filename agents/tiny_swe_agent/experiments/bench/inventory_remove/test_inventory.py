import pytest

from inventory import Inventory


def test_remove():
    inv = Inventory()
    inv.add("x", 5)
    assert inv.remove("x", 3) == 2


def test_insufficient():
    inv = Inventory()
    inv.add("x", 2)
    with pytest.raises(ValueError):
        inv.remove("x", 10)
    assert inv.stock["x"] == 2
