import pytest

from cart import Cart
from models import Item


def make():
    c = Cart()
    c.add(Item("a", 10, 2))
    c.add(Item("b", 5))
    return c


def test_no_discount():
    assert make().total() == 25


def test_discount():
    assert make().total(0.2) == pytest.approx(20.0)
