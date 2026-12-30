import pytest

from account import Account, ClosedAccount
from transfer import transfer


def test_ok():
    a, b = Account(100), Account(0)
    transfer(a, b, 30)
    assert (a.balance, b.balance) == (70, 30)


def test_dst_closed_rolls_back():
    a, b = Account(100), Account(0, closed=True)
    with pytest.raises(ClosedAccount):
        transfer(a, b, 30)
    assert (a.balance, b.balance) == (100, 0)


def test_insufficient():
    a, b = Account(10), Account(0)
    with pytest.raises(ValueError):
        transfer(a, b, 30)
    assert (a.balance, b.balance) == (10, 0)
