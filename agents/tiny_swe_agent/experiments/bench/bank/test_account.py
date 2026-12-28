import pytest

from account import Account, InsufficientFunds


def test_transfer():
    a, b = Account(100), Account(0)
    a.transfer(b, 30)
    assert (a.balance, b.balance) == (70, 30)


def test_transfer_insufficient():
    a, b = Account(10), Account(0)
    with pytest.raises(InsufficientFunds):
        a.transfer(b, 30)
    assert (a.balance, b.balance) == (10, 0)
