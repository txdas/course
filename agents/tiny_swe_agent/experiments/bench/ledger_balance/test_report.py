from ledger import Entry
from report import summary


def test_summary():
    entries = [Entry("deposit", 100), Entry("withdraw", 30)]
    assert summary(entries) == "entries=2 balance=70"


def test_only_withdraw():
    assert summary([Entry("withdraw", 5)]) == "entries=1 balance=-5"
