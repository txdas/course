from ledger import balance


def summary(entries):
    return f"entries={len(entries)} balance={balance(entries)}"
