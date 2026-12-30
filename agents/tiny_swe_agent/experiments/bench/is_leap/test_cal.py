from cal import is_leap


def test_common():
    assert is_leap(2024) and not is_leap(2023)


def test_century():
    assert not is_leap(1900)


def test_400():
    assert is_leap(2000)
