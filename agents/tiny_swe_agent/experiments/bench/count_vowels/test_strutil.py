from strutil import count_vowels


def test_lower():
    assert count_vowels("hello") == 2


def test_upper():
    assert count_vowels("AEIOU") == 5


def test_empty():
    assert count_vowels("") == 0
