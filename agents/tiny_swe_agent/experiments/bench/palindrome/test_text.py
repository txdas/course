from text import is_palindrome


def test_simple():
    assert is_palindrome("level")


def test_sentence():
    assert is_palindrome("A man, a plan, a canal: Panama")


def test_negative():
    assert not is_palindrome("hello")
