from slug import slugify


def test_punct():
    assert slugify("Hello,  World!") == "hello-world"


def test_numbers():
    assert slugify("  Python 3.12 ") == "python-3-12"


def test_dashes():
    assert slugify("a--b") == "a-b"
