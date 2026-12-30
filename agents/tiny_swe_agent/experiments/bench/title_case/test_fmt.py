from fmt import title_case


def test_basic():
    assert title_case("hello world") == "Hello World"


def test_mixed():
    assert title_case("mIxEd cAsE") == "Mixed Case"


def test_one():
    assert title_case("one") == "One"
