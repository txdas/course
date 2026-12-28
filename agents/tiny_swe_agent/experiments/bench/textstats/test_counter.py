from textstats.counter import top_words


def test_case_and_punct():
    text = "The cat sat. The cat ran! The dog"
    assert top_words(text, 2) == [("the", 3), ("cat", 2)]
