from helpers import parse_bool


def test_truthy():
    assert parse_bool("true") and parse_bool("1") and parse_bool("yes") and parse_bool("on")


def test_case_and_space():
    assert parse_bool("TRUE") and parse_bool(" Yes ") and parse_bool("On\n")


def test_falsy():
    assert not parse_bool("no") and not parse_bool("") and not parse_bool("0")
