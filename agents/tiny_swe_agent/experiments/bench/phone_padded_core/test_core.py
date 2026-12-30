from core import normalize_phone


def test_plain():
    assert normalize_phone("138-0013-8000") == "13800138000"


def test_country_code():
    assert normalize_phone("+86 138 0013 8000") == "13800138000"


def test_invalid():
    assert normalize_phone("12345") is None
    assert normalize_phone("138001380001") is None
