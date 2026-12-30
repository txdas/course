from recipe import parse_quantity, scale


def test_forms():
    assert parse_quantity("2") == 2.0
    assert parse_quantity("1/4") == 0.25
    assert parse_quantity("1 1/2") == 1.5


def test_scale():
    assert scale(parse_quantity("1 1/2"), 2) == 3.0
