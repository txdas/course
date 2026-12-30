from flat import flatten_dict


def test_two_levels():
    assert flatten_dict({"a": {"b": 1}}) == {"a.b": 1}


def test_three_levels():
    assert flatten_dict({"a": {"b": {"c": 1}}, "d": 2}) == {"a.b.c": 1, "d": 2}
