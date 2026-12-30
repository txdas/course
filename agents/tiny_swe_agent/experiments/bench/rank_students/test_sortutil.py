from sortutil import rank


def test_tie_break():
    students = [{"name": "b", "grade": 90}, {"name": "a", "grade": 90}, {"name": "c", "grade": 95}]
    assert [s["name"] for s in rank(students)] == ["c", "a", "b"]
