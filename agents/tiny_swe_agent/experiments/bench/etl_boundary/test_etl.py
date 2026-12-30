from load import run


def test_boundary():
    assert run("ann,18\nbob,17\ncid,30\n\n") == ["ann", "cid"]


def test_none():
    assert run("x,3\ny,5") == []
