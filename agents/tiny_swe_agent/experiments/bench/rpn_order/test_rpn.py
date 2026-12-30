from rpn import eval_rpn


def test_sub():
    assert eval_rpn(["3", "4", "-"]) == -1


def test_div():
    assert eval_rpn(["8", "2", "/"]) == 4


def test_mixed():
    assert eval_rpn(["2", "3", "+", "4", "*"]) == 20
