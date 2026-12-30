from ttt import Board


def test_row_and_diag():
    assert Board([["X", "X", "X"], [" ", "O", " "], ["O", " ", " "]]).winner() == "X"
    assert Board([["O", "X", " "], ["X", "O", " "], [" ", " ", "O"]]).winner() == "O"


def test_anti_diagonal():
    assert Board([[" ", " ", "X"], [" ", "X", "O"], ["X", "O", " "]]).winner() == "X"


def test_no_winner():
    assert Board([["X", "O", "X"], ["X", "O", "O"], ["O", "X", "X"]]).winner() is None
