from stack import Stack


def test_peek_keeps_item():
    s = Stack()
    s.push(1)
    s.push(2)
    assert s.peek() == 2
    assert s.size() == 2


def test_pop_then_peek():
    s = Stack()
    s.push(1)
    s.push(2)
    assert s.pop() == 2
    assert s.peek() == 1
