from bag import Bag


def test_instances_independent():
    a = Bag()
    a.add(1)
    b = Bag()
    assert b.count() == 0


def test_initial_items_not_mutated():
    data = [1]
    Bag(data).add(2)
    assert data == [1]
