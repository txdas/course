from queue2 import Queue


def test_fifo():
    q = Queue()
    for i in (1, 2, 3):
        q.enqueue(i)
    assert [q.dequeue() for _ in range(3)] == [1, 2, 3]


def test_interleaved():
    q = Queue()
    q.enqueue(1)
    q.enqueue(2)
    assert q.dequeue() == 1
    q.enqueue(3)
    assert q.dequeue() == 2
    assert q.dequeue() == 3
    assert len(q) == 0
