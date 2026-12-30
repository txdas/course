from events import Emitter


def test_off_only_removes_one():
    calls = []
    a = lambda x: calls.append(("a", x))
    b = lambda x: calls.append(("b", x))
    e = Emitter()
    e.on("go", a)
    e.on("go", b)
    e.off("go", a)
    e.emit("go", 1)
    assert calls == [("b", 1)]


def test_off_unknown_is_noop():
    e = Emitter()
    e.off("nothing", print)
