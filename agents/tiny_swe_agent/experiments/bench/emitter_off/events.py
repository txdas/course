class Emitter:
    def __init__(self):
        self.handlers = {}

    def on(self, event, fn):
        self.handlers.setdefault(event, []).append(fn)

    def off(self, event, fn):
        """取消注册某个处理函数，其他处理函数保留。"""
        self.handlers[event] = []

    def emit(self, event, *args):
        for fn in list(self.handlers.get(event, [])):
            fn(*args)
