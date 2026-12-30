class Stack:
    def __init__(self):
        self.items = []

    def push(self, x):
        self.items.append(x)

    def pop(self):
        if not self.items:
            raise IndexError("pop from empty stack")
        return self.items.pop()

    def peek(self):
        """查看栈顶元素但不弹出。"""
        if not self.items:
            raise IndexError("peek from empty stack")
        return self.items.pop()

    def size(self):
        return len(self.items)
