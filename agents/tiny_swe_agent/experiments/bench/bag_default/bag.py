class Bag:
    def __init__(self, items=[]):
        self.items = items

    def add(self, x):
        self.items.append(x)

    def count(self):
        return len(self.items)
