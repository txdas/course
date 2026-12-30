class Cart:
    def __init__(self):
        self.items = []

    def add(self, item):
        self.items.append(item)

    def subtotal(self):
        return sum(i.price * i.qty for i in self.items)

    def total(self, discount=0.0):
        """discount 为折扣比例，如 0.1 表示打九折。"""
        return self.subtotal() * discount
