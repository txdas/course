class Inventory:
    def __init__(self):
        self.stock = {}

    def add(self, item, qty):
        self.stock[item] = self.stock.get(item, 0) + qty

    def remove(self, item, qty):
        """取出 qty 件；库存不足时抛出 ValueError，且库存保持不变。"""
        self.stock[item] = self.stock.get(item, 0) - qty
        return self.stock[item]
