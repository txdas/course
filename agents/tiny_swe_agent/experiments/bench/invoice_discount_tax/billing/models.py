class Line:
    def __init__(self, sku, unit_price, qty):
        self.sku, self.unit_price, self.qty = sku, unit_price, qty

    @property
    def amount(self):
        return self.unit_price * self.qty
