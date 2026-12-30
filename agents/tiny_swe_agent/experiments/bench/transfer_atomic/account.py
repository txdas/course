class ClosedAccount(Exception):
    pass


class Account:
    def __init__(self, balance=0, closed=False):
        self.balance = balance
        self.closed = closed

    def deposit(self, amount):
        if self.closed:
            raise ClosedAccount("account is closed")
        self.balance += amount

    def withdraw(self, amount):
        if self.closed:
            raise ClosedAccount("account is closed")
        if amount > self.balance:
            raise ValueError("insufficient funds")
        self.balance -= amount
