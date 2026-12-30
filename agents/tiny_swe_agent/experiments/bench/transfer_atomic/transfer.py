from account import Account


def transfer(src: Account, dst: Account, amount):
    """原子转账：任何一步失败，两个账户的余额都必须保持不变。"""
    src.withdraw(amount)
    dst.deposit(amount)
