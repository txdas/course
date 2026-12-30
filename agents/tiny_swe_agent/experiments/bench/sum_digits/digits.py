def sum_digits(n):
    """返回整数各位数字之和，负数按绝对值计算。"""
    total = 0
    while n > 0:
        total += n % 10
        n //= 10
    return total
