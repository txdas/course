def median(nums):
    """返回数列的中位数。"""
    s = sorted(nums)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return s[n // 2]   # BUG: 偶数个元素时应取中间两个数的平均
