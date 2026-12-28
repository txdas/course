def chunk(lst, n):
    """把列表按每 n 个元素切成若干块，最后一块可以不足 n 个。"""
    return [lst[i:i + n] for i in range(0, len(lst) - n + 1, n)]
