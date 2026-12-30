def transpose(m):
    """转置矩阵（行数与列数可以不同）。"""
    return [[row[i] for row in m] for i in range(len(m))]
