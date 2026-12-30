def merge_intervals(intervals):
    """合并重叠或相接的区间。[[1,3],[3,5]] -> [[1,5]]；输入可能未排序，且不应被修改。"""
    out = []
    for start, end in intervals:
        if out and start < out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out
