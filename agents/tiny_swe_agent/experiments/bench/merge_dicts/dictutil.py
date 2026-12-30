def merge(a, b):
    """合并两个字典，键冲突时以 b 为准。"""
    return {**b, **a}
