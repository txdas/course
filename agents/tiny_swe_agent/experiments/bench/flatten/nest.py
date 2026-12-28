def flatten(lst):
    """把任意深度嵌套的列表展平成一维列表。"""
    out = []
    for x in lst:
        if isinstance(x, list):
            out.extend(x)
        else:
            out.append(x)
    return out
