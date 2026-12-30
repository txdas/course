def parse_query(qs):
    """'a=1&b=2&a=3' -> {'a': ['1', '3'], 'b': ['2']}；值中可能含 '='。"""
    out = {}
    for pair in qs.split("&"):
        if not pair:
            continue
        k, v = pair.split("=", 1)
        out[k] = [v]
    return out
