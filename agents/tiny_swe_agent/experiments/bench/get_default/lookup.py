def get_or_default(d, key, default=None):
    """返回 d[key]；键不存在时返回 default（值为 0、空串等"假值"时也应原样返回）。"""
    return d.get(key) or default
