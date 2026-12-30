def flatten_dict(d, prefix=""):
    """{"a": {"b": 1}} -> {"a.b": 1}。"""
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten_dict(v, k))
        else:
            out[key] = v
    return out
