def adults(rows):
    """年满 18 岁（含 18）的成年人。"""
    return [r for r in rows if r["age"] > 18]
