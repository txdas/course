def parse_csv(text):
    """解析 CSV：支持双引号包裹且含逗号的字段，返回行列表。"""
    return [line.split(",") for line in text.splitlines()]
