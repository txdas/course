def parse_kv(line):
    """解析 'key = value' 形式的一行，返回 (key, value)，两端空白要去掉。"""
    key, value = line.split("=")
    return key.strip(), value.strip()
