def compress(s):
    """游程编码："aaabb" -> "a3b2"。"""
    if not s:
        return ""
    out, cur, n = [], s[0], 1
    for c in s[1:]:
        if c == cur:
            n += 1
        else:
            out.append(f"{cur}{n}")
            cur, n = c, 1
    return "".join(out)
