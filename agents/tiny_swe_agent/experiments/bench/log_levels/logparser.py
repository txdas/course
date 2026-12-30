def parse_line(line):
    """'2024-01-01 12:00:00 ERROR something broke' -> {'ts', 'level', 'msg'}，level 保持原样（大写）。"""
    date, time, level, msg = line.split(" ", 3)
    return {"ts": f"{date} {time}", "level": level.lower(), "msg": msg}
