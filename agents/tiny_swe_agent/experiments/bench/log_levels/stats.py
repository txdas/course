def count_level(records, level):
    return sum(1 for r in records if r["level"] == level)


def error_rate(records):
    return count_level(records, "ERROR") / len(records) if records else 0.0
