from logparser import parse_line
from stats import count_level, error_rate


def render(lines):
    recs = [parse_line(l) for l in lines]
    return f"errors={count_level(recs, 'ERROR')} total={len(recs)} rate={error_rate(recs) * 100:.1f}%"
