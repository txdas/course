"""时间表达式规则解析：把 "yesterday"、"last Friday"、"two weeks ago" 等按会话日期换算。

小模型做日期算术很不可靠，所以让 LLM 只抄录原话里的时间短语，换算交给这里的确定性规则。
写法尽量贴近 LoCoMo 标准答案的习惯（如 "the Friday before 8 May 2023"）。
无法确定的表达返回 None，由调用方保留原话。
"""
from __future__ import annotations

import re
from datetime import date, timedelta

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SEASONS = ("spring", "summer", "fall", "autumn", "winter")

_MONTH_IDX = {m.lower(): i + 1 for i, m in enumerate(MONTHS)}
_MONTH_IDX.update({m[:3].lower(): i + 1 for i, m in enumerate(MONTHS)})
_MONTH_IDX["sept"] = 9
_WEEKDAY_RE = "|".join(w.lower() for w in WEEKDAYS)
_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10, "couple": 2, "few": 3, "several": 3}
_MONTH_NAMES_RE = "|".join(sorted(_MONTH_IDX, key=len, reverse=True))


def parse_session_date(text: str) -> date | None:
    """解析 '1:56 pm on 8 May, 2023' 这类会话时间戳。"""
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", text or "")
    if m and m.group(2).lower() in _MONTH_IDX:
        return date(int(m.group(3)), _MONTH_IDX[m.group(2).lower()], int(m.group(1)))
    m = re.search(r"([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})", text or "")
    if m and m.group(1).lower() in _MONTH_IDX:
        return date(int(m.group(3)), _MONTH_IDX[m.group(1).lower()], int(m.group(2)))
    return None


def fmt_date(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def _month_year(year: int, month: int, delta: int = 0) -> str:
    idx = year * 12 + (month - 1) + delta
    return f"{MONTHS[idx % 12]} {idx // 12}"


def _plural(n: int, unit: str) -> str:
    return f"{n} {unit}" + ("" if n == 1 else "s")


def _number(token: str) -> int | None:
    token = token.strip()
    token = {"a couple of": "couple", "a few": "few"}.get(token, token)
    if token.isdigit():
        return int(token)
    return _NUM.get(token)


def _explicit(e: str, base: date | None) -> str | None:
    """表达式里自带日期的情形。"""
    m = re.fullmatch(rf"(?:on |in )?(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({_MONTH_NAMES_RE}),? (\d{{4}})", e)
    if m:
        return f"{int(m.group(1))} {MONTHS[_MONTH_IDX[m.group(2)] - 1]} {m.group(3)}"
    m = re.fullmatch(rf"(?:on |in )?({_MONTH_NAMES_RE}) (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}})", e)
    if m:
        return f"{int(m.group(2))} {MONTHS[_MONTH_IDX[m.group(1)] - 1]} {m.group(3)}"
    m = re.fullmatch(rf"(?:in |during )?({_MONTH_NAMES_RE}),? (\d{{4}})", e)
    if m:
        return f"{MONTHS[_MONTH_IDX[m.group(1)] - 1]} {m.group(2)}"
    m = re.fullmatch(r"(?:in |during |since |back in )?(\d{4})", e)
    if m:
        return m.group(1)
    m = re.fullmatch(rf"(?:on )?(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({_MONTH_NAMES_RE})", e)
    if m:
        year = f" {base.year}" if base else ""
        return f"{int(m.group(1))} {MONTHS[_MONTH_IDX[m.group(2)] - 1]}{year}"
    m = re.fullmatch(rf"(?:on )?({_MONTH_NAMES_RE}) (\d{{1,2}})(?:st|nd|rd|th)?", e)
    if m:
        year = f" {base.year}" if base else ""
        return f"{int(m.group(2))} {MONTHS[_MONTH_IDX[m.group(1)] - 1]}{year}"
    return None


def resolve_time(expr: str, base: date | None) -> str | None:
    """把时间短语换算成文本；无法确定时返回 None。"""
    e = re.sub(r"\s+", " ", (expr or "").strip().lower()).strip(" .,!?")
    if not e or e in {"null", "none", "n/a", "unknown", "-"}:
        return None

    r = _explicit(e, base)
    if r:
        return r
    if base is None:
        return None

    # 月份名：in June / last June / next June
    m = re.fullmatch(rf"(?:(last|next|this|in) )?({_MONTH_NAMES_RE})", e)
    if m:
        month = _MONTH_IDX[m.group(2)]
        year = base.year
        if m.group(1) == "last":
            year = base.year if month < base.month else base.year - 1
        elif m.group(1) == "next":
            year = base.year if month > base.month else base.year + 1
        return f"{MONTHS[month - 1]} {year}"

    # in N units / N units from now
    m = re.fullmatch(r"(?:in (.+?)|(.+?) from now) (day|week|month|year)s?", e)
    if m:
        n = _number(m.group(1) or m.group(2))
        if n is not None:
            unit = m.group(3)
            if unit == "day":
                return fmt_date(base + timedelta(days=n))
            if unit == "week":
                return f"{_plural(n, 'week')} after {fmt_date(base)}"
            if unit == "month":
                return _month_year(base.year, base.month, n)
            return str(base.year + n)

    e = re.sub(r"^(on|at|around|about|since|during) ", "", e)

    if re.fullmatch(r"(today|tonight|this (morning|afternoon|evening)|earlier today|just now|right now|now)", e):
        return fmt_date(base)
    if re.fullmatch(r"(yesterday( (morning|afternoon|evening|night))?|last night)", e):
        return fmt_date(base - timedelta(days=1))
    if e == "the day before yesterday":
        return fmt_date(base - timedelta(days=2))
    if re.fullmatch(r"tomorrow( (morning|afternoon|evening|night))?", e):
        return fmt_date(base + timedelta(days=1))

    m = re.fullmatch(r"(.+?) (day|week|month|year)s? ago", e)
    if m:
        n = _number(m.group(1))
        if n is not None:
            unit = m.group(2)
            if unit == "day":
                return fmt_date(base - timedelta(days=n))
            if unit == "week":
                return f"{_plural(n, 'week')} before {fmt_date(base)}"
            if unit == "month":
                return _month_year(base.year, base.month, -n)
            return str(base.year - n)

    m = re.fullmatch(r"(last|this|next) (week|weekend|month|year)", e)
    if m:
        which, unit = m.groups()
        if unit in ("week", "weekend"):
            word = {"last": "before", "this": "of", "next": "after"}[which]
            return f"the {unit} {word} {fmt_date(base)}"
        delta = {"last": -1, "this": 0, "next": 1}[which]
        return _month_year(base.year, base.month, delta) if unit == "month" else str(base.year + delta)

    e2 = re.sub(r" (morning|afternoon|evening|night)$", "", e)
    m = re.fullmatch(rf"(last|next) ({_WEEKDAY_RE})", e2)
    if m:
        word = "before" if m.group(1) == "last" else "after"
        return f"the {m.group(2).capitalize()} {word} {fmt_date(base)}"

    m = re.fullmatch(rf"this ({'|'.join(SEASONS)})", e)
    if m:
        return f"{m.group(1)} {base.year}"
    return None
