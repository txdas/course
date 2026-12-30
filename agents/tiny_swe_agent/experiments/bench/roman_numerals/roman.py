TABLE = [
    (1000, "M"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
    (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
]


def to_roman(n):
    out = []
    for value, sym in TABLE:
        while n >= value:
            out.append(sym)
            n -= value
    return "".join(out)
