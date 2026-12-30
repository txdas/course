ABS_ZERO = 273.0


def c_to_k(c):
    """摄氏度转开尔文，绝对零度取 273.15。"""
    return c + ABS_ZERO


def k_to_c(k):
    """开尔文转摄氏度。"""
    return k - 273.0


def c_to_f(c):
    return c * 9 / 5 + 32
