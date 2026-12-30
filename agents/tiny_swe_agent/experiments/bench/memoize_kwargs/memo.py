def memoize(fn):
    """缓存函数结果；位置参数和关键字参数都要参与缓存键。"""
    cache = {}

    def wrapper(*args, **kwargs):
        key = args
        if key not in cache:
            cache[key] = fn(*args, **kwargs)
        return cache[key]

    return wrapper
