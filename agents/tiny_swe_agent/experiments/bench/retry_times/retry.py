def retry(times):
    """失败时最多尝试 times 次；全部失败则抛出最后一次的异常。"""
    def deco(fn):
        def wrapper(*args, **kwargs):
            last = None
            for _ in range(times - 1):
                try:
                    return fn(*args, **kwargs)
                except Exception as e:
                    last = e
            raise last
        return wrapper
    return deco
