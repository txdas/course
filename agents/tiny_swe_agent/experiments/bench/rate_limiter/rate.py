class RateLimiter:
    """滑动窗口限流：任意长度为 window 的时间窗口内最多允许 limit 次。"""

    def __init__(self, limit, window):
        self.limit = limit
        self.window = window
        self.calls = []

    def allow(self, now):
        self.calls = [t for t in self.calls if now - t <= self.window]
        if len(self.calls) >= self.limit:
            return False
        self.calls.append(now)
        return True
