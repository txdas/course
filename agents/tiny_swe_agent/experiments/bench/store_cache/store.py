class Store:
    def __init__(self):
        self._data = {}
        self._keys_cache = None

    def set(self, key, value):
        self._data[key] = value

    def delete(self, key):
        self._data.pop(key, None)
        self._keys_cache = None

    def keys(self):
        """返回按字母序排序的键列表（结果会被缓存）。"""
        if self._keys_cache is None:
            self._keys_cache = sorted(self._data)
        return list(self._keys_cache)

    def get(self, key, default=None):
        return self._data.get(key, default)
