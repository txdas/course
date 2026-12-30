def paginate(items, page, size):
    """第 page 页（从 1 开始）的元素。"""
    start = page * size
    return items[start:start + size]


def total_pages(n_items, size):
    """总页数（向上取整）。"""
    return n_items // size
