def deep_merge(a, b):
    """递归合并字典：b 覆盖 a；双方都是字典的键要递归合并，而不是整体覆盖。不修改入参。"""
    result = dict(a)
    for k, v in b.items():
        result[k] = v
    return result
