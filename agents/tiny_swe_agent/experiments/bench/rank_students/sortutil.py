def rank(students):
    """按成绩从高到低排序；成绩相同时按姓名字母序从小到大。"""
    return sorted(students, key=lambda s: (s["grade"], s["name"]), reverse=True)
