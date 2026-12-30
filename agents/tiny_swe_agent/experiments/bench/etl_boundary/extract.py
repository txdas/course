def extract(text):
    """每行 'name,age' -> {'name': str, 'age': int}，忽略空行。"""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        name, age = line.split(",")
        rows.append({"name": name.strip(), "age": int(age)})
    return rows
