def is_palindrome(s):
    """忽略大小写、空格和标点，判断是否回文。"""
    cleaned = [c for c in s if c.isalnum()]
    return cleaned == cleaned[::-1]
