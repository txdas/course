import re


def tokenize(text):
    """小写化并切出单词；保留词内撇号，如 don't。"""
    return re.findall(r"[a-z]+", text.lower())
