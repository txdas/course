from collections import Counter

from .tokenize import words


def top_words(text, n):
    """返回出现次数最多的 n 个单词及其次数：[(word, count), ...]。"""
    return Counter(words(text)).most_common(n)
