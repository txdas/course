from collections import Counter

from tokenizer import tokenize


def top(text, n):
    return Counter(tokenize(text)).most_common(n)
