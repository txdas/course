from extract import extract
from transform import adults


def run(text):
    return sorted(r["name"] for r in adults(extract(text)))
