from report import render

LINES = [
    "2024-01-01 12:00:00 INFO started",
    "2024-01-01 12:00:01 ERROR disk full",
    "2024-01-01 12:00:02 WARN slow",
    "2024-01-01 12:00:03 ERROR timeout",
]


def test_render():
    assert render(LINES) == "errors=2 total=4 rate=50.0%"


def test_empty():
    assert render([]) == "errors=0 total=0 rate=0.0%"
