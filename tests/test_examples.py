from classificator_app.excel_io import ExampleRow
from classificator_app.examples import find_example_candidates


def test_exact_example_match_returns_high_score():
    examples = [ExampleRow("A050", "broken lamp in room"), ExampleRow("B100", "water leak")]
    c = find_example_candidates("broken lamp in room", examples)
    assert c[0].code == "A050"
    assert c[0].score >= 0.95


def test_unrelated_example_has_low_score():
    examples = [ExampleRow("A050", "broken lamp")]
    c = find_example_candidates("water leak from pipe", examples)
    assert not c or c[0].score < 0.5
