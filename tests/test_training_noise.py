from classificator_app.excel_io import ClassificatorRow, ExampleRow
from classificator_app.training_noise import analyze_training_examples


def test_analyze_training_examples_flags_duplicates_short_text_unknown_and_conflicts():
    classificator = [ClassificatorRow('A050', 'lamp issue', '')]
    examples = [
        ExampleRow('A050', 'broken lamp'),
        ExampleRow('A050', 'broken lamp'),
        ExampleRow('A050', 'ok'),
        ExampleRow('B999', 'unknown code description'),
        ExampleRow('A050', 'same description'),
        ExampleRow('C777', 'same description'),
        ExampleRow('A050', 'defect'),
    ]

    report, cleaned = analyze_training_examples(examples, classificator)

    assert report['total_rows'] == 7
    assert report['problems'] == 6
    assert report['summary']['duplicates'] == 1
    assert report['summary']['very_short_text'] == 2
    assert report['summary']['unknown_code'] == 2
    assert report['summary']['same_description_different_codes'] == 2
    assert [row['row'] for row in report['focus_rows'][:4]] == [2, 3, 4, 5]
    assert [row.description for row in cleaned] == ['broken lamp', 'same description']
