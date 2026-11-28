from openpyxl import load_workbook

from classificator_app.service_data import (
    apply_service_data,
    clean_service_text,
    extract_service_data,
    read_service_data,
    write_service_data,
)
from classificator_app.excel_io import ExampleRow

# Invented locations and a tabletop model, not field reports.
ISSUE = 'У макета погнута синяя стрелка.'
PREFIX = 'Зд.ДЕМО. ЩУ-ДЕМО'
REPORT = f'{PREFIX}. {ISSUE}'
COORDS = '77DEMO - 4,2м ряд Д/8 ось 8-9'


def test_extract_service_data_finds_industrial_location_fragments():
    rows = [ExampleRow('T01', f'{COORDS}\n{ISSUE}'), ExampleRow('T02', REPORT)]
    values = {f.value for f in extract_service_data(rows)}
    assert {'77DEMO', '4,2м', 'ряд Д/8', 'ось 8-9', 'Зд.ДЕМО', 'ЩУ-ДЕМО'} <= values


def test_clean_service_text_removes_service_noise_but_keeps_problem():
    fragments = extract_service_data([ExampleRow('T01', f'{COORDS}\n{ISSUE}')])
    assert clean_service_text(f'{COORDS}. {ISSUE}', fragments) == ISSUE


def test_service_data_round_trips_as_reusable_xlsx(tmp_path):
    path = tmp_path / 'service.xlsx'
    fragments = extract_service_data([
        ExampleRow('T02', REPORT), ExampleRow('T02', 'Зд.ДЕМО. У макета смят флажок.'),
    ])
    write_service_data(path, fragments)
    loaded = read_service_data(path)
    assert any(f.value == 'Зд.ДЕМО' and f.examples_count == 2 for f in loaded)
    wb = load_workbook(path)
    assert [c.value for c in wb.active[1]] == [
        'type', 'value', 'examples_count', 'sample_description',
    ]
    wb.close()


def test_apply_service_data_adds_reusable_context_to_generated_rows():
    fragments = extract_service_data([ExampleRow('T02', REPORT)])
    rows = apply_service_data([{'code': 'T02', 'description': ISSUE}], fragments)
    assert rows[0]['description'] == REPORT
