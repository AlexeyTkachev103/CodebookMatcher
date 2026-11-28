from pathlib import Path
from openpyxl import Workbook, load_workbook
from classificator_app.excel_io import read_classificator, read_examples, read_targets, write_code_description_predictions, write_predictions


def make_xlsx(path, headers, rows):
    wb = Workbook(); ws = wb.active; ws.append(headers)
    for row in rows: ws.append(row)
    wb.save(path)


def test_reads_flexible_classificator_columns(tmp_path):
    p = tmp_path / "class.xlsx"
    make_xlsx(p, ["category", "describing", "note"], [["A050", "broken lamp", "electrical"], ["B100", "water leak", "pipe"]])
    rows = read_classificator(p)
    assert rows[0].code == "A050"
    assert "broken" in rows[0].text
    assert rows[1].note == "pipe"


def test_reads_examples_and_targets(tmp_path):
    ex = tmp_path / "examples.xlsx"
    target = tmp_path / "targets.xlsx"
    make_xlsx(ex, ["code", "description"], [["A050", "broken lamp"]])
    make_xlsx(target, ["problem"], [["water leak"], [""]])
    assert read_examples(ex)[0].code == "A050"
    targets = read_targets(target)
    assert len(targets) == 1
    assert targets[0].description == "water leak"


def test_reads_classificator_rows_from_all_sheets(tmp_path):
    path = tmp_path / "multi_sheet_classificator.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "First"
    ws.append(["code", "description"])
    ws.append(["A050", "lamp issue"])
    ws2 = wb.create_sheet("Second")
    ws2.append(["code", "description"])
    ws2.append(["B100", "pipe leak"])
    ws2.append(["C200", "door issue"])
    wb.save(path)

    rows = read_classificator(path)

    assert [(row.code, row.text) for row in rows] == [
        ("A050", "lamp issue"),
        ("B100", "pipe leak"),
        ("C200", "door issue"),
    ]


def test_reads_classificator_code_only_rows(tmp_path):
    path = tmp_path / "code_only_classificator.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.append(["code", "description"])
    ws.append(["A050", None])
    ws.append(["B100", ""])
    ws.append(["C200", "door issue"])
    wb.save(path)

    rows = read_classificator(path)

    assert [(row.code, row.text) for row in rows] == [
        ("A050", "A050"),
        ("B100", "B100"),
        ("C200", "door issue"),
    ]


def test_writes_prediction_xlsx(tmp_path):
    out = tmp_path / "out.xlsx"
    write_predictions(out, [{"description":"broken lamp","suggested_code":"A050","confidence":"high","status":"auto","reason":"match","alternative_codes":"B100"}])
    ws = load_workbook(out).active
    assert [c.value for c in ws[1]][:4] == ["description", "suggested_code", "confidence", "status"]
    assert ws[2][1].value == "A050"


def test_writes_code_description_prediction_xlsx(tmp_path):
    out = tmp_path / "codes_only.xlsx"
    write_code_description_predictions(out, [{
        "description": "broken lamp",
        "suggested_code": "A050",
        "confidence": "high",
        "status": "auto",
        "reason": "match",
    }])

    ws = load_workbook(out).active
    rows = list(ws.iter_rows(values_only=True))
    assert rows == [("code", "description"), ("A050", "broken lamp")]
