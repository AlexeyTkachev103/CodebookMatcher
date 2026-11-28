from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from openpyxl import Workbook, load_workbook
from openpyxl.cell import Cell

@dataclass
class ClassificatorRow:
    code: str
    text: str
    note: str = ""

@dataclass
class ExampleRow:
    code: str
    description: str

@dataclass
class TargetRow:
    description: str

CODE_HINTS=("code","код","category","classifier","катег")
DESC_HINTS=("description","describing","опис","problem","issue","text","remark","признак")
NOTE_HINTS=("note","наимен","group","section","categoryname")

def _clean(v: Any) -> str:
    return "" if v is None else str(v).strip()

def _headers(ws):
    for row in ws.iter_rows(values_only=True):
        vals=[_clean(v) for v in row]
        if any(vals): return vals
    return []

def _rows_after_header(ws):
    seen=False
    for row in ws.iter_rows(values_only=True):
        vals=[_clean(v) for v in row]
        if not seen:
            if any(vals): seen=True
            continue
        if any(vals): yield vals

def _find_col(headers, hints, default=None):
    lows=[h.lower() for h in headers]
    for hint in hints:
        for i,h in enumerate(lows):
            if hint in h: return i
    return default

def _cell(row, idx):
    return row[idx] if idx is not None and idx < len(row) else ""

def read_classificator(path: str|Path, *, official_only=False) -> list[ClassificatorRow]:
    wb=load_workbook(path, read_only=True, data_only=True)
    out=[]
    for ws in wb.worksheets:
        headers=_headers(ws)
        if not headers:
            continue
        code_i=_find_col(headers, CODE_HINTS, 0)
        desc_i=_find_col(headers, DESC_HINTS, 1 if len(headers)>1 else 0)
        note_i=_find_col(headers, NOTE_HINTS, 2 if len(headers)>2 else None)
        if official_only and (desc_i == code_i or (desc_i == note_i and _find_col(headers, DESC_HINTS) is None)):
            continue  # A fallback to the code or note is not an official description.
        for row in _rows_after_header(ws):
            code=_cell(row, code_i); text=_cell(row, desc_i); note=_cell(row, note_i)
            if code and (text or not official_only):
                out.append(ClassificatorRow(code, text or note or code, note))
    wb.close()
    return out

def read_examples(path: str|Path) -> list[ExampleRow]:
    wb=load_workbook(path, read_only=True, data_only=True); ws=wb.active
    headers=_headers(ws); code_i=_find_col(headers, CODE_HINTS, 0); desc_i=_find_col(headers, DESC_HINTS, 1 if len(headers)>1 else 0)
    out=[]
    for row in _rows_after_header(ws):
        code=_cell(row, code_i); desc=_cell(row, desc_i)
        if code and desc: out.append(ExampleRow(code, desc))
    return out


def read_coded_rows(path: str|Path) -> list[ExampleRow]:
    """Read rows only when the sheet has an explicit code/suggested_code column."""
    wb=load_workbook(path, read_only=True, data_only=True); ws=wb.active
    headers=_headers(ws)
    code_i=_find_col(headers, CODE_HINTS, None)
    desc_i=_find_col(headers, DESC_HINTS, 1 if len(headers)>1 else 0)
    if code_i is None:
        return []
    out=[]
    for row in _rows_after_header(ws):
        code=_cell(row, code_i); desc=_cell(row, desc_i)
        if code and desc: out.append(ExampleRow(code, desc))
    return out


def read_prediction_rows(path):
    """None for an uncoded input sheet; a blank prediction is still an evaluated row."""
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = wb.active
        headers = _headers(sheet)
        code_i = _find_col(headers, CODE_HINTS)
        if code_i is None:
            return None
        desc_i = _find_col(headers, DESC_HINTS, 1)
        rows = [{'description': _cell(row, desc_i), 'suggested_code': _cell(row, code_i)}
                for row in _rows_after_header(sheet) if _cell(row, desc_i)]
        if 'candidate_evidence' in wb.sheetnames:
            for row in rows:
                row['candidate_codes'] = set()
            for result_row, code, *_ in wb['candidate_evidence'].iter_rows(min_row=2, values_only=True):
                if isinstance(result_row, int) and 2 <= result_row <= len(rows) + 1 and code is not None:
                    rows[result_row - 2]['candidate_codes'].add(_clean(code))
        elif 'all_candidates' in wb.sheetnames:
            codes = frozenset(_clean(code) for (code,) in wb['all_candidates'].iter_rows(
                min_row=2, max_col=1, values_only=True) if code is not None)
            for row in rows:
                row['candidate_codes'] = codes
        return rows
    finally:
        wb.close()


def read_targets(path: str|Path) -> list[TargetRow]:
    wb=load_workbook(path, read_only=True, data_only=True); ws=wb.active
    headers=_headers(ws); desc_i=_find_col(headers, DESC_HINTS, 0)
    out=[]
    for row in _rows_after_header(ws):
        desc=_cell(row, desc_i)
        if desc: out.append(TargetRow(desc))
    return out

def _append_result(ws, values):
    # Reports, model reasons, and evidence are literal text, never Excel formulas.
    cells = []
    for value in values:
        if isinstance(value, str):
            cell = Cell(ws, value=value)
            cell.data_type = 's'
            cells.append(cell)
        else:
            cells.append(value)
    ws.append(cells)


def write_predictions(path: str|Path, predictions: list[dict[str, Any]], *, all_candidates=None) -> Path:
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    wb=Workbook(); ws=wb.active; ws.title='result'
    headers=["description","suggested_code","confidence","status","reason","alternative_codes"]
    ws.append(headers)
    if all_candidates is not None:
        catalog = wb.create_sheet('all_candidates')
        catalog.append(['code', 'description', 'note'])
        for card in all_candidates:
            for definition in card['definitions']:
                _append_result(catalog, [card['code'], definition['text'], definition['note']])
    evidence = None
    for result_row, p in enumerate(predictions, start=2):
        _append_result(ws, [p.get(h,"") for h in headers])
        if 'candidate_evidence' in p:
            if evidence is None:
                evidence = wb.create_sheet('candidate_evidence')
                evidence.append(['result_row', 'code', 'official_description', 'sources', 'expert_example'])
            for card in p['candidate_evidence']:
                text = '\n'.join(' — '.join(filter(None, (d['text'], d['note']))) for d in card['definitions'])
                _append_result(evidence, [result_row, card['code'], text, ', '.join(card['sources']), card.get('expert_example', '')])
    wb.save(path); return path


def write_code_description_predictions(path: str|Path, predictions: list[dict[str, Any]]) -> Path:
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    wb=Workbook(); ws=wb.active; ws.title='codes'
    headers=["code","description"]
    ws.append(headers)
    for p in predictions:
        _append_result(ws, [p.get("suggested_code", ""), p.get("description", "")])
    wb.save(path); return path


def write_examples(path: str|Path, examples: list[ExampleRow]) -> Path:
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    wb=Workbook(); ws=wb.active; ws.title='examples'
    ws.append(["code", "description"])
    for row in examples:
        ws.append([row.code, row.description])
    wb.save(path); return path


def write_bad_rows_report(path: str|Path, focus_rows: list[dict[str, Any]]) -> Path:
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    wb=Workbook(); ws=wb.active; ws.title='bad_rows'
    ws.append(["row", "code", "description", "issues"])
    for row in focus_rows:
        ws.append([row.get("row", ""), row.get("code", ""), row.get("description", ""), row.get("issues", "")])
    wb.save(path); return path
