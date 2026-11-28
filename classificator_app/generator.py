from __future__ import annotations
import re
from pathlib import Path
from .excel_io import ClassificatorRow, ExampleRow
from openpyxl import Workbook

NATURAL_OPENINGS = [
    "Выявлено",
    "Зафиксировано",
    "Обнаружено",
    "Отмечено",
    "Установлено",
    "Наблюдается",
]

SERVICE_SENTENCE_RE = re.compile(
    r"(?:^|\s+)(?:Примечание|По стилю примера|Стиль примера|Вариант|Variant|Generation note|Service note)\s*[:：].*?(?=$|[.!?]\s+)",
    re.I | re.S,
)
CATEGORY_PREFIX_RE = re.compile(
    r"^\s*(?:Обнаружена проблема|Зафиксировано отклонение|При осмотре выявлено несоответствие|В ходе проверки отмечена проблема|На рабочем месте обнаружено отклонение|По результатам обхода выявлена проблема|Выявлено|Зафиксировано|Обнаружено|Отмечено|Установлено|Наблюдается)\s+(?:по\s+)?(?:категории|коду)\s+[A-ZА-Я0-9._-]+\s*[:—-]\s*",
    re.I,
)
CATEGORY_INLINE_RE = re.compile(r"\b(?:по\s+)?(?:категории|коду)\s+[A-ZА-Я0-9._-]+\s*[:—-]?\s*", re.I)


def _sentence_case(text: str) -> str:
    text = (text or '').strip()
    if not text:
        return ''
    return text[0].upper() + text[1:]


def _ensure_period(text: str) -> str:
    text = text.strip(" \t\n\r.;,:")
    if not text:
        return ''
    return text if text[-1] in '.!?' else text + '.'


def _shorten_words(text: str, max_words: int = 16) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return ' '.join(words[:max_words]).rstrip(' ,;:-')


def clean_generated_description(description: str, code: str = '', category_text: str = '', note: str = '', style_hint: str = '') -> str:
    text = str(description or '').strip()
    text = CATEGORY_PREFIX_RE.sub('', text)
    text = CATEGORY_INLINE_RE.sub('', text)
    if code:
        text = re.sub(rf"\b{re.escape(code)}\b\s*[:—-]?\s*", '', text)
    text = SERVICE_SENTENCE_RE.sub('', text)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.split(r"[;\n]", text, maxsplit=1)[0]
    text = re.split(r"\.\s+", text, maxsplit=1)[0]
    for value in (note, style_hint):
        value = str(value or '').strip()
        if value:
            text = text.replace(value, '')
    text = re.sub(r"\s+", " ", text).strip(" —-:;,.\t\n\r")
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    if not text and category_text:
        text = str(category_text).strip()
    text = _shorten_words(text, 16)
    text = text[:180].rstrip(" ,;:-")
    return _ensure_period(_sentence_case(text))


def clean_generated_rows(classificator: list[ClassificatorRow], examples: list[ExampleRow], rows: list[dict]):
    by_code = {c.code: c for c in classificator}
    style_hint = examples[0].description if examples else ''
    cleaned=[]
    for row in rows or []:
        code = str(row.get('code','')).strip()
        if code not in by_code:
            continue
        c = by_code[code]
        description = clean_generated_description(row.get('description',''), code=code, category_text=c.text, note=c.note, style_hint=style_hint)
        if description:
            cleaned.append({'code': code, 'description': description})
    return cleaned


def generate_examples(
    classificator: list[ClassificatorRow],
    examples: list[ExampleRow],
    duplicates_per_code: int = 1,
    llm=None,
    service_data=None,
):
    duplicates_per_code = max(1, int(duplicates_per_code or 1))
    if llm and hasattr(llm, 'generate_examples'):
        try:
            rows = llm.generate_examples(classificator, examples, duplicates_per_code)
            rows = _complete_rows(classificator, examples, duplicates_per_code, rows or [])
            if rows:
                return _with_service_data(rows, service_data)
        except Exception:
            pass
    rows = generate_template_examples(classificator, examples, duplicates_per_code)
    return _with_service_data(rows, service_data)


def generate_template_examples(
    classificator: list[ClassificatorRow],
    examples: list[ExampleRow],
    duplicates_per_code: int = 1,
):
    duplicates_per_code = max(1, int(duplicates_per_code or 1))
    rows=[]
    style_hint = examples[0].description if examples else ''
    for c in classificator:
        for duplicate_index in range(1, duplicates_per_code + 1):
            rows.append(_template_row(c, duplicate_index, style_hint))
    return rows


def complete_generated_rows(
    classificator: list[ClassificatorRow],
    examples: list[ExampleRow],
    duplicates_per_code: int,
    llm_rows: list[dict],
):
    return _complete_rows(classificator, examples, duplicates_per_code, llm_rows)


def _complete_rows(
    classificator: list[ClassificatorRow],
    examples: list[ExampleRow],
    duplicates_per_code: int,
    llm_rows: list[dict],
):
    by_code: dict[str, list[dict]] = {c.code: [] for c in classificator}
    seen_descriptions: set[tuple[str, str]] = set()
    for row in llm_rows:
        code = str(row.get('code','')).strip()
        description = str(row.get('description','')).strip()
        if code not in by_code or not description:
            continue
        c = next(c for c in classificator if c.code == code)
        style_hint = examples[0].description if examples else ''
        description = clean_generated_description(description, code=code, category_text=c.text, note=c.note, style_hint=style_hint)
        key = (code, description)
        if description and key not in seen_descriptions:
            by_code[code].append({'code': code, 'description': description})
            seen_descriptions.add(key)

    style_hint = examples[0].description if examples else ''
    completed=[]
    for c in classificator:
        code_rows = by_code[c.code][:duplicates_per_code]
        while len(code_rows) < duplicates_per_code:
            fallback = _template_row(c, len(code_rows) + 1, style_hint)
            if fallback['description'] in {r['description'] for r in code_rows}:
                fallback['description'] += f" · variant {len(code_rows) + 1}"
            code_rows.append(fallback)
        completed.extend(code_rows)
    return completed


def _template_row(c: ClassificatorRow, duplicate_index: int, style_hint: str = ''):
    base = clean_generated_description(c.text, code=c.code, category_text=c.text, note=c.note, style_hint=style_hint)
    if duplicate_index == 1:
        desc = base
    else:
        opening = NATURAL_OPENINGS[(duplicate_index - 2) % len(NATURAL_OPENINGS)]
        desc = f"{opening}: {base[0].lower() + base[1:]}"
    return {"code": c.code, "description": _ensure_period(_shorten_words(desc, 16))[:180].rstrip()}


def _with_service_data(rows: list[dict], service_data=None):
    if not service_data:
        return rows
    from .service_data import apply_service_data
    return apply_service_data(rows, service_data)


def write_generated(code_path: Path, nocode_path: Path, rows: list[dict]):
    code_path.parent.mkdir(parents=True, exist_ok=True)
    wb=Workbook(); ws=wb.active; ws.append(['code','description'])
    for r in rows: ws.append([r.get('code',''), r.get('description','')])
    wb.save(code_path)
    wb=Workbook(); ws=wb.active; ws.append(['description'])
    for r in rows: ws.append([r.get('description','')])
    wb.save(nocode_path)
