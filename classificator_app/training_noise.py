from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from .excel_io import ClassificatorRow, ExampleRow

GENERIC_TEXTS = {
    'defect', 'дефект', 'ok', 'нет', 'yes', 'no', 'проверить', 'неисправность',
    'ошибка', 'замечание', 'проблема', 'issue', 'problem', 'bad', 'broken'
}


def _norm(text: str) -> str:
    text = str(text or '').strip().lower().replace('ё', 'е')
    text = re.sub(r'[^0-9a-zа-я]+', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def _is_short_or_generic(description: str) -> bool:
    norm = _norm(description)
    if not norm:
        return True
    words = norm.split()
    return len(words) <= 1 or norm in GENERIC_TEXTS


def analyze_training_examples(
    examples: list[ExampleRow],
    classificator: list[ClassificatorRow] | None = None,
) -> tuple[dict[str, Any], list[ExampleRow]]:
    """Find noisy training examples and return a cleaned row list.

    Row numbers are 1-based data rows, not counting the XLSX header.
    """
    valid_codes = {row.code for row in classificator or [] if row.code}
    summary = {
        'duplicates': 0,
        'very_short_text': 0,
        'unknown_code': 0,
        'same_description_different_codes': 0,
    }
    issues_by_row: dict[int, list[str]] = defaultdict(list)

    seen_pairs: set[tuple[str, str]] = set()
    desc_to_codes: dict[str, set[str]] = defaultdict(set)
    for row in examples:
        desc_to_codes[_norm(row.description)].add(row.code)

    conflict_descs = {desc for desc, codes in desc_to_codes.items() if desc and len(codes) > 1}

    cleaned: list[ExampleRow] = []
    for idx, row in enumerate(examples, start=1):
        key = (row.code, _norm(row.description))
        remove = False
        if key in seen_pairs:
            summary['duplicates'] += 1
            issues_by_row[idx].append('duplicate')
            remove = True
        else:
            seen_pairs.add(key)

        if _is_short_or_generic(row.description):
            summary['very_short_text'] += 1
            issues_by_row[idx].append('very short text')
            remove = True

        if valid_codes and row.code not in valid_codes:
            summary['unknown_code'] += 1
            issues_by_row[idx].append('code not in classificator')
            remove = True

        if _norm(row.description) in conflict_descs:
            summary['same_description_different_codes'] += 1
            issues_by_row[idx].append('same description has different codes')

        if not remove:
            cleaned.append(row)

    focus_rows = [
        {
            'row': row_number,
            'code': examples[row_number - 1].code,
            'description': examples[row_number - 1].description,
            'issues': ', '.join(issues),
        }
        for row_number, issues in sorted(issues_by_row.items())
    ]
    report = {
        'total_rows': len(examples),
        'clean_rows': len(cleaned),
        'problems': len(focus_rows),
        'summary': summary,
        'focus_rows': focus_rows[:50],
    }
    return report, cleaned
