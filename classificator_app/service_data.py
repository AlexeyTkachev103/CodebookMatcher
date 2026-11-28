from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from openpyxl import Workbook, load_workbook

from .excel_io import ExampleRow


@dataclass(frozen=True)
class ServiceFragment:
    type: str
    value: str
    examples_count: int = 1
    sample_description: str = ""


ROOM_RE = re.compile(r"\bпом\.?\s*№?\s*[A-ZА-Я0-9./-]+", re.I)
ELEVATION_RE = re.compile(r"\b(?:отм\.?\s*[+-]?\d+(?:[,.]\d+)?|\d+(?:[,.]\d+)?\s*м)\b", re.I)
ROW_AXIS_RE = re.compile(r"\b(?:ряд|ось|р)\s+[A-ZА-Я0-9]+(?:[-/][A-ZА-Я0-9]+)*(?:\s*[-–]\s*[A-ZА-Я0-9]+)?", re.I)
LOCATION_RE = re.compile(r"\b(?:ОПУ|ОРУ|ЩУ|Зд\.?|зд\.?|здание)\s*[.№-]?\s*[A-ZА-Я0-9-]+", re.I)
EQUIPMENT_RE = re.compile(r"\b\d{2}[A-ZА-Я]{2,}[A-ZА-Я0-9]*\b", re.I)

PATTERNS = [
    ("room", ROOM_RE),
    ("elevation", ELEVATION_RE),
    ("axis", ROW_AXIS_RE),
    ("location", LOCATION_RE),
    ("equipment", EQUIPMENT_RE),
]


def extract_service_data(rows: Iterable[ExampleRow], clean_rows: Iterable[ExampleRow] | None = None) -> list[ServiceFragment]:
    found: OrderedDict[tuple[str, str], dict] = OrderedDict()
    for row in rows:
        description = str(row.description or "")
        for kind, pattern in PATTERNS:
            for match in pattern.finditer(description):
                value = _normalize_fragment(match.group(0))
                if not _valid_fragment(value):
                    continue
                key = (kind, value)
                if key not in found:
                    found[key] = {
                        "type": kind,
                        "value": value,
                        "examples_count": 0,
                        "sample_description": description.strip(),
                    }
                found[key]["examples_count"] += 1
    return [ServiceFragment(**data) for data in found.values()]


def clean_service_text(text: str, fragments: Iterable[ServiceFragment] | None = None) -> str:
    cleaned = str(text or "")
    values = sorted({f.value for f in fragments or [] if f.value}, key=len, reverse=True)
    for value in values:
        cleaned = re.sub(re.escape(value), " ", cleaned, flags=re.I)
    for _, pattern in PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    cleaned = re.sub(r"^[\s.,;:—\-]+", "", cleaned)
    cleaned = re.sub(r"\s+[.。]", ".", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\n\r,;:—-")
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def apply_service_data(rows: list[dict], fragments: Iterable[ServiceFragment] | None = None) -> list[dict]:
    service_values = _service_prefixes(list(fragments or []))
    if not service_values:
        return rows
    out = []
    for index, row in enumerate(rows):
        prefix = service_values[index % len(service_values)]
        description = str(row.get("description", "")).strip()
        if prefix and description and prefix.lower() not in description.lower():
            description = f"{prefix}. {description}"
        out.append({**row, "description": _normalize_sentence(description)})
    return out


def write_service_data(path: str | Path, fragments: Iterable[ServiceFragment]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "service_data"
    headers = ["type", "value", "examples_count", "sample_description"]
    ws.append(headers)
    for fragment in fragments:
        ws.append([
            fragment.type,
            fragment.value,
            fragment.examples_count,
            fragment.sample_description,
        ])
    wb.save(path)
    return path


def read_service_data(path: str | Path) -> list[ServiceFragment]:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    rows = ws.iter_rows(values_only=True)
    try:
        headers = [str(v or "").strip().lower() for v in next(rows)]
    except StopIteration:
        return []
    indexes = {name: headers.index(name) for name in ("type", "value") if name in headers}
    if "value" not in indexes:
        return []
    count_i = headers.index("examples_count") if "examples_count" in headers else None
    sample_i = headers.index("sample_description") if "sample_description" in headers else None
    out = []
    for row in rows:
        value = _cell(row, indexes["value"])
        if not value:
            continue
        kind = _cell(row, indexes.get("type")) or "service"
        count_raw = _cell(row, count_i)
        try:
            count = int(float(count_raw)) if count_raw else 1
        except ValueError:
            count = 1
        out.append(ServiceFragment(kind, value, count, _cell(row, sample_i)))
    return out


def _cell(row, idx) -> str:
    if idx is None or idx >= len(row):
        return ""
    return "" if row[idx] is None else str(row[idx]).strip()


def _service_prefixes(fragments: list[ServiceFragment]) -> list[str]:
    by_sample: OrderedDict[str, list[tuple[int, str]]] = OrderedDict()
    singles: list[str] = []
    for fragment in fragments:
        value = fragment.value.strip(" .")
        if not value:
            continue
        sample = (fragment.sample_description or "").strip()
        if sample and value.lower() in sample.lower():
            by_sample.setdefault(sample, []).append((sample.lower().find(value.lower()), value))
        else:
            singles.append(value)
    prefixes: list[str] = []
    for parts in by_sample.values():
        ordered = []
        seen = set()
        for _, value in sorted(parts, key=lambda item: item[0]):
            key = value.lower()
            if key not in seen:
                ordered.append(value)
                seen.add(key)
        if ordered:
            prefixes.append(". ".join(ordered))
    prefixes.extend(singles)
    deduped: list[str] = []
    seen = set()
    for prefix in prefixes:
        key = prefix.lower()
        if key not in seen:
            deduped.append(prefix)
            seen.add(key)
    return deduped


def _normalize_fragment(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip(" \t\n\r,;:—-")


def _valid_fragment(value: str) -> bool:
    return bool(value and len(value) >= 3 and not value.isdigit())


def _normalize_sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    text = re.sub(r"\.\s*\.", ".", text)
    return text
