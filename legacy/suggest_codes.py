#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable

try:
    from openpyxl import load_workbook
except ImportError as exc:  # pragma: no cover
    raise SystemExit("openpyxl is required. Install it with: pip install openpyxl") from exc


CYR_TO_LATIN = str.maketrans({"А": "A", "В": "B", "С": "C", "О": "O", "Р": "P", "а": "A", "в": "B", "с": "C", "о": "O", "р": "P"})
FULL_CODE_RE = re.compile(r"^\s*([A-Za-zА-Яа-я])\s*[-_ ]*0*([0-9]{1,4})\s*$")
TOKEN_RE = re.compile(r"[A-Za-zА-Яа-я0-9]+", re.IGNORECASE)
NON_ALNUM_RE = re.compile(r"[^A-Za-zА-Яа-я0-9]+", re.IGNORECASE)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or", "that", "the",
    "to", "was", "were", "with", "без", "блоке", "был", "была", "были", "было", "в", "во", "вы", "выявлено", "где", "для",
    "до", "его", "ее", "если", "же", "за", "замечание", "здание", "здании", "из", "или", "к", "как", "ко", "ли", "между",
    "метр", "метра", "метров", "мы", "на", "над", "не", "нет", "но", "о", "об", "обо", "объекте", "объекте", "объект",
    "один", "одна", "одного", "одной", "одну", "около", "он", "она", "они", "ось", "от", "отм", "по", "под", "пом",
    "помещение", "помещении", "помещений", "при", "про", "проведен", "проведена", "проведено", "районе", "ряд", "с", "со",
    "так", "также", "то", "у", "уже", "через", "что", "эта", "эти", "этот", "это", "энергоблоке", "я", "двух", "зд",
}

RUSSIAN_SUFFIXES = tuple(sorted({
    "иями", "ями", "ами", "ости", "ость", "остью", "ующего", "ующая", "ующие", "ующий", "ующую", "ущего", "ущая",
    "ущее", "ущие", "ущий", "ущую", "енного", "енная", "енное", "енные", "енный", "енному", "енным", "енной", "ической",
    "ическим", "ический", "ическая", "ическое", "ические", "ических", "ического", "ическому", "ого", "ему", "ому", "ее",
    "ие", "ые", "ое", "ей", "ий", "ый", "ой", "ем", "им", "ым", "ом", "их", "ых", "ую", "юю", "ая", "яя", "ою",
    "ею", "ить", "ать", "ять", "еть", "нуть", "ться", "тся", "ешь", "ете", "ите", "ют", "ут", "ет", "ит", "ил",
    "ыл", "ен", "ена", "ено", "ены", "ала", "или", "ыло", "ими", "его", "иям", "ием", "иях", "ии", "ов", "ев",
    "ам", "ям", "ах", "ях", "ию", "ью", "ия", "ья", "а", "е", "и", "о", "у", "ы", "ю", "я", "ь"
}, key=len, reverse=True))

ENGLISH_SUFFIXES = tuple(sorted({
    "ization", "ations", "ation", "ments", "ment", "ingly", "ingly", "ingly", "ingly", "ously", "ously", "ingly",
    "ingly", "ation", "ingly", "ness", "less", "able", "ible", "ings", "ing", "edly", "edly", "edly", "edly", "edly",
    "edly", "edly", "edly", "edly", "edly", "edly", "ed", "ers", "er", "ies", "ied", "es", "s"
}, key=len, reverse=True))

INPUT_HEADER_HINTS = ("описан", "description", "desc", "text", "remark", "comment", "problem", "issue", "detail")
TEXT_HEADER_HINTS = ("признак", "describ", "description", "описан", "text", "trait", "detail")
NOTE_HEADER_HINTS = ("note", "categoryname", "category_name", "наименован", "категори", "group", "section")
FULL_CODE_HEADER_HINTS = ("code", "код", "category", "classifier")
PREFIX_HEADER_HINTS = ("категори", "prefix", "буква")
NUMBER_HEADER_HINTS = ("кодсну", "codesnu", "number", "num", "номер")


@dataclass
class TextFeatures:
    tokens: list[str]
    stems: list[str]
    token_set: set[str]
    stem_set: set[str]
    core_token_set: set[str]
    core_stem_set: set[str]
    bigrams: set[str]
    core_bigrams: set[str]
    chargrams: set[str]
    core_chargrams: set[str]
    stem_to_display: dict[str, str]
    stem_weight_sum: float = 0.0
    token_weight_sum: float = 0.0


@dataclass
class ClassificatorEntry:
    excel_row: int
    code: str
    text: str
    note: str
    features: TextFeatures


@dataclass
class Suggestion:
    entry: ClassificatorEntry
    score: float
    matched_keywords: list[str] = field(default_factory=list)
    exact_keywords: list[str] = field(default_factory=list)
    fuzzy_keywords: list[str] = field(default_factory=list)


class CliError(Exception):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Suggest classificator codes from description rows without using LLMs")
    parser.add_argument("--input", required=True, help="Input .xlsx file with descriptions only")
    parser.add_argument("--classificator", required=True, help="Classificator .xlsx file")
    parser.add_argument("--output", help="Output .json file. Default: same name as input with .json")
    parser.add_argument("--input-sheet", help="Input sheet name. Default: first sheet")
    parser.add_argument("--classificator-sheet", help="Classificator sheet name. Default: first sheet")
    parser.add_argument("--input-column", help="Column name with input descriptions")
    parser.add_argument("--class-code-column", help="Column name with full code, e.g. A050")
    parser.add_argument("--class-prefix-column", help="Column name with code prefix, e.g. A")
    parser.add_argument("--class-number-column", help="Column name with numeric code part, e.g. 050")
    parser.add_argument("--class-text-column", help="Column name with classificator description text")
    parser.add_argument("--class-note-column", help="Optional note/category name column")
    parser.add_argument("--top-n", type=int, default=5, help="Number of suggestions per input row. Default: 5")
    parser.add_argument("--min-score", type=float, default=0.14, help="Minimum score to keep a suggestion. Default: 0.14")
    parser.add_argument("--perfect-score", type=float, default=0.62, help="Score threshold for perfect status. Default: 0.62")
    parser.add_argument("--perfect-gap", type=float, default=0.14, help="Top1 vs Top2 score gap for perfect status. Default: 0.14")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    classificator_path = Path(args.classificator).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve() if args.output else input_path.with_suffix(".json")

    if args.top_n < 1:
        raise SystemExit("--top-n must be >= 1")

    try:
        input_sheet, input_headers, input_rows = read_sheet(input_path, args.input_sheet)
        class_sheet, class_headers, class_rows = read_sheet(classificator_path, args.classificator_sheet)

        input_column = choose_input_column(input_headers, input_rows, args.input_column)
        class_columns = choose_classificator_columns(
            class_headers,
            class_rows,
            full_code_column=args.class_code_column,
            prefix_column=args.class_prefix_column,
            number_column=args.class_number_column,
            text_column=args.class_text_column,
            note_column=args.class_note_column,
        )

        entries = build_classificator_entries(class_rows, class_columns)
        if not entries:
            raise CliError("No valid classificator rows found")

        idf = build_idf(entries)
        apply_weights(entries, idf)
        results = build_results(
            input_rows=input_rows,
            input_column=input_column,
            entries=entries,
            idf=idf,
            top_n=args.top_n,
            min_score=args.min_score,
            perfect_score=args.perfect_score,
            perfect_gap=args.perfect_gap,
        )

        payload = {
            "input_file": str(input_path),
            "input_sheet": input_sheet,
            "input_column": input_column,
            "classificator_file": str(classificator_path),
            "classificator_sheet": class_sheet,
            "classificator_columns": class_columns,
            "saved_to": str(output_path),
            "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "top_n": args.top_n,
            "min_score": args.min_score,
            "rows_total": len(results),
            "summary": dict(Counter(row["status"] for row in results)),
            "rows": results,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"Saved JSON: {output_path}")
        print(f"Input rows: {len(results)}")
        for status, count in Counter(row["status"] for row in results).items():
            print(f"  {status}: {count}")
        print(f"Detected input column: {input_column}")
        print(f"Detected classificator columns: {class_columns}")
        return 0
    except CliError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


def read_sheet(path: Path, sheet_name: str | None) -> tuple[str, list[str], list[dict[str, object]]]:
    if not path.exists():
        raise CliError(f"File not found: {path}")
    if path.suffix.lower() != ".xlsx":
        raise CliError(f"Only .xlsx files are supported: {path}")

    workbook = load_workbook(path, read_only=True, data_only=True)
    chosen_sheet = sheet_name or workbook.sheetnames[0]
    if chosen_sheet not in workbook.sheetnames:
        raise CliError(f"Sheet '{chosen_sheet}' not found in {path.name}. Available: {', '.join(workbook.sheetnames)}")

    sheet = workbook[chosen_sheet]
    rows_iter = sheet.iter_rows(values_only=True)
    try:
        header_row = next(rows_iter)
    except StopIteration:
        raise CliError(f"Sheet '{chosen_sheet}' in {path.name} is empty")

    headers = make_unique_headers(header_row)
    rows: list[dict[str, object]] = []
    for excel_row, row in enumerate(rows_iter, start=2):
        values = list(row)
        if len(values) < len(headers):
            values.extend([None] * (len(headers) - len(values)))
        row_dict = {headers[i]: values[i] for i in range(len(headers))}
        row_dict["__excel_row__"] = excel_row
        rows.append(row_dict)
    return chosen_sheet, headers, rows


def make_unique_headers(header_row: Iterable[object]) -> list[str]:
    headers: list[str] = []
    seen: Counter[str] = Counter()
    for index, value in enumerate(header_row, start=1):
        raw = str(value).strip() if value is not None and str(value).strip() else f"column_{index}"
        seen[raw] += 1
        headers.append(raw if seen[raw] == 1 else f"{raw}_{seen[raw]}")
    return headers


def choose_input_column(headers: list[str], rows: list[dict[str, object]], forced: str | None) -> str:
    if forced:
        if forced not in headers:
            raise CliError(f"Input column '{forced}' not found. Available: {', '.join(headers)}")
        return forced

    if len(headers) == 1:
        return headers[0]

    scored: list[tuple[float, str]] = []
    for header in headers:
        normalized = normalize_header(header)
        values = sample_column_values(rows, header)
        avg_len = average_text_length(values)
        filled = len(values)
        score = hint_score(normalized, INPUT_HEADER_HINTS) * 10
        score += min(avg_len / 10.0, 8.0)
        score += min(filled / 5.0, 3.0)
        scored.append((score, header))
    scored.sort(reverse=True)
    return scored[0][1]


def choose_classificator_columns(
    headers: list[str],
    rows: list[dict[str, object]],
    full_code_column: str | None,
    prefix_column: str | None,
    number_column: str | None,
    text_column: str | None,
    note_column: str | None,
) -> dict[str, str]:
    if text_column and text_column not in headers:
        raise CliError(f"Classificator text column '{text_column}' not found. Available: {', '.join(headers)}")
    if full_code_column and full_code_column not in headers:
        raise CliError(f"Classificator code column '{full_code_column}' not found. Available: {', '.join(headers)}")
    if prefix_column and prefix_column not in headers:
        raise CliError(f"Classificator prefix column '{prefix_column}' not found. Available: {', '.join(headers)}")
    if number_column and number_column not in headers:
        raise CliError(f"Classificator number column '{number_column}' not found. Available: {', '.join(headers)}")
    if note_column and note_column not in headers:
        raise CliError(f"Classificator note column '{note_column}' not found. Available: {', '.join(headers)}")

    text_col = text_column or detect_text_column(headers, rows)
    note_col = note_column or detect_note_column(headers, rows, excluded={text_col})

    if full_code_column:
        return {"code_column": full_code_column, "text_column": text_col, "note_column": note_col or ""}

    detected_full_code = detect_full_code_column(headers, rows, excluded={text_col, note_col} if note_col else {text_col})
    if detected_full_code:
        return {"code_column": detected_full_code, "text_column": text_col, "note_column": note_col or ""}

    prefix_col = prefix_column or detect_prefix_column(headers, rows, excluded={text_col, note_col} if note_col else {text_col})
    number_col = number_column or detect_number_column(headers, rows, excluded={text_col, note_col, prefix_col} if note_col else {text_col, prefix_col})
    if not prefix_col or not number_col:
        raise CliError(
            "Could not detect classificator code columns automatically. Use --class-code-column or --class-prefix-column with --class-number-column"
        )
    return {
        "prefix_column": prefix_col,
        "number_column": number_col,
        "text_column": text_col,
        "note_column": note_col or "",
    }


def detect_text_column(headers: list[str], rows: list[dict[str, object]]) -> str:
    scored: list[tuple[float, str]] = []
    for header in headers:
        normalized = normalize_header(header)
        values = sample_column_values(rows, header)
        avg_len = average_text_length(values)
        filled = len(values)
        score = hint_score(normalized, TEXT_HEADER_HINTS) * 10
        score += min(avg_len / 8.0, 10.0)
        score += min(filled / 8.0, 3.0)
        score += 1.5 if avg_len >= 25 else 0.0
        scored.append((score, header))
    scored.sort(reverse=True)
    return scored[0][1]


def detect_note_column(headers: list[str], rows: list[dict[str, object]], excluded: set[str]) -> str | None:
    scored: list[tuple[float, str]] = []
    for header in headers:
        if header in excluded:
            continue
        normalized = normalize_header(header)
        values = sample_column_values(rows, header)
        avg_len = average_text_length(values)
        score = hint_score(normalized, NOTE_HEADER_HINTS) * 10
        score += 1.0 if 4 <= avg_len <= 60 else 0.0
        if score > 0:
            scored.append((score, header))
    scored.sort(reverse=True)
    return scored[0][1] if scored else None


def detect_full_code_column(headers: list[str], rows: list[dict[str, object]], excluded: set[str]) -> str | None:
    scored: list[tuple[float, str]] = []
    for header in headers:
        if header in excluded:
            continue
        values = sample_column_values(rows, header)
        if not values:
            continue
        ratio = share(values, looks_like_full_code)
        normalized = normalize_header(header)
        score = ratio * 20 + hint_score(normalized, FULL_CODE_HEADER_HINTS) * 8
        if ratio >= 0.5 or score >= 10:
            scored.append((score, header))
    scored.sort(reverse=True)
    return scored[0][1] if scored else None


def detect_prefix_column(headers: list[str], rows: list[dict[str, object]], excluded: set[str]) -> str | None:
    scored: list[tuple[float, str]] = []
    for header in headers:
        if header in excluded:
            continue
        values = sample_column_values(rows, header)
        if not values:
            continue
        ratio = share(values, looks_like_prefix)
        normalized = normalize_header(header)
        score = ratio * 20 + hint_score(normalized, PREFIX_HEADER_HINTS) * 8
        if ratio >= 0.5 or score >= 10:
            scored.append((score, header))
    scored.sort(reverse=True)
    return scored[0][1] if scored else None


def detect_number_column(headers: list[str], rows: list[dict[str, object]], excluded: set[str]) -> str | None:
    scored: list[tuple[float, str]] = []
    for header in headers:
        if header in excluded:
            continue
        values = sample_column_values(rows, header)
        if not values:
            continue
        ratio = share(values, looks_like_number_code)
        normalized = normalize_header(header)
        score = ratio * 20 + hint_score(normalized, NUMBER_HEADER_HINTS) * 8
        if ratio >= 0.5 or score >= 10:
            scored.append((score, header))
    scored.sort(reverse=True)
    return scored[0][1] if scored else None


def build_classificator_entries(rows: list[dict[str, object]], columns: dict[str, str]) -> list[ClassificatorEntry]:
    entries: list[ClassificatorEntry] = []
    for row in rows:
        code = build_code(row, columns)
        text = clean_cell(row.get(columns["text_column"]))
        note = clean_cell(row.get(columns.get("note_column", ""))) if columns.get("note_column") else ""
        if not code or not text:
            continue
        entries.append(
            ClassificatorEntry(
                excel_row=int(row["__excel_row__"]),
                code=code,
                text=text,
                note=note,
                features=extract_features(text),
            )
        )
    return entries


def build_code(row: dict[str, object], columns: dict[str, str]) -> str:
    if "code_column" in columns:
        return normalize_full_code(clean_cell(row.get(columns["code_column"])))

    prefix = clean_cell(row.get(columns["prefix_column"]))
    number = clean_cell(row.get(columns["number_column"]))
    if not prefix and not number:
        return ""
    prefix = normalize_code_prefix(prefix)
    digits = digits_only(number)
    if not prefix or not digits:
        return ""
    return f"{prefix}{digits.zfill(3)}"


def normalize_full_code(value: str) -> str:
    match = FULL_CODE_RE.match(value)
    if not match:
        return ""
    prefix = normalize_code_prefix(match.group(1))
    digits = match.group(2).zfill(3)
    return f"{prefix}{digits}"


def normalize_code_prefix(value: str) -> str:
    value = value.strip().translate(CYR_TO_LATIN).upper()
    if not value:
        return ""
    return value[0]


def digits_only(value: str) -> str:
    return "".join(ch for ch in value if ch.isdigit())


def clean_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value).replace("\xa0", " ").strip()


def sample_column_values(rows: list[dict[str, object]], header: str, limit: int = 30) -> list[str]:
    values: list[str] = []
    for row in rows:
        value = clean_cell(row.get(header))
        if value:
            values.append(value)
        if len(values) >= limit:
            break
    return values


def average_text_length(values: list[str]) -> float:
    if not values:
        return 0.0
    return sum(len(v) for v in values) / len(values)


def hint_score(normalized_header: str, hints: tuple[str, ...]) -> float:
    return sum(1.0 for hint in hints if hint in normalized_header)


def normalize_header(value: str) -> str:
    return NON_ALNUM_RE.sub("", value.lower().replace("ё", "е"))


def share(values: list[str], predicate) -> float:
    if not values:
        return 0.0
    return sum(1 for value in values if predicate(value)) / len(values)


def looks_like_full_code(value: str) -> bool:
    return bool(FULL_CODE_RE.match(value))


def looks_like_prefix(value: str) -> bool:
    value = value.strip()
    return len(value) == 1 and value.isalpha()


def looks_like_number_code(value: str) -> bool:
    value = digits_only(value)
    return 1 <= len(value) <= 4 and value.isdigit()


def build_idf(entries: list[ClassificatorEntry]) -> dict[str, float]:
    df: Counter[str] = Counter()
    for entry in entries:
        for stem in entry.features.stem_set:
            df[stem] += 1
    total = len(entries)
    return {stem: 1.0 + math.log((1 + total) / (1 + count)) for stem, count in df.items()}


def apply_weights(entries: list[ClassificatorEntry], idf: dict[str, float]) -> None:
    for entry in entries:
        entry.features.stem_weight_sum = sum(idf.get(stem, 1.0) for stem in entry.features.stem_set)
        entry.features.token_weight_sum = sum(idf.get(stem_word(token), 1.0) for token in entry.features.token_set)


def build_results(
    input_rows: list[dict[str, object]],
    input_column: str,
    entries: list[ClassificatorEntry],
    idf: dict[str, float],
    top_n: int,
    min_score: float,
    perfect_score: float,
    perfect_gap: float,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    vocab = set(idf)
    for row in input_rows:
        excel_row = int(row["__excel_row__"])
        description = clean_cell(row.get(input_column))
        if not description:
            results.append(
                {
                    "input_excel_row": excel_row,
                    "description": "",
                    "status": "empty",
                    "best_code": None,
                    "top_suggestions": [],
                }
            )
            continue

        features = extract_features(description)
        suggestions = suggest_for_text(features, entries, idf, vocab, top_n, min_score)
        best = suggestions[0] if suggestions else None
        second = suggestions[1] if len(suggestions) > 1 else None
        status = classify_status(best, second, perfect_score, perfect_gap)

        results.append(
            {
                "input_excel_row": excel_row,
                "description": description,
                "status": status,
                "best_code": best.entry.code if best else None,
                "top_suggestions": [
                    {
                        "rank": rank,
                        "classificator_excel_row": suggestion.entry.excel_row,
                        "code": suggestion.entry.code,
                        "category_name": suggestion.entry.note,
                        "score": round(suggestion.score, 3),
                        "matched_keywords": suggestion.matched_keywords,
                        "classificator_text": suggestion.entry.text,
                    }
                    for rank, suggestion in enumerate(suggestions, start=1)
                ],
            }
        )
    return results


def classify_status(best: Suggestion | None, second: Suggestion | None, perfect_score: float, perfect_gap: float) -> str:
    if not best:
        return "empty"
    gap = best.score - second.score if second else best.score
    if best.score >= perfect_score and gap >= perfect_gap:
        return "perfect"
    return "normal"


def suggest_for_text(
    input_features: TextFeatures,
    entries: list[ClassificatorEntry],
    idf: dict[str, float],
    vocab: set[str],
    top_n: int,
    min_score: float,
) -> list[Suggestion]:
    if not input_features.stem_set:
        return []

    scored: list[Suggestion] = []
    input_weight_sum = sum(idf.get(stem, 1.0) for stem in input_features.stem_set if stem in vocab) or float(len(input_features.stem_set)) or 1.0
    core_input_weight_sum = sum(idf.get(stem, 1.0) for stem in input_features.core_stem_set if stem in vocab) or input_weight_sum

    for entry in entries:
        suggestion = compare_features(input_features, input_weight_sum, core_input_weight_sum, entry, idf)
        if suggestion.score >= min_score:
            scored.append(suggestion)

    scored.sort(key=lambda item: (-item.score, item.entry.code, item.entry.excel_row))
    return scored[:top_n]


def compare_features(
    input_features: TextFeatures,
    input_weight_sum: float,
    core_input_weight_sum: float,
    entry: ClassificatorEntry,
    idf: dict[str, float],
) -> Suggestion:
    class_features = entry.features
    class_weight_sum = class_features.stem_weight_sum or 1.0

    exact_stems = input_features.stem_set & class_features.stem_set
    exact_weight = sum(idf.get(stem, 1.0) for stem in exact_stems)

    fuzzy_pairs = fuzzy_matches(input_features.stem_set - exact_stems, class_features.stem_set - exact_stems)
    fuzzy_weight = sum(idf.get(class_stem, 1.0) * similarity for _, class_stem, similarity in fuzzy_pairs)

    match_weight = exact_weight + 0.85 * fuzzy_weight
    input_coverage = match_weight / input_weight_sum if match_weight else 0.0
    class_coverage = match_weight / class_weight_sum if match_weight else 0.0
    keyword_dice = (2.0 * match_weight / (input_weight_sum + class_weight_sum)) if match_weight else 0.0

    core_exact_stems = input_features.core_stem_set & class_features.stem_set
    core_exact_weight = sum(idf.get(stem, 1.0) for stem in core_exact_stems)
    core_fuzzy_pairs = fuzzy_matches(input_features.core_stem_set - core_exact_stems, class_features.stem_set - core_exact_stems)
    core_fuzzy_weight = sum(idf.get(class_stem, 1.0) * similarity for _, class_stem, similarity in core_fuzzy_pairs)
    core_match_weight = core_exact_weight + 0.85 * core_fuzzy_weight
    core_coverage = core_match_weight / core_input_weight_sum if core_match_weight else 0.0

    token_common = input_features.token_set & class_features.token_set
    token_weight = sum(idf.get(stem_word(token), 1.0) for token in token_common)
    token_total = (input_features.token_weight_sum or 1.0) + (class_features.token_weight_sum or 1.0)
    token_score = (2 * token_weight / token_total) if token_weight else 0.0

    bigram_score = dice_score(input_features.bigrams, class_features.bigrams)
    core_bigram_score = dice_score(input_features.core_bigrams, class_features.bigrams)
    char_score = dice_score(input_features.chargrams, class_features.chargrams)
    core_char_score = dice_score(input_features.core_chargrams, class_features.chargrams)

    if not exact_stems and not fuzzy_pairs and max(bigram_score, core_bigram_score) < 0.12 and max(char_score, core_char_score) < 0.18:
        return Suggestion(entry=entry, score=0.0)

    score = (
        0.28 * input_coverage
        + 0.15 * class_coverage
        + 0.24 * core_coverage
        + 0.10 * keyword_dice
        + 0.08 * token_score
        + 0.05 * bigram_score
        + 0.05 * core_bigram_score
        + 0.05 * char_score
    )
    score += 0.03 * core_char_score
    if class_coverage > input_coverage * 1.5 and core_coverage == 0.0:
        score -= min(0.08, class_coverage - input_coverage)
    max_keyword_weight = max((idf.get(keyword, 1.0) for keyword in exact_stems | {class_stem for _, class_stem, _ in fuzzy_pairs}), default=0.0)
    if max_keyword_weight >= 4.8:
        score += 0.04
    if len(core_exact_stems) >= 2:
        score += 0.04
    elif core_exact_stems and core_fuzzy_pairs:
        score += 0.02
    score = max(0.0, min(score, 1.0))

    matched_keywords = ranked_keywords(exact_stems | core_exact_stems, fuzzy_pairs + core_fuzzy_pairs, idf)
    return Suggestion(
        entry=entry,
        score=score,
        matched_keywords=matched_keywords,
        exact_keywords=sorted(exact_stems),
        fuzzy_keywords=sorted({class_stem for _, class_stem, _ in fuzzy_pairs}),
    )


def ranked_keywords(exact_stems: set[str], fuzzy_pairs: list[tuple[str, str, float]], idf: dict[str, float], limit: int = 8) -> list[str]:
    weighted: list[tuple[float, str]] = []
    for stem in exact_stems:
        weighted.append((idf.get(stem, 1.0) + 1.0, stem))
    for _, class_stem, similarity in fuzzy_pairs:
        weighted.append((idf.get(class_stem, 1.0) * similarity, class_stem))
    weighted.sort(key=lambda item: (-item[0], item[1]))

    result: list[str] = []
    seen: set[str] = set()
    for _, stem in weighted:
        if stem in seen:
            continue
        seen.add(stem)
        result.append(stem)
        if len(result) >= limit:
            break
    return result


def fuzzy_matches(input_stems: set[str], class_stems: set[str]) -> list[tuple[str, str, float]]:
    candidates: list[tuple[float, str, str]] = []
    for input_stem in input_stems:
        for class_stem in class_stems:
            similarity = stem_similarity(input_stem, class_stem)
            if similarity >= 0.72:
                candidates.append((similarity, input_stem, class_stem))

    candidates.sort(reverse=True)
    used_input: set[str] = set()
    used_class: set[str] = set()
    chosen: list[tuple[str, str, float]] = []
    for similarity, input_stem, class_stem in candidates:
        if input_stem in used_input or class_stem in used_class:
            continue
        used_input.add(input_stem)
        used_class.add(class_stem)
        chosen.append((input_stem, class_stem, similarity))
    return chosen


@lru_cache(maxsize=50000)
def stem_similarity(left: str, right: str) -> float:
    if left == right:
        return 1.0
    if min(len(left), len(right)) < 4:
        return 0.0

    shorter, longer = (left, right) if len(left) <= len(right) else (right, left)
    prefix = common_prefix_length(left, right)
    if len(shorter) >= 5 and longer.startswith(shorter):
        return 0.94 if len(shorter) >= 7 else 0.88

    grams_left = token_chargrams(left)
    grams_right = token_chargrams(right)
    dice = dice_score(grams_left, grams_right)
    if prefix >= 5 and dice >= 0.35:
        return min(0.92, 0.64 + 0.30 * dice)
    if dice >= 0.84:
        return min(0.90, 0.50 + 0.35 * dice)
    return 0.0


@lru_cache(maxsize=50000)
def common_prefix_length(left: str, right: str) -> int:
    size = 0
    for a, b in zip(left, right):
        if a != b:
            break
        size += 1
    return size


def dice_score(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    common = len(left & right)
    if not common:
        return 0.0
    return (2.0 * common) / (len(left) + len(right))


def extract_features(text: str) -> TextFeatures:
    tokens = tokenize(text)
    stems = [stem_word(token) for token in tokens]
    core_tokens = tokens[:6]
    core_stems = stems[:6]
    stem_to_display: dict[str, str] = {}
    for token, stem in zip(tokens, stems):
        stem_to_display.setdefault(stem, stem)
    return TextFeatures(
        tokens=tokens,
        stems=stems,
        token_set=set(tokens),
        stem_set=set(stems),
        core_token_set=set(core_tokens),
        core_stem_set=set(core_stems),
        bigrams={f"{a} {b}" for a, b in zip(stems, stems[1:])},
        core_bigrams={f"{a} {b}" for a, b in zip(core_stems, core_stems[1:])},
        chargrams=text_chargrams(" ".join(stems)),
        core_chargrams=text_chargrams(" ".join(core_stems)),
        stem_to_display=stem_to_display,
    )


def tokenize(text: str) -> list[str]:
    base = normalize_text(text)
    tokens: list[str] = []
    for token in TOKEN_RE.findall(base):
        if token.isdigit():
            continue
        if any(ch.isdigit() for ch in token):
            continue
        if len(token) < 2:
            continue
        if token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def normalize_text(text: str) -> str:
    value = str(text).replace("\xa0", " ").replace("\r", " ").replace("\n", " ")
    value = re.sub(r'["«][^"»]{16,}["»]', ' ', value)
    value = value.lower().replace("ё", "е")
    value = value.replace("/", " ").replace("\\", " ")
    value = re.sub(r"[\"'`«»„“”()\[\]{}:;,.!?№%+*=<>|]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def stem_word(token: str) -> str:
    if re.fullmatch(r"[a-z]+", token):
        return stem_english(token)
    return stem_russian(token)


def stem_english(token: str) -> str:
    word = token
    if len(word) <= 4:
        return word
    for suffix in ENGLISH_SUFFIXES:
        if len(word) - len(suffix) < 3:
            continue
        if word.endswith(suffix):
            word = word[: -len(suffix)]
            break
    return word


def stem_russian(token: str) -> str:
    word = token
    if len(word) <= 4:
        return word
    for suffix in RUSSIAN_SUFFIXES:
        if len(word) - len(suffix) < 3:
            continue
        if word.endswith(suffix):
            word = word[: -len(suffix)]
            break
    if len(word) > 6 and word.endswith("ост"):
        word = word[:-3]
    if len(word) > 5 and word.endswith("нн"):
        word = word[:-1]
    if len(word) > 5 and word.endswith("ь"):
        word = word[:-1]
    return word


@lru_cache(maxsize=50000)
def token_chargrams(token: str, n: int = 3) -> set[str]:
    compact = token.strip()
    if not compact:
        return set()
    if len(compact) <= n:
        return {compact}
    return {compact[index : index + n] for index in range(len(compact) - n + 1)}


def text_chargrams(text: str, n: int = 3) -> set[str]:
    compact = text.replace(" ", "")
    if not compact:
        return set()
    if len(compact) <= n:
        return {compact}
    return {compact[index : index + n] for index in range(len(compact) - n + 1)}


if __name__ == "__main__":
    raise SystemExit(main())
