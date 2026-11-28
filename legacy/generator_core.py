#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from openpyxl import Workbook

import suggest_codes as sc

JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\[{].*[\]}])\s*```", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
DEFAULT_MODEL_PREFERENCE = (
    "qwen3.5:latest",
    "qwen3.5",
    "qwen3.5:4b",
    "gemma4:e4b",
    "gemma3:12b",
    "llama3.1:8b",
    "gemma3:4b",
)
STRICT_COLUMNS = ("category", "describing", "note")
DESC_HINTS = ("describing", "опис", "description", "text", "remark")
MODE_CHOICES = ("code", "no_code", "both")
PROVIDER_CHOICES = ("none", "ollama", "api")


class CliError(Exception):
    pass


class ProviderError(Exception):
    pass


@dataclass
class GeneratorRow:
    category: str
    describing: str
    note: str


@dataclass
class GeneratedRow:
    category: str
    describing: str
    note: str
    source: str


@dataclass
class Config:
    classificator: Path
    examples: list[Path]
    block_files: list[Path]
    output_dir: Path
    mode: str
    provider: str
    ollama_base_url: str
    ollama_model: str
    api_base_url: str
    api_model: str
    api_key_env: str
    api_key: str
    rows_per_code: int
    template_variants: int
    ai_variants: int
    style_examples: int
    batch_size: int
    max_codes: int | None
    timeout: int
    env_file: Path
    report_json: Path | None


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def list_models(self) -> list[str]:
        request = Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, json.JSONDecodeError) as exc:
            raise ProviderError(f"Cannot list Ollama models: {exc}") from exc
        return [str(item.get("name", "")).strip() for item in payload.get("models", []) if str(item.get("name", "")).strip()]

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "format": schema,
            "options": {
                "temperature": 0,
                "num_predict": 1800,
            },
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        return parse_json_text(self._chat(payload))

    def chat_text(self, system: str, user: str, num_predict: int = 1200) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "num_predict": num_predict,
            },
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        return self._chat(payload)

    def _chat(self, payload: dict[str, Any]) -> str:
        request = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except HTTPError as exc:
            text = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(f"Ollama HTTP error {exc.code}: {text[:400]}") from exc
        except URLError as exc:
            raise ProviderError(f"Cannot connect to Ollama: {exc}") from exc

        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"Invalid Ollama response: {body[:400]}") from exc
        if isinstance(payload.get("message"), dict):
            return str(payload["message"].get("content", ""))
        if "response" in payload:
            return str(payload.get("response", ""))
        raise ProviderError(f"Unexpected Ollama response: {body[:400]}")


class ApiClient:
    def __init__(self, base_url: str, model: str, timeout: int, api_key: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.api_key = api_key.strip()

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "generator_response",
                    "schema": schema,
                },
            },
        }
        try:
            return parse_json_text(self._chat(payload))
        except ProviderError as exc:
            if not is_json_schema_error(exc):
                raise
        fallback_payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        return parse_json_text(self._chat(fallback_payload))

    def chat_text(self, system: str, user: str, num_predict: int = 1200) -> str:
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": num_predict,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        return self._chat(payload)

    def _chat(self, payload: dict[str, Any]) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            api_chat_url(self.base_url),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except HTTPError as exc:
            text = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(f"API HTTP error {exc.code}: {text[:400]}") from exc
        except URLError as exc:
            raise ProviderError(f"Cannot connect to API provider: {exc}") from exc

        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"Invalid API response: {body[:400]}") from exc
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ProviderError(f"Unexpected API response: {body[:400]}")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            raise ProviderError(f"Unexpected API response: {body[:400]}")
        content = message.get("content", "")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item))
            return "".join(parts)
        if content:
            return str(content)
        refusal = str(message.get("refusal", "")).strip()
        if refusal:
            raise ProviderError(f"API model refusal: {refusal[:300]}")
        raise ProviderError(f"Unexpected API response: {body[:400]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate example descriptions from a classificator and optional real examples")
    parser.add_argument("--classificator", help="Classificator XLSX with columns: category, describing, note(optional)")
    parser.add_argument("--examples", action="append", help="Optional examples XLSX with the same column structure. Can be used multiple times.")
    parser.add_argument("--block-xlsx", action="append", help="Optional XLSX files whose descriptions must not be duplicated")
    parser.add_argument("--output-dir", help="Output directory")
    parser.add_argument("--mode", choices=MODE_CHOICES, help="Output mode: code, no_code, both")
    parser.add_argument("--provider", choices=PROVIDER_CHOICES, help="Generator provider: none, ollama, api")
    parser.add_argument("--ollama-base-url", help="Ollama base URL")
    parser.add_argument("--ollama-model", help="Ollama model name")
    parser.add_argument("--api-base-url", help="OpenAI-compatible API base URL")
    parser.add_argument("--api-model", help="OpenAI-compatible API model name")
    parser.add_argument("--api-key-env", help="Environment variable name that stores API key")
    parser.add_argument("--rows-per-code", type=int, help="How many total examples to generate from one classificator row")
    parser.add_argument("--template-variants", type=int, help="Deterministic variants per code")
    parser.add_argument("--ai-variants", type=int, help="AI variants per code")
    parser.add_argument("--style-examples", type=int, help="How many example rows to pass as style hints")
    parser.add_argument("--batch-size", type=int, help="How many classificator rows per AI call")
    parser.add_argument("--max-codes", type=int, help="Optional limit of classificator rows for testing")
    parser.add_argument("--timeout", type=int, help="HTTP timeout")
    parser.add_argument("--env-file", default=".env", help="Env file path. Default: .env")
    parser.add_argument("--report-json", help="Optional machine-readable JSON report path")
    parser.add_argument("--verbose", action="store_true", help="Print detailed live progress")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        env = load_env_file(Path(args.env_file))
        config = build_config(args, env)
        rows = load_schema_rows(config.classificator)
        if config.max_codes:
            rows = rows[: config.max_codes]
        examples = load_many_schema_rows(config.examples)
        blocked = collect_blocked_descriptions(config.block_files + config.examples)
        example_by_category = group_examples(examples)

        provider = None
        selected_model = ""
        if config.provider == "ollama":
            provider = OllamaClient(config.ollama_base_url, "", config.timeout)
            selected_model = select_ollama_model(provider, config.ollama_model)
            provider.model = selected_model
        elif config.provider == "api":
            selected_model = config.api_model
            if not selected_model:
                raise CliError("API provider requires --api-model or API_MODEL in .env")
            provider = ApiClient(config.api_base_url, selected_model, config.timeout, api_key=config.api_key)

        if args.verbose:
            print(f"Loaded classificator rows: {len(rows)}", flush=True)
            print(f"Loaded style rows: {len(examples)} from {len(config.examples)} file(s)", flush=True)
            print(f"Generator target: {config.rows_per_code} row(s) per classificator row", flush=True)
            print(f"Generator provider: {config.provider}", flush=True)
            if selected_model:
                print(f"Generator model: {selected_model}", flush=True)

        generated = generate_rows(
            classificator_rows=rows,
            example_by_category=example_by_category,
            blocked=blocked,
            config=config,
            provider=provider,
            verbose=args.verbose,
        )
        if not generated:
            raise CliError("No rows were generated. Increase template/AI variants or review provider settings.")

        written = write_outputs(generated, config.output_dir, config.mode)
        print(f"Generated rows: {len(generated)}")
        for path in written:
            print(f"Saved: {path}")
        print(f"Provider: {config.provider}")
        if selected_model:
            print(f"Model: {selected_model}")
        print(f"Rows per classificator row: {config.rows_per_code}")
        print(f"Blocked descriptions: {len(blocked)}")
        print_summary(generated)
        if config.report_json:
            write_report_json(config.report_json, generated, written, config, selected_model, len(blocked))
        return 0
    except (CliError, ProviderError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


def build_config(args: argparse.Namespace, env: dict[str, str]) -> Config:
    classificator = resolve_required_path(args.classificator or env.get("CLASSIFICATOR_XLSX"), "classificator")
    examples = [Path(path).expanduser().resolve() for path in split_paths(args.examples or [])]
    examples += [Path(path).expanduser().resolve() for path in split_paths(env.get("EXAMPLES_XLSX", ""))]
    block_files = [Path(path).expanduser().resolve() for path in split_paths(args.block_xlsx or [])]
    block_files += [Path(path).expanduser().resolve() for path in split_paths(env.get("BLOCK_XLSX", ""))]
    output_dir = Path(args.output_dir or env.get("OUTPUT_DIR", "generator")).expanduser().resolve()
    mode = (args.mode or env.get("OUTPUT_MODE", "both")).strip().lower()
    if mode not in MODE_CHOICES:
        raise CliError(f"Invalid mode: {mode}. Use one of: {', '.join(MODE_CHOICES)}")
    provider = (args.provider or env.get("GENERATOR_PROVIDER", "ollama")).strip().lower()
    if provider not in PROVIDER_CHOICES:
        raise CliError(f"Invalid provider: {provider}. Use one of: {', '.join(PROVIDER_CHOICES)}")
    ollama_base_url = (args.ollama_base_url or env.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).strip()
    ollama_model = (args.ollama_model or env.get("OLLAMA_MODEL", "")).strip()
    api_base_url = (args.api_base_url or env.get("API_BASE_URL", env.get("OPENAI_BASE_URL", "https://api.openai.com"))).strip().rstrip("/")
    api_model = (args.api_model or env.get("API_MODEL", "")).strip()
    api_key_env = (args.api_key_env or env.get("API_KEY_ENV", "OPENAI_API_KEY")).strip()
    api_key = (os.environ.get(api_key_env) or env.get(api_key_env, "")).strip() if api_key_env else ""
    template_variants = positive_int(args.template_variants, env.get("TEMPLATE_VARIANTS_PER_CODE"), 2)
    ai_variants = positive_int(args.ai_variants, env.get("AI_VARIANTS_PER_CODE"), 3)
    rows_per_code = positive_int(args.rows_per_code, env.get("ROWS_PER_CODE"), template_variants + ai_variants or 1)
    style_examples = positive_int(args.style_examples, env.get("STYLE_EXAMPLES_PER_CODE"), 3)
    batch_size = positive_int(args.batch_size, env.get("AI_BATCH_SIZE"), 6)
    max_codes = optional_positive_int(args.max_codes, env.get("MAX_CODES"))
    timeout = positive_int(args.timeout, env.get("OLLAMA_TIMEOUT"), 240)
    return Config(
        classificator=classificator,
        examples=dedupe_paths(examples),
        block_files=dedupe_paths(block_files),
        output_dir=output_dir,
        mode=mode,
        provider=provider,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
        api_base_url=api_base_url,
        api_model=api_model,
        api_key_env=api_key_env,
        api_key=api_key,
        rows_per_code=rows_per_code,
        template_variants=template_variants,
        ai_variants=ai_variants,
        style_examples=style_examples,
        batch_size=batch_size,
        max_codes=max_codes,
        timeout=timeout,
        env_file=Path(args.env_file).expanduser().resolve(),
        report_json=resolve_optional_output_path(args.report_json),
    )


def load_many_schema_rows(paths: list[Path]) -> list[GeneratorRow]:
    items: list[GeneratorRow] = []
    for path in dedupe_paths(paths):
        items.extend(load_schema_rows(path))
    return items


def load_schema_rows(path: Path | None) -> list[GeneratorRow]:
    if path is None:
        return []
    _, headers, rows = sc.read_sheet(path, None)
    column_map = map_schema_columns(headers)
    items: list[GeneratorRow] = []
    for row in rows:
        category = sc.clean_cell(row.get(column_map["category"]))
        describing = sc.clean_cell(row.get(column_map["describing"]))
        note = sc.clean_cell(row.get(column_map["note"])) if column_map.get("note") else ""
        if not category or not describing:
            continue
        items.append(GeneratorRow(category=normalize_category(category), describing=normalize_linebreaks(describing), note=normalize_linebreaks(note)))
    if not items:
        raise CliError(f"No valid rows found in {path}")
    return items


def map_schema_columns(headers: list[str]) -> dict[str, str]:
    normalized = {header.lower().strip(): header for header in headers}
    if "category" not in normalized:
        raise CliError("Missing required column 'category'")
    if "describing" not in normalized:
        raise CliError("Missing required column 'describing'")
    return {
        "category": normalized["category"],
        "describing": normalized["describing"],
        "note": normalized.get("note", ""),
    }


def collect_blocked_descriptions(paths: list[Path]) -> set[str]:
    blocked: set[str] = set()
    for path in dedupe_paths([p for p in paths if p]):
        if not path.exists():
            continue
        try:
            _, headers, rows = sc.read_sheet(path, None)
        except Exception:
            continue
        desc_column = detect_description_column(headers, rows)
        if not desc_column:
            continue
        for row in rows:
            text = sc.clean_cell(row.get(desc_column))
            if text:
                blocked.add(dedupe_key(text))
    return blocked


def detect_description_column(headers: list[str], rows: list[dict[str, object]]) -> str | None:
    lowered = {header.lower().strip(): header for header in headers}
    if "describing" in lowered:
        return lowered["describing"]
    for header in headers:
        name = header.lower().strip()
        if any(hint in name for hint in DESC_HINTS):
            return header
    if len(headers) == 1:
        return headers[0]
    return sc.choose_input_column(headers, rows, None)


def group_examples(rows: list[GeneratorRow]) -> dict[str, list[GeneratorRow]]:
    grouped: dict[str, list[GeneratorRow]] = defaultdict(list)
    for row in rows:
        grouped[row.category].append(row)
    return grouped


def generate_rows(
    classificator_rows: list[GeneratorRow],
    example_by_category: dict[str, list[GeneratorRow]],
    blocked: set[str],
    config: Config,
    provider: Any | None,
    verbose: bool = False,
) -> list[GeneratedRow]:
    generated: list[GeneratedRow] = []
    seen = set(blocked)
    counts: Counter[int] = Counter()
    target = max(1, config.rows_per_code)
    indexed_rows = list(enumerate(classificator_rows))

    def try_accept(row_index: int, row: GeneratorRow, text: str, source: str) -> bool:
        if counts[row_index] >= target:
            return False
        accepted = accept_generated(row, text, source, generated, seen)
        if accepted:
            counts[row_index] += 1
            if verbose:
                print(f"Generated {row.category} #{counts[row_index]}/{target} via {source}: {preview_text(text)}", flush=True)
        return accepted

    if verbose:
        print("Generating template rows...", flush=True)
    for row_index, row in indexed_rows:
        for variant in build_template_variants(row, example_by_category.get(row.category, []), config.template_variants):
            try_accept(row_index, row, variant, "template")

    if config.provider in {"ollama", "api"} and config.ai_variants > 0 and provider is not None:
        batches = [indexed_rows[index : index + config.batch_size] for index in range(0, len(indexed_rows), config.batch_size)]
        for batch_index, batch in enumerate(batches, start=1):
            ai_payload = []
            for row_index, row in batch:
                missing = max(0, target - counts[row_index])
                if missing <= 0:
                    continue
                ai_payload.append(
                    {
                        "task_id": str(row_index),
                        "category": row.category,
                        "note": row.note,
                        "describing": row.describing,
                        "style_examples": [example.describing for example in example_by_category.get(row.category, [])[: config.style_examples]],
                        "variants_needed": min(config.ai_variants, missing),
                    }
                )
            if not ai_payload:
                continue
            if verbose:
                categories = ", ".join(item["category"] for item in ai_payload[:8])
                suffix = "..." if len(ai_payload) > 8 else ""
                print(f"LLM batch {batch_index}/{len(batches)}: requesting {sum(item['variants_needed'] for item in ai_payload)} row(s) for {len(ai_payload)} code(s): {categories}{suffix}", flush=True)
                for item in ai_payload:
                    excel_row = int(str(item["task_id"])) + 2
                    style_count = len(item.get("style_examples", []))
                    print(
                        f"LLM input row {excel_row} · {item['category']} · need {item['variants_needed']} · style rows {style_count}: {preview_text(item['describing'])}",
                        flush=True,
                    )
            ai_results = generate_ai_variants(provider, ai_payload)
            if verbose:
                received = sum(len(items) for items in ai_results.values())
                print(f"LLM batch {batch_index}/{len(batches)}: received {received} candidate row(s)", flush=True)
            for row_index, row in batch:
                variants = ai_results.get(str(row_index), []) or ai_results.get(row.category, [])
                if verbose and not variants and any(item.get("task_id") == str(row_index) for item in ai_payload):
                    print(f"LLM output row {row_index + 2} · {row.category}: no candidates returned", flush=True)
                for candidate_index, variant in enumerate(variants, start=1):
                    if verbose:
                        print(f"LLM output row {row_index + 2} · {row.category} · candidate {candidate_index}: {preview_text(variant)}", flush=True)
                    accepted = try_accept(row_index, row, variant, config.provider)
                    if verbose and not accepted:
                        print(f"LLM skipped row {row_index + 2} · {row.category} · candidate {candidate_index}: duplicate/empty/target reached", flush=True)

    if verbose:
        print("Filling missing rows...", flush=True)
    for row_index, row in indexed_rows:
        missing = max(0, target - counts[row_index])
        if missing <= 0:
            continue
        for variant in build_fallback_variants(row, missing):
            try_accept(row_index, row, variant, "fallback")
            if counts[row_index] >= target:
                break

    return generated


def build_template_variants(row: GeneratorRow, examples: list[GeneratorRow], limit: int) -> list[str]:
    if limit <= 0:
        return []
    base = compact_text(row.describing, 360)
    note = compact_text(row.note, 120)
    variants = []
    if base:
        variants.append(base)
        variants.append(decapitalize(base))
    if note and base:
        variants.append(f"{note}. {decapitalize(base)}")
        variants.append(f"{base}. {note.lower()}")
    if examples:
        sample = compact_text(examples[0].describing, 220)
        if sample:
            variants.append(rephrase_with_source(sample, base))
    cleaned = []
    seen = set()
    for text in variants:
        candidate = normalize_linebreaks(text)
        key = dedupe_key(candidate)
        if candidate and key not in seen:
            seen.add(key)
            cleaned.append(candidate)
        if len(cleaned) >= limit:
            break
    return cleaned


def generate_ai_variants(provider: Any, rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    system = (
        "Ты генерируешь новые русские описания замечаний по смыслу классификатора. "
        "Сохраняй исходный смысл. Используй style_examples только как стиль, не копируй их дословно. "
        "Верни только JSON без пояснений."
    )

    def parse_rows(response: Any) -> dict[str, list[str]]:
        result: dict[str, list[str]] = defaultdict(list)
        items = response.get("rows", []) if isinstance(response, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            category = normalize_category(sc.clean_cell(item.get("category")))
            task_id = sc.clean_cell(item.get("task_id"))
            result_key = task_id or category
            values = item.get("items", [])
            if not result_key or not isinstance(values, list):
                continue
            for text in values:
                value = normalize_linebreaks(sc.clean_cell(text))
                if value:
                    result[result_key].append(value)
        return result

    tasks = [
        {
            "task_id": row["task_id"],
            "source_category": row["category"],
            "source_note": row["note"],
            "source_text": row["describing"],
            "style_samples": row.get("style_examples", []),
            "need_count": row["variants_needed"],
        }
        for row in rows
    ]

    user = (
        "Для каждого задания сгенерируй ровно need_count новых описаний.\n"
        "Не переписывай входной JSON. Нужен только результат.\n"
        "Описание должно выглядеть как реальная строка замечания, а не как определение.\n"
        "Верни JSON вида {\"rows\":[{\"task_id\":\"0\",\"category\":\"A050\",\"items\":[\"...\",\"...\"]}]}.\n\n"
        f"{json.dumps({'tasks': tasks}, ensure_ascii=False, separators=(',', ':'))}"
    )

    try:
        return parse_rows(parse_json_text(provider.chat_text(system, user, num_predict=1800)))
    except ProviderError:
        if len(rows) <= 1:
            raise
        merged: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            single_task = {
                "task_id": row["task_id"],
                "source_category": row["category"],
                "source_note": row["note"],
                "source_text": row["describing"],
                "style_samples": row.get("style_examples", []),
                "need_count": row["variants_needed"],
            }
            single_user = (
                "Для одного задания сгенерируй ровно need_count новых описаний.\n"
                "Не переписывай входной JSON. Нужен только результат.\n"
                "Описание должно выглядеть как реальная строка замечания, а не как определение.\n"
                "Верни JSON вида {\"rows\":[{\"task_id\":\"0\",\"category\":\"A050\",\"items\":[\"...\"]}]}.\n\n"
                f"{json.dumps({'tasks': [single_task]}, ensure_ascii=False, separators=(',', ':'))}"
            )
            try:
                parsed = parse_rows(parse_json_text(provider.chat_text(system, single_user, num_predict=900)))
                for category, items in parsed.items():
                    merged[category].extend(items)
            except ProviderError:
                continue
        return merged


def accept_generated(row: GeneratorRow, text: str, source: str, generated: list[GeneratedRow], seen: set[str]) -> bool:
    candidate = normalize_linebreaks(text)
    if not candidate:
        return False
    key = dedupe_key(candidate)
    if key in seen:
        return False
    seen.add(key)
    generated.append(GeneratedRow(category=row.category, describing=candidate, note=row.note, source=source))
    return True


def build_fallback_variants(row: GeneratorRow, limit: int) -> list[str]:
    if limit <= 0:
        return []
    base = compact_text(row.describing, 360)
    note = compact_text(row.note, 120)
    options = [
        base,
        f"Выявлено: {decapitalize(base)}" if base else "",
        f"{note}. {decapitalize(base)}" if note and base else "",
        f"{note}. Выявлено: {decapitalize(base)}" if note and base else "",
        f"При обходе выявлено: {decapitalize(base)}" if base else "",
        f"Обнаружено: {decapitalize(base)}" if base else "",
        f"{base}. Требуется устранение замечания." if base else "",
        f"{base}. Необходимо устранить замечание." if base else "",
        f"{note}. Требуется устранение: {decapitalize(base)}" if note and base else "",
        f"{note}. Обнаружено: {decapitalize(base)}" if note and base else "",
    ]
    if base:
        for index in range(1, max(limit, 2) + 3):
            options.append(f"Дополнительный пример {index}: {decapitalize(base)}")

    cleaned: list[str] = []
    local_seen: set[str] = set()
    for option in options:
        value = normalize_linebreaks(option)
        key = dedupe_key(value)
        if value and key not in local_seen:
            local_seen.add(key)
            cleaned.append(value)
    return cleaned


def write_outputs(rows: list[GeneratedRow], output_dir: Path, mode: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    include_note = any(row.note for row in rows)
    written: list[Path] = []

    if mode in {"code", "both"}:
        path = output_dir / f"train_code_{timestamp}.xlsx"
        write_xlsx(path, rows, include_code=True, include_note=include_note)
        written.append(path)
    if mode in {"no_code", "both"}:
        path = output_dir / f"train_no_code_{timestamp}.xlsx"
        write_xlsx(path, rows, include_code=False, include_note=include_note)
        written.append(path)
    return written


def write_xlsx(path: Path, rows: list[GeneratedRow], include_code: bool, include_note: bool) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Data"
    headers = []
    if include_code:
        headers.append("category")
    headers.append("describing")
    if include_note:
        headers.append("note")
    ws.append(headers)

    for row in rows:
        values = []
        if include_code:
            values.append(row.category)
        values.append(row.describing)
        if include_note:
            values.append(row.note)
        ws.append(values)

    ws.freeze_panes = "A2"
    widths = {1: 18, 2: 110, 3: 40}
    for index in range(1, len(headers) + 1):
        ws.column_dimensions[chr(64 + index)].width = widths.get(index, 32)
    wb.save(path)


def select_ollama_model(provider: OllamaClient, requested: str) -> str:
    installed = provider.list_models()
    if requested:
        if requested not in installed:
            raise ProviderError(f"Requested Ollama model not installed: {requested}")
        return requested
    for name in DEFAULT_MODEL_PREFERENCE:
        if name in installed:
            return name
    if installed:
        return installed[0]
    raise ProviderError("No Ollama models found")


def load_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    env: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def parse_json_text(content: str) -> Any:
    text = THINK_BLOCK_RE.sub("", content).strip()
    if not text:
        raise ProviderError("Empty provider response")
    fenced = JSON_BLOCK_RE.search(text)
    if fenced:
        text = fenced.group(1)
    elif text.startswith("[") and text.endswith("]"):
        pass
    else:
        start = [index for index in (text.find("["), text.find("{")) if index >= 0]
        if not start:
            raise ProviderError(f"No JSON found in response: {content[:400]}")
        idx = min(start)
        if text[idx] == "[":
            text = text[idx : text.rfind("]") + 1]
        else:
            text = text[idx : text.rfind("}") + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProviderError(f"Invalid JSON from provider: {content[:400]}") from exc


def api_chat_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value.endswith("/chat/completions"):
        return value
    if value.endswith("/v1"):
        return value + "/chat/completions"
    return value + "/v1/chat/completions"


def is_json_schema_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(token in text for token in ("response_format", "json_schema", "json schema", "unsupported", "unknown parameter"))


def compact_text(text: str, limit: int) -> str:
    value = " ".join(str(text).split())
    if not value:
        return value
    if len(value) <= limit:
        return value
    sentence = re.split(r"(?<=[.!?])\s+", value)[0].strip()
    if sentence and len(sentence) <= limit:
        return sentence
    cut = value[:limit].rsplit(" ", 1)[0].strip()
    return (cut or value[:limit]).rstrip(" ,")


def preview_text(text: str, limit: int = 180) -> str:
    value = normalize_linebreaks(text)
    if len(value) <= limit:
        return value
    cut = value[:limit].rsplit(" ", 1)[0].strip()
    return (cut or value[:limit]).rstrip(" ,") + "..."


def rephrase_with_source(example_text: str, target_text: str) -> str:
    if not example_text:
        return target_text
    if not target_text:
        return example_text
    prefix = " ".join(example_text.split()[:6])
    suffix = decapitalize(target_text)
    candidate = f"{prefix}. {suffix}" if prefix and suffix else target_text
    return candidate[:240].rstrip(" ,")


def normalize_linebreaks(text: str) -> str:
    return "\n".join(" ".join(part.split()) for part in str(text).replace("\r", "").splitlines() if part.strip()).strip()


def decapitalize(text: str) -> str:
    value = text.strip()
    if not value:
        return value
    return value[0].lower() + value[1:]


def dedupe_key(text: str) -> str:
    return sc.normalize_text(text)


def normalize_category(value: str) -> str:
    return value.strip()


def split_paths(values: list[str] | str) -> list[str]:
    if isinstance(values, str):
        values = [values]
    parts: list[str] = []
    for value in values:
        for item in re.split(r"[;,]", value):
            item = item.strip()
            if item:
                parts.append(item)
    return parts


def resolve_required_path(value: str | None, label: str) -> Path:
    if not value:
        raise CliError(f"Missing required path for {label}")
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise CliError(f"Path not found for {label}: {path}")
    return path


def resolve_optional_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise CliError(f"Optional path does not exist: {path}")
    return path


def resolve_optional_output_path(value: str | None) -> Path | None:
    if not value:
        return None
    return Path(value).expanduser().resolve()


def positive_int(cli_value: int | None, env_value: str | None, default: int) -> int:
    value = cli_value if cli_value is not None else int(env_value) if env_value else default
    if value < 0:
        raise CliError("Integer setting must be >= 0")
    return value


def optional_positive_int(cli_value: int | None, env_value: str | None) -> int | None:
    if cli_value is not None:
        return cli_value
    if env_value:
        value = int(env_value)
        if value <= 0:
            return None
        return value
    return None


def dedupe_paths(paths: list[Path]) -> list[Path]:
    seen = set()
    result = []
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result


def build_summary(rows: list[GeneratedRow]) -> dict[str, Any]:
    by_source = Counter(row.source for row in rows)
    by_category = Counter(row.category for row in rows)
    return {
        "sources": dict(sorted(by_source.items())),
        "unique_categories": len(by_category),
        "top_categories": [{"category": category, "count": count} for category, count in by_category.most_common(10)],
    }


def write_report_json(path: Path, rows: list[GeneratedRow], written: list[Path], config: Config, selected_model: str, blocked_count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "provider": config.provider,
        "model": selected_model or None,
        "classificator": str(config.classificator),
        "examples": [str(item) for item in config.examples],
        "blocked_files": [str(item) for item in config.block_files],
        "blocked_descriptions": blocked_count,
        "rows_per_code": config.rows_per_code,
        "rows_total": len(rows),
        "saved_files": [str(item) for item in written],
        "summary": build_summary(rows),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def print_summary(rows: list[GeneratedRow]) -> None:
    summary = build_summary(rows)
    print("Summary:")
    for source, count in summary["sources"].items():
        print(f"  {source}: {count}")
    print(f"  unique categories: {summary['unique_categories']}")
    top_categories = [(item['category'], item['count']) for item in summary["top_categories"]]
    print(f"  top categories: {top_categories}")


if __name__ == "__main__":
    raise SystemExit(main())
