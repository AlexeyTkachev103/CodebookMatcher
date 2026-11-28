#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import suggest_codes as sc

JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\[{].*[\]}])\s*```", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
CODE_PREFIX_RE = re.compile(r"^[A-Za-zА-Яа-я]+")
CODE_HEADER_HINTS = ("код", "code", "category", "classifier")
DESCRIPTION_HEADER_HINTS = ("описан", "description", "desc", "text", "remark", "comment", "problem", "issue")


class CliError(Exception):
    pass


class ModelError(Exception):
    pass


@dataclass
class SupportCandidate:
    code: str
    score: float
    source: str
    rank: int
    text: str
    group: str
    matched_keywords: list[str]


@dataclass
class GroupCard:
    group_id: str
    group_name: str
    code_count: int
    keywords: list[str]
    sample_codes: list[str]
    sample_texts: list[str]


@dataclass
class FinalPick:
    code: str | None
    confidence: float
    reason: str
    source: str
    changed: bool
    route_groups: list[str]
    fallback_used: bool


@dataclass
class CodeSummary:
    code: str
    short_text: str
    keywords: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Main LLM classificator using current classificator plus optional suggest_codes support")
    parser.add_argument("--input", required=True, help="Input XLSX file")
    parser.add_argument("--classificator", required=True, help="Classificator XLSX file")
    parser.add_argument("--suggest", help="Optional JSON from suggest_codes.py")
    parser.add_argument("--training-xlsx", action="append", help="Optional labeled training XLSX. Can be passed multiple times")
    parser.add_argument("--output", help="Output JSON. Default: <input_stem>_ollama.json")
    parser.add_argument("--provider", choices=("ollama", "api"), default="ollama", help="Main LLM provider")
    parser.add_argument("--change-verify-provider", choices=("ollama", "api"), help="Provider for baseline-vs-change verification. Default: same as --provider")
    parser.add_argument("--model", default="qwen3.5:latest", help="Main model name")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434", help="Ollama base URL")
    parser.add_argument("--api-base-url", default="https://api.openai.com", help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Environment variable name with API key")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--timeout", type=int, default=240, help="HTTP timeout in seconds")
    parser.add_argument("--summary-batch", type=int, default=24, help="Codes per classificator-summary call")
    parser.add_argument("--scan-chunk-size", type=int, default=36, help="Codes per broad-scan chunk")
    parser.add_argument("--scan-top-per-chunk", type=int, default=2, help="Codes picked from each broad-scan chunk")
    parser.add_argument("--route-batch", type=int, default=8, help="Rows per category-routing call")
    parser.add_argument("--select-batch", type=int, default=6, help="Rows per final-selection call")
    parser.add_argument("--verify-batch", type=int, default=8, help="Rows per verifier call")
    parser.add_argument("--support-top-n", type=int, default=12, help="How many support candidates to keep")
    parser.add_argument("--candidate-limit", type=int, default=18, help="How many final candidates to send to LLM")
    parser.add_argument("--route-top-groups", type=int, default=3, help="How many groups router should return")
    parser.add_argument("--verify-threshold", type=float, default=0.68, help="Verify rows below this final confidence")
    parser.add_argument("--change-verify-model", default="qwen3.5:latest", help="Secondary model for baseline-vs-change confirmation")
    parser.add_argument("--clarity-threshold", type=float, default=0.82, help="Clear-code confidence threshold")
    parser.add_argument("--skip-strong-support", action="store_true", help="Autokeep extremely strong support rows")
    parser.add_argument("--skip-support-score", type=float, default=0.65, help="Skip if baseline score >= this")
    parser.add_argument("--skip-support-gap", type=float, default=0.03, help="Skip if baseline gap >= this")
    parser.add_argument("--limit", type=int, help="Process only first N rows")
    parser.add_argument("--cache", help="JSONL cache path")
    parser.add_argument("--eval-xlsx", help="Optional labeled XLSX for evaluation")
    parser.add_argument("--eval-sheet", help="Evaluation sheet name")
    parser.add_argument("--eval-code-column", help="Evaluation code column")
    parser.add_argument("--verbose", action="store_true", help="Verbose progress")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    classificator_path = Path(args.classificator).expanduser().resolve()
    suggest_path = Path(args.suggest).expanduser().resolve() if args.suggest else None
    output_path = Path(args.output).expanduser().resolve() if args.output else input_path.with_name(f"{input_path.stem}_ollama.json")
    cache_path = Path(args.cache).expanduser().resolve() if args.cache else output_path.with_suffix(".cache.jsonl")

    try:
        input_sheet, input_headers, input_rows = sc.read_sheet(input_path, None)
        input_column = sc.choose_input_column(input_headers, input_rows, None)
        if args.limit:
            input_rows = input_rows[: args.limit]

        class_sheet, class_headers, class_rows = sc.read_sheet(classificator_path, None)
        class_columns = sc.choose_classificator_columns(class_headers, class_rows, None, None, None, None, None)
        entries = sc.build_classificator_entries(class_rows, class_columns)
        if not entries:
            raise CliError("No valid classificator rows found")
        idf = sc.build_idf(entries)
        sc.apply_weights(entries, idf)
        shared_cache = load_cache(cache_path)
        client = build_client(
            provider=args.provider,
            model=args.model,
            ollama_base_url=args.base_url,
            api_base_url=args.api_base_url,
            api_key_env=args.api_key_env,
            timeout=args.timeout,
            temperature=args.temperature,
            cache=shared_cache,
            cache_path=cache_path,
        )
        change_verify_client = build_client(
            provider=args.change_verify_provider or args.provider,
            model=args.change_verify_model or args.model,
            ollama_base_url=args.base_url,
            api_base_url=args.api_base_url,
            api_key_env=args.api_key_env,
            timeout=args.timeout,
            temperature=0.0,
            cache=shared_cache,
            cache_path=cache_path,
        )
        code_summary_by_code = summarize_code_cards(entries, client, args.summary_batch, args.verbose)
        group_cards, code_to_group, group_to_codes, group_name_by_id = build_group_cards(entries, code_summary_by_code)

        external_support = load_support_json(suggest_path) if suggest_path else {}
        training_memory = load_training_memory([Path(path).expanduser().resolve() for path in (args.training_xlsx or [])], {entry.code for entry in entries}, code_to_group)
        route_top_groups = max(1, min(args.route_top_groups, len(group_cards)))

        prepared_rows = prepare_rows(
            input_rows=input_rows,
            input_column=input_column,
            entries=entries,
            idf=idf,
            external_support=external_support,
            training_memory=training_memory,
            code_to_group=code_to_group,
            support_top_n=args.support_top_n,
        )

        if args.verbose:
            print(f"Prepared rows: {len(prepared_rows)}")

        scanned_rows, kept_rows = broad_scan_rows(
            rows=prepared_rows,
            entries=entries,
            code_summary_by_code=code_summary_by_code,
            code_to_group=code_to_group,
            group_name_by_id=group_name_by_id,
            client=client,
            chunk_size=args.scan_chunk_size,
            top_per_chunk=args.scan_top_per_chunk,
            skip_strong_support=args.skip_strong_support,
            skip_support_score=args.skip_support_score,
            skip_support_gap=args.skip_support_gap,
            verbose=args.verbose,
        )

        selected_rows = select_final_codes(
            rows=scanned_rows,
            client=client,
            select_batch=args.select_batch,
            candidate_limit=args.candidate_limit,
            group_name_by_id=group_name_by_id,
            code_summary_by_code=code_summary_by_code,
            verbose=args.verbose,
        )

        verified_rows = verify_weak_rows(
            rows=selected_rows,
            client=client,
            verify_batch=args.verify_batch,
            verify_threshold=args.verify_threshold,
            verbose=args.verbose,
        )
        confirmed_rows = confirm_changed_rows(
            rows=verified_rows,
            client=change_verify_client,
            verbose=args.verbose,
        )

        final_rows = finalize_rows(
            rows=kept_rows + confirmed_rows,
            clarity_threshold=args.clarity_threshold,
        )
        final_rows.sort(key=lambda item: item["input_excel_row"])

        result: dict[str, Any] = {
            "input_file": str(input_path),
            "input_sheet": input_sheet,
            "input_column": input_column,
            "classificator_file": str(classificator_path),
            "classificator_sheet": class_sheet,
            "classificator_columns": class_columns,
            "suggest_file": str(suggest_path) if suggest_path else None,
            "training_xlsx": [str(Path(path).expanduser().resolve()) for path in (args.training_xlsx or [])],
            "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "provider": args.provider,
            "change_verify_provider": args.change_verify_provider or args.provider,
            "model": args.model,
            "change_verify_model": args.change_verify_model or args.model,
            "base_url": args.base_url,
            "api_base_url": args.api_base_url,
            "rows_total": len(final_rows),
            "saved_to": str(output_path),
            "summary": build_summary(final_rows),
            "rows": final_rows,
        }

        if args.eval_xlsx:
            truth_rows = load_truth_rows(Path(args.eval_xlsx).expanduser().resolve(), args.eval_sheet, args.eval_code_column)
            if args.limit:
                truth_rows = truth_rows[: len(final_rows)]
            result["evaluation"] = evaluate(final_rows, truth_rows)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"Saved JSON: {output_path}")
        print(f"Rows: {len(final_rows)}")
        print_summary(result["summary"])
        if "evaluation" in result:
            print_evaluation(result["evaluation"])
        return 0
    except (CliError, ModelError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


class OllamaClient:
    def __init__(self, model: str, base_url: str, timeout: int, temperature: float, cache: dict[str, Any], cache_path: Path) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.cache = cache
        self.cache_path = cache_path

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        cache_key = hashlib.sha256(("ollama\n" + self.model + "\n" + system + "\n" + user + "\n" + json.dumps(schema, ensure_ascii=False, sort_keys=True)).encode("utf-8")).hexdigest()
        if cache_key in self.cache:
            return self.cache[cache_key]

        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "format": schema,
            "options": {
                "temperature": self.temperature,
                "num_predict": 2000,
            },
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        content = self._post_json("/api/chat", payload)
        parsed = parse_model_json(content)
        self.cache[cache_key] = parsed
        append_cache(self.cache_path, cache_key, parsed)
        return parsed

    def _post_json(self, path: str, payload: dict[str, Any]) -> str:
        url = f"{self.base_url}{path}"
        request = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise ModelError(f"Ollama HTTP error {exc.code}: {body[:500]}") from exc
        except URLError as exc:
            raise ModelError(f"Cannot connect to Ollama: {exc}") from exc

        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ModelError(f"Invalid Ollama response: {body[:500]}") from exc

        if isinstance(payload.get("message"), dict):
            return str(payload["message"].get("content", ""))
        if "response" in payload:
            return str(payload.get("response", ""))
        raise ModelError(f"Unexpected Ollama payload: {body[:500]}")


class ApiClient:
    def __init__(self, model: str, base_url: str, api_key_env: str, timeout: int, temperature: float, cache: dict[str, Any], cache_path: Path) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env.strip()
        self.api_key = (os.environ.get(self.api_key_env, "") if self.api_key_env else "").strip()
        self.timeout = timeout
        self.temperature = temperature
        self.cache = cache
        self.cache_path = cache_path

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> Any:
        cache_key = hashlib.sha256(("api\n" + self.base_url + "\n" + self.model + "\n" + system + "\n" + user + "\n" + json.dumps(schema, ensure_ascii=False, sort_keys=True)).encode("utf-8")).hexdigest()
        if cache_key in self.cache:
            return self.cache[cache_key]

        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "classifier_response",
                    "schema": schema,
                },
            },
        }
        try:
            content = self._post_json(payload)
        except ModelError as exc:
            if not is_json_schema_error(exc):
                raise
            fallback_payload = {
                "model": self.model,
                "temperature": self.temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            content = self._post_json(fallback_payload)

        parsed = parse_model_json(content)
        self.cache[cache_key] = parsed
        append_cache(self.cache_path, cache_key, parsed)
        return parsed

    def _post_json(self, payload: dict[str, Any]) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(api_chat_url(self.base_url), data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise ModelError(f"API HTTP error {exc.code}: {body[:500]}") from exc
        except URLError as exc:
            raise ModelError(f"Cannot connect to API provider: {exc}") from exc

        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ModelError(f"Invalid API response: {body[:500]}") from exc

        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ModelError(f"Unexpected API payload: {body[:500]}")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            raise ModelError(f"Unexpected API payload: {body[:500]}")
        content = message.get("content", "")
        if isinstance(content, list):
            return "".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in content)
        if content:
            return str(content)
        refusal = str(message.get("refusal", "")).strip()
        if refusal:
            raise ModelError(f"API model refusal: {refusal[:300]}")
        raise ModelError(f"Unexpected API payload: {body[:500]}")


def build_client(
    provider: str,
    model: str,
    ollama_base_url: str,
    api_base_url: str,
    api_key_env: str,
    timeout: int,
    temperature: float,
    cache: dict[str, Any],
    cache_path: Path,
) -> Any:
    if provider == "api":
        return ApiClient(model=model, base_url=api_base_url, api_key_env=api_key_env, timeout=timeout, temperature=temperature, cache=cache, cache_path=cache_path)
    return OllamaClient(model=model, base_url=ollama_base_url, timeout=timeout, temperature=temperature, cache=cache, cache_path=cache_path)


def prepare_rows(
    input_rows: list[dict[str, object]],
    input_column: str,
    entries: list[sc.ClassificatorEntry],
    idf: dict[str, float],
    external_support: dict[int, dict[str, Any]],
    training_memory: dict[str, Any] | None,
    code_to_group: dict[str, str],
    support_top_n: int,
) -> list[dict[str, Any]]:
    vocab = set(idf)
    prepared: list[dict[str, Any]] = []
    for row in input_rows:
        excel_row = int(row["__excel_row__"])
        description = sc.clean_cell(row.get(input_column))
        internal_ranked = build_internal_rankings(description, entries, idf, vocab, code_to_group, top_k=120)
        internal_support = internal_ranked[:support_top_n]
        external_row = external_support.get(excel_row)
        external_candidates = build_external_support(external_row, code_to_group, max(support_top_n, 20))
        memory_candidates = build_training_support(description, training_memory, code_to_group, max(support_top_n, 20)) if training_memory else []
        merged_support = merge_support(internal_support, external_candidates, memory_candidates)
        exact_memory = next((cand for cand in memory_candidates if cand.source == "training_exact" and cand.score >= 1.0), None)
        if exact_memory:
            baseline = exact_memory
            baseline_gap = 1.0
            baseline_source = "training_exact"
        elif external_candidates:
            baseline = external_candidates[0]
            baseline_gap = round((external_candidates[0].score - external_candidates[1].score), 3) if len(external_candidates) > 1 else round(external_candidates[0].score, 3)
            baseline_source = "suggest_json"
        else:
            baseline = merged_support[0] if merged_support else None
            baseline_gap = round((merged_support[0].score - merged_support[1].score), 3) if len(merged_support) > 1 else round((baseline.score if baseline else 0.0), 3)
            baseline_source = "merged"
        prepared.append(
            {
                "input_excel_row": excel_row,
                "description": description,
                "internal_ranked": internal_ranked,
                "internal_support": internal_support,
                "external_support": external_candidates,
                "training_support": memory_candidates,
                "support_candidates": merged_support,
                "baseline_code": baseline.code if baseline else None,
                "baseline_score": round(baseline.score, 3) if baseline else 0.0,
                "baseline_gap": baseline_gap,
                "baseline_source": baseline_source,
                "route_groups": [],
            }
        )
    return prepared


def build_internal_rankings(
    description: str,
    entries: list[sc.ClassificatorEntry],
    idf: dict[str, float],
    vocab: set[str],
    code_to_group: dict[str, str],
    top_k: int,
) -> list[SupportCandidate]:
    if not description.strip():
        return []
    features = sc.extract_features(description)
    if not features.stem_set:
        return []
    input_weight_sum = sum(idf.get(stem, 1.0) for stem in features.stem_set if stem in vocab) or float(len(features.stem_set)) or 1.0
    core_input_weight_sum = sum(idf.get(stem, 1.0) for stem in features.core_stem_set if stem in vocab) or input_weight_sum
    ranked: list[SupportCandidate] = []
    for entry in entries:
        suggestion = sc.compare_features(features, input_weight_sum, core_input_weight_sum, entry, idf)
        ranked.append(
            SupportCandidate(
                code=entry.code,
                score=round(float(suggestion.score), 3),
                source="internal",
                rank=999,
                text=entry.text,
                group=code_to_group.get(entry.code, ""),
                matched_keywords=list(suggestion.matched_keywords),
            )
        )
    ranked.sort(key=lambda item: (-item.score, item.code))
    limited = ranked[:top_k]
    for rank, item in enumerate(limited, start=1):
        item.rank = rank
    return limited


def load_training_memory(paths: list[Path], valid_codes: set[str], code_to_group: dict[str, str]) -> dict[str, Any] | None:
    if not paths:
        return None
    entries: list[sc.ClassificatorEntry] = []
    exact_map: dict[str, set[str]] = defaultdict(set)
    seen_pairs: set[tuple[str, str]] = set()
    excel_row = 1
    for path in paths:
        if not path.exists():
            continue
        _, headers, rows = sc.read_sheet(path, None)
        code_column = detect_header(headers, CODE_HEADER_HINTS)
        text_column = sc.choose_input_column(headers, rows, None)
        if not code_column or not text_column:
            continue
        for row in rows:
            code = sc.clean_cell(row.get(code_column))
            description = sc.clean_cell(row.get(text_column))
            if not code or not description or code not in valid_codes:
                continue
            pair = (code, description)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            entries.append(
                sc.ClassificatorEntry(
                    excel_row=excel_row,
                    code=code,
                    text=description,
                    note="training_memory",
                    features=sc.extract_features(description),
                )
            )
            exact_map[sc.normalize_text(description)].add(code)
            excel_row += 1
    if not entries:
        return None
    idf = sc.build_idf(entries)
    sc.apply_weights(entries, idf)
    return {
        "entries": entries,
        "idf": idf,
        "vocab": set(idf),
        "exact_map": exact_map,
    }


def build_training_support(description: str, memory: dict[str, Any] | None, code_to_group: dict[str, str], limit: int) -> list[SupportCandidate]:
    if not memory or not description.strip():
        return []
    normalized = sc.normalize_text(description)
    results: list[SupportCandidate] = []
    exact_codes = sorted(memory["exact_map"].get(normalized, set()))
    for rank, code in enumerate(exact_codes, start=1):
        example = next((entry for entry in memory["entries"] if entry.code == code and sc.normalize_text(entry.text) == normalized), None)
        results.append(
            SupportCandidate(
                code=code,
                score=1.0,
                source="training_exact",
                rank=rank,
                text=example.text if example else description,
                group=code_to_group.get(code, ""),
                matched_keywords=[],
            )
        )
    features = sc.extract_features(description)
    suggestions = sc.suggest_for_text(features, memory["entries"], memory["idf"], memory["vocab"], top_n=max(limit * 6, 60), min_score=0.0)
    aggregated: dict[str, SupportCandidate] = {}
    for suggestion in suggestions:
        code = suggestion.entry.code
        current = aggregated.get(code)
        score = round(float(suggestion.score), 3)
        candidate = SupportCandidate(
            code=code,
            score=score,
            source="training_memory",
            rank=999,
            text=suggestion.entry.text,
            group=code_to_group.get(code, ""),
            matched_keywords=list(suggestion.matched_keywords),
        )
        if current is None or candidate.score > current.score:
            aggregated[code] = candidate
    ranked = sorted(aggregated.values(), key=lambda item: (-item.score, item.code))
    for rank, item in enumerate(ranked, start=1):
        item.rank = rank
    existing_codes = {item.code for item in results}
    results.extend([item for item in ranked if item.code not in existing_codes][:limit])
    return results[: max(limit, len(exact_codes))]


def build_external_support(external_row: dict[str, Any] | None, code_to_group: dict[str, str], limit: int) -> list[SupportCandidate]:
    if not external_row:
        return []
    items = list(external_row.get("top_suggestions", []))[:limit]
    results: list[SupportCandidate] = []
    for rank, item in enumerate(items, start=1):
        code = str(item.get("code", "")).strip()
        if not code:
            continue
        results.append(
            SupportCandidate(
                code=code,
                score=round(float(item.get("score", 0.0)), 3),
                source="suggest_json",
                rank=rank,
                text=str(item.get("classificator_text", "")),
                group=code_to_group.get(code, ""),
                matched_keywords=[str(x) for x in item.get("matched_keywords", []) if str(x).strip()],
            )
        )
    return results


def merge_support(*candidate_lists: list[SupportCandidate]) -> list[SupportCandidate]:
    merged: dict[str, dict[str, Any]] = {}
    for candidate_list in candidate_lists:
        for candidate in candidate_list:
            bucket = merged.setdefault(
                candidate.code,
                {
                    "code": candidate.code,
                    "score": 0.0,
                    "text": candidate.text,
                    "group": candidate.group,
                    "matched_keywords": [],
                    "sources": {},
                },
            )
            bucket["text"] = bucket["text"] or candidate.text
            bucket["group"] = bucket["group"] or candidate.group
            bucket["matched_keywords"] = sorted(set(bucket["matched_keywords"]) | set(candidate.matched_keywords))
            bucket["sources"][candidate.source] = {"score": candidate.score, "rank": candidate.rank}

    results: list[SupportCandidate] = []
    for code, bucket in merged.items():
        int_score = bucket["sources"].get("internal", {}).get("score", 0.0)
        ext_score = bucket["sources"].get("suggest_json", {}).get("score", 0.0)
        mem_score = bucket["sources"].get("training_memory", {}).get("score", 0.0)
        exact_score = bucket["sources"].get("training_exact", {}).get("score", 0.0)
        int_rank = bucket["sources"].get("internal", {}).get("rank", 999)
        ext_rank = bucket["sources"].get("suggest_json", {}).get("rank", 999)
        mem_rank = bucket["sources"].get("training_memory", {}).get("rank", 999)
        if exact_score >= 1.0:
            combined = 1.0
        else:
            combined = 0.25 * int_score + 0.20 * ext_score + 0.55 * mem_score
            combined += max(0.0, 0.04 - 0.003 * min(int_rank, 10)) if int_rank < 999 else 0.0
            combined += max(0.0, 0.03 - 0.002 * min(ext_rank, 10)) if ext_rank < 999 else 0.0
            combined += max(0.0, 0.06 - 0.003 * min(mem_rank, 10)) if mem_rank < 999 else 0.0
        results.append(
            SupportCandidate(
                code=code,
                score=round(min(combined, 1.0), 3),
                source="merged",
                rank=999,
                text=bucket["text"],
                group=bucket["group"],
                matched_keywords=bucket["matched_keywords"],
            )
        )
    results.sort(key=lambda item: (-item.score, item.code))
    for rank, item in enumerate(results, start=1):
        item.rank = rank
    return results


def broad_scan_rows(
    rows: list[dict[str, Any]],
    entries: list[sc.ClassificatorEntry],
    code_summary_by_code: dict[str, CodeSummary],
    code_to_group: dict[str, str],
    group_name_by_id: dict[str, str],
    client: OllamaClient,
    chunk_size: int,
    top_per_chunk: int,
    skip_strong_support: bool,
    skip_support_score: float,
    skip_support_gap: float,
    verbose: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    chunks = [entries[index : index + chunk_size] for index in range(0, len(entries), chunk_size)]
    scanned_rows: list[dict[str, Any]] = []
    kept_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if verbose:
            print(f"Broad scan row {index}/{len(rows)}")
        if should_skip_row(row, skip_strong_support, skip_support_score, skip_support_gap):
            kept_rows.append(
                {
                    **row,
                    "broad_scan": [],
                    "route_groups": [cand.group for cand in row["support_candidates"][:2] if cand.group],
                    "final_pick": FinalPick(
                        code=row["baseline_code"],
                        confidence=stage1_confidence(row["baseline_score"], row["baseline_gap"]),
                        reason="Strong support baseline kept",
                        source="support_skip",
                        changed=False,
                        route_groups=[cand.group for cand in row["support_candidates"][:2] if cand.group],
                        fallback_used=False,
                    ),
                }
            )
            continue

        broad_hits: dict[str, SupportCandidate] = {}
        for chunk in chunks:
            payload = {
                "description": row["description"],
                "codes": [
                    {
                        "code": entry.code,
                        "short_text": code_summary_by_code[entry.code].short_text if entry.code in code_summary_by_code else compact_text(entry.text),
                    }
                    for entry in chunk
                ],
                "top_per_chunk": top_per_chunk,
            }
            try:
                response = client.chat_json(scan_system_prompt(), scan_user_prompt(payload), scan_schema())
                items = normalize_items(response)
            except Exception:
                items = []
            valid_codes = {entry.code for entry in chunk}
            for item in items:
                code = str(item.get("code") or item.get("picked_code") or "").strip()
                if code not in valid_codes:
                    continue
                confidence = clamp_confidence(item.get("confidence"))
                entry = next(entry for entry in chunk if entry.code == code)
                candidate = broad_hits.get(code)
                calibrated = round(0.5 * confidence, 3)
                score = max(calibrated, candidate.score if candidate else 0.0)
                broad_hits[code] = SupportCandidate(
                    code=code,
                    score=score,
                    source="broad_scan",
                    rank=999,
                    text=entry.text,
                    group=code_to_group.get(code, ""),
                    matched_keywords=code_summary_by_code[code].keywords[:4] if code in code_summary_by_code else [],
                )
        broad_scan = sorted(broad_hits.values(), key=lambda item: (-item.score, item.code))
        for rank, item in enumerate(broad_scan, start=1):
            item.rank = rank
        route_groups = [cand.group for cand in broad_scan[:4] if cand.group]
        if not route_groups:
            route_groups = [cand.group for cand in row["support_candidates"][:3] if cand.group]
        scanned_rows.append({**row, "broad_scan": broad_scan, "route_groups": list(dict.fromkeys(route_groups))})
    return scanned_rows, kept_rows


def route_rows(
    rows: list[dict[str, Any]],
    group_cards: list[GroupCard],
    group_to_codes: dict[str, list[str]],
    group_name_by_id: dict[str, str],
    client: OllamaClient,
    route_batch: int,
    route_top_groups: int,
    skip_strong_support: bool,
    skip_support_score: float,
    skip_support_gap: float,
    verbose: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    routed_input: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    for row in rows:
        if should_skip_row(row, skip_strong_support, skip_support_score, skip_support_gap):
            kept.append(
                {
                    **row,
                    "route_groups": [cand.group for cand in row["support_candidates"][:2] if cand.group],
                    "final_pick": FinalPick(
                        code=row["baseline_code"],
                        confidence=stage1_confidence(row["baseline_score"], row["baseline_gap"]),
                        reason="Strong support baseline kept",
                        source="support_skip",
                        changed=False,
                        route_groups=[cand.group for cand in row["support_candidates"][:2] if cand.group],
                        fallback_used=False,
                    ),
                }
            )
        else:
            routed_input.append(row)

    batches = [routed_input[index : index + route_batch] for index in range(0, len(routed_input), route_batch)]
    routed_rows: list[dict[str, Any]] = []
    group_card_payload = [
        {
            "group_id": card.group_id,
            "group_name": card.group_name,
            "code_count": card.code_count,
            "keywords": card.keywords,
            "sample_codes": card.sample_codes,
            "sample_texts": card.sample_texts,
        }
        for card in group_cards
    ]

    for batch_index, batch in enumerate(batches, start=1):
        if verbose:
            print(f"Route batch {batch_index}/{len(batches)} ({len(batch)} rows)")
        payload = {
            "route_top_groups": route_top_groups,
            "groups": group_card_payload,
            "rows": [
                {
                    "input_excel_row": row["input_excel_row"],
                    "description": row["description"],
                    "support_hints": [
                        {
                            "code": cand.code,
                            "group_id": cand.group,
                            "group_name": group_name_by_id.get(cand.group, cand.group),
                            "score": cand.score,
                            "matched_keywords": cand.matched_keywords[:4],
                        }
                        for cand in row["support_candidates"][:4]
                    ],
                }
                for row in batch
            ],
        }
        try:
            response = client.chat_json(route_system_prompt(), route_user_prompt(payload), route_schema())
            routed_rows.extend(apply_route_response(batch, response, group_to_codes))
        except Exception:
            routed_rows.extend(fallback_route(batch))
    return routed_rows, kept


def should_skip_row(row: dict[str, Any], skip_strong_support: bool, score_threshold: float, gap_threshold: float) -> bool:
    if not skip_strong_support:
        return False
    if not row.get("baseline_code"):
        return False
    return row["baseline_score"] >= score_threshold and row["baseline_gap"] >= gap_threshold


def apply_route_response(batch: list[dict[str, Any]], response: Any, group_to_codes: dict[str, list[str]]) -> list[dict[str, Any]]:
    items = normalize_items(response)
    by_row = {int(item["input_excel_row"]): item for item in items if str(item.get("input_excel_row", "")).strip()}
    routed: list[dict[str, Any]] = []
    for row in batch:
        item = by_row.get(row["input_excel_row"])
        groups = []
        if item:
            raw_groups = item.get("group_ids") or item.get("groups") or []
            if isinstance(raw_groups, list):
                groups = [str(group).strip() for group in raw_groups if str(group).strip() in group_to_codes]
        if not groups:
            groups = [cand.group for cand in row["support_candidates"][:3] if cand.group]
        routed.append({**row, "route_groups": list(dict.fromkeys(groups))})
    return routed


def fallback_route(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    routed = []
    for row in batch:
        groups = [cand.group for cand in row["support_candidates"][:3] if cand.group]
        routed.append({**row, "route_groups": list(dict.fromkeys(groups))})
    return routed


def select_final_codes(
    rows: list[dict[str, Any]],
    client: OllamaClient,
    select_batch: int,
    candidate_limit: int,
    group_name_by_id: dict[str, str],
    code_summary_by_code: dict[str, CodeSummary],
    verbose: bool,
) -> list[dict[str, Any]]:
    prepared = [build_candidate_pool(row, candidate_limit, group_name_by_id, code_summary_by_code) for row in rows]
    batches = [prepared[index : index + select_batch] for index in range(0, len(prepared), select_batch)]
    selected: list[dict[str, Any]] = []
    for batch_index, batch in enumerate(batches, start=1):
        if verbose:
            print(f"Select batch {batch_index}/{len(batches)} ({len(batch)} rows)")
        payload = {
            "rows": [
                {
                    "input_excel_row": row["input_excel_row"],
                    "description": row["description"],
                    "candidates": [
                        {
                            "code": cand["code"],
                            "short_text": cand["short_text"],
                        }
                        for cand in row["candidate_pool"]
                    ],
                }
                for row in batch
            ]
        }
        try:
            response = client.chat_json(select_system_prompt(), select_user_prompt(payload), select_schema())
            selected.extend(apply_select_response(batch, response))
        except Exception:
            selected.extend(fallback_select(batch))
    return selected


def build_candidate_pool(row: dict[str, Any], candidate_limit: int, group_name_by_id: dict[str, str], code_summary_by_code: dict[str, CodeSummary]) -> dict[str, Any]:
    merged: dict[str, dict[str, Any]] = {}

    def add_candidate(code: str, group: str, score: float, text: str, source_boost: float = 0.0, keywords: list[str] | None = None) -> None:
        summary = code_summary_by_code.get(code)
        bucket = merged.setdefault(
            code,
            {
                "code": code,
                "group_id": group,
                "group_name": group_name_by_id.get(group, group),
                "score": 0.0,
                "short_text": summary.short_text if summary else compact_text(text),
                "keywords": list(summary.keywords) if summary else [],
            },
        )
        bucket["score"] = max(bucket["score"], round(min(score + source_boost, 1.0), 3))
        if keywords:
            bucket["keywords"] = sorted(set(bucket["keywords"]) | set(keywords))
        if text and not bucket["short_text"]:
            bucket["short_text"] = compact_text(text)

    for candidate in row["support_candidates"][:8]:
        add_candidate(candidate.code, candidate.group, candidate.score, candidate.text, source_boost=0.1, keywords=candidate.matched_keywords)

    for candidate in row.get("broad_scan", [])[:40]:
        add_candidate(candidate.code, candidate.group, candidate.score, candidate.text, source_boost=0.0, keywords=candidate.matched_keywords)

    candidate_pool = sorted(merged.values(), key=lambda item: (-item["score"], item["code"]))[:candidate_limit]
    return {**row, "candidate_pool": candidate_pool}


def apply_select_response(batch: list[dict[str, Any]], response: Any) -> list[dict[str, Any]]:
    items = normalize_items(response)
    by_row = {int(item["input_excel_row"]): item for item in items if str(item.get("input_excel_row", "")).strip()}
    selected: list[dict[str, Any]] = []
    for row in batch:
        item = by_row.get(row["input_excel_row"])
        valid_codes = {cand["code"] for cand in row["candidate_pool"]}
        picked = str((item or {}).get("picked_code") or (item or {}).get("code") or "").strip()
        confidence = clamp_confidence((item or {}).get("confidence"))
        reason = str((item or {}).get("reason", "")).strip()[:300]
        if picked not in valid_codes:
            picked = row["baseline_code"]
            confidence = stage1_confidence(row["baseline_score"], row["baseline_gap"])
            reason = "Fallback to best merged support"
            fallback = True
            source = "fallback"
        else:
            fallback = False
            source = "llm"
        selected.append(
            {
                **row,
                "final_pick": FinalPick(
                    code=picked,
                    confidence=confidence,
                    reason=reason,
                    source=source,
                    changed=picked != row.get("baseline_code"),
                    route_groups=row.get("route_groups", []),
                    fallback_used=fallback,
                ),
            }
        )
    return selected


def fallback_select(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for row in batch:
        selected.append(
            {
                **row,
                "final_pick": FinalPick(
                    code=row.get("baseline_code"),
                    confidence=stage1_confidence(row["baseline_score"], row["baseline_gap"]),
                    reason="Fallback to best merged support",
                    source="fallback",
                    changed=False,
                    route_groups=row.get("route_groups", []),
                    fallback_used=True,
                ),
            }
        )
    return selected


def verify_weak_rows(rows: list[dict[str, Any]], client: OllamaClient, verify_batch: int, verify_threshold: float, verbose: bool) -> list[dict[str, Any]]:
    to_verify = []
    already_good = []
    for row in rows:
        if row["final_pick"].confidence < verify_threshold and len(row["candidate_pool"]) >= 3:
            to_verify.append(row)
        else:
            already_good.append(row)

    if not to_verify:
        return rows

    batches = [to_verify[index : index + verify_batch] for index in range(0, len(to_verify), verify_batch)]
    verified: list[dict[str, Any]] = []
    for batch_index, batch in enumerate(batches, start=1):
        if verbose:
            print(f"Verify batch {batch_index}/{len(batches)} ({len(batch)} rows)")
        payload = {
            "rows": [
                {
                    "input_excel_row": row["input_excel_row"],
                    "description": row["description"],
                    "current_pick": row["final_pick"].code,
                    "alternatives": [
                        {
                            "code": cand["code"],
                            "short_text": cand["short_text"],
                        }
                        for cand in row["candidate_pool"][:3]
                    ],
                }
                for row in batch
            ]
        }
        try:
            response = client.chat_json(verify_system_prompt(), verify_user_prompt(payload), verify_schema())
            verified.extend(apply_verify_response(batch, response))
        except Exception:
            verified.extend(batch)
    return already_good + verified


def apply_verify_response(batch: list[dict[str, Any]], response: Any) -> list[dict[str, Any]]:
    items = normalize_items(response)
    by_row = {int(item["input_excel_row"]): item for item in items if str(item.get("input_excel_row", "")).strip()}
    verified: list[dict[str, Any]] = []
    for row in batch:
        item = by_row.get(row["input_excel_row"])
        valid_codes = {cand["code"] for cand in row["candidate_pool"][:3]}
        picked = str((item or {}).get("picked_code") or (item or {}).get("code") or "").strip()
        if picked in valid_codes:
            confidence = clamp_confidence((item or {}).get("confidence"))
            reason = str((item or {}).get("reason", "")).strip()[:300]
            row["final_pick"] = FinalPick(
                code=picked,
                confidence=max(row["final_pick"].confidence, confidence),
                reason=reason or row["final_pick"].reason,
                source="llm_verified",
                changed=picked != row.get("baseline_code"),
                route_groups=row.get("route_groups", []),
                fallback_used=row["final_pick"].fallback_used,
            )
        verified.append(row)
    return verified


def confirm_changed_rows(rows: list[dict[str, Any]], client: OllamaClient, verbose: bool) -> list[dict[str, Any]]:
    changed_rows = [row for row in rows if row.get("final_pick") and row["final_pick"].changed and row.get("baseline_code") and row["final_pick"].code]
    unchanged_rows = [row for row in rows if not (row.get("final_pick") and row["final_pick"].changed and row.get("baseline_code") and row["final_pick"].code)]
    confirmed: list[dict[str, Any]] = []
    for index, row in enumerate(changed_rows, start=1):
        if verbose:
            print(f"Change verify {index}/{len(changed_rows)}")
        baseline_code = row["baseline_code"]
        final_code = row["final_pick"].code
        payload = {
            "input_excel_row": row["input_excel_row"],
            "description": row["description"],
            "candidate_a": {
                "code": baseline_code,
                "text": find_code_text(row, baseline_code),
            },
            "candidate_b": {
                "code": final_code,
                "text": find_code_text(row, final_code),
            },
        }
        try:
            response = client.chat_json(confirm_change_system_prompt(), confirm_change_user_prompt(payload), confirm_change_schema())
            picked = str((response or {}).get("picked_code") or (response or {}).get("code") or "").strip() if isinstance(response, dict) else ""
            if picked == final_code:
                row["final_pick"] = FinalPick(
                    code=final_code,
                    confidence=max(row["final_pick"].confidence, clamp_confidence((response or {}).get("confidence"))),
                    reason=str((response or {}).get("reason") or row["final_pick"].reason).strip()[:300],
                    source="llm_change_confirmed",
                    changed=True,
                    route_groups=row.get("route_groups", []),
                    fallback_used=row["final_pick"].fallback_used,
                )
            elif picked == baseline_code:
                row["final_pick"] = FinalPick(
                    code=baseline_code,
                    confidence=max(stage1_confidence(row["baseline_score"], row["baseline_gap"]), clamp_confidence((response or {}).get("confidence"))),
                    reason=str((response or {}).get("reason") or "Change rejected, baseline kept").strip()[:300],
                    source="llm_change_rejected",
                    changed=False,
                    route_groups=row.get("route_groups", []),
                    fallback_used=row["final_pick"].fallback_used,
                )
        except Exception:
            pass
        confirmed.append(row)
    return unchanged_rows + confirmed


def find_code_text(row: dict[str, Any], code: str) -> str:
    for item in row.get("candidate_pool", []):
        if item.get("code") == code:
            return str(item.get("short_text", ""))
    for item in row.get("support_candidates", []):
        if item.code == code:
            return item.text
    return ""


def finalize_rows(rows: list[dict[str, Any]], clarity_threshold: float) -> list[dict[str, Any]]:
    final_rows: list[dict[str, Any]] = []
    for row in rows:
        pick: FinalPick = row["final_pick"]
        candidate_rank = next((index + 1 for index, cand in enumerate(row.get("candidate_pool", [])) if cand["code"] == pick.code), 99)
        support_rank = next((cand.rank for cand in row.get("support_candidates", []) if cand.code == pick.code), 99)
        confidence = final_confidence(row, pick, candidate_rank, support_rank)
        clarity = "clear" if pick.code and confidence >= clarity_threshold else ("empty" if not pick.code else "review")
        final_rows.append(
            {
                "input_excel_row": row["input_excel_row"],
                "description": row["description"],
                "baseline_code": row["baseline_code"],
                "baseline_score": row["baseline_score"],
                "baseline_gap": row["baseline_gap"],
                "route_groups": row.get("route_groups", []),
                "support_candidates": [
                    {
                        "code": cand.code,
                        "score": cand.score,
                        "source": cand.source,
                        "rank": cand.rank,
                        "group": cand.group,
                        "matched_keywords": cand.matched_keywords,
                        "classificator_text": cand.text,
                    }
                    for cand in row.get("support_candidates", [])[:12]
                ],
                "candidate_pool": row.get("candidate_pool", []),
                "llm_final_code": pick.code,
                "llm_reason": pick.reason,
                "llm_source": pick.source,
                "final_code": pick.code,
                "final_confidence": confidence,
                "clarity": clarity,
                "changed_from_baseline": pick.changed,
                "fallback_used": pick.fallback_used,
            }
        )
    return final_rows


def final_confidence(row: dict[str, Any], pick: FinalPick, candidate_rank: int, support_rank: int) -> float:
    conf = 0.45 * clamp_confidence(pick.confidence)
    conf += 0.30 * min(max(row.get("baseline_score", 0.0), 0.0), 1.0) if pick.code == row.get("baseline_code") else 0.0
    support_match = next((cand.score for cand in row.get("support_candidates", []) if cand.code == pick.code), 0.0)
    conf += 0.32 * min(max(support_match, 0.0), 1.0)
    if candidate_rank <= 3:
        conf += 0.08
    elif candidate_rank <= 6:
        conf += 0.03
    else:
        conf -= 0.04
    if support_rank <= 3:
        conf += 0.08
    elif support_rank <= 10:
        conf += 0.03
    elif support_rank == 99:
        conf -= 0.04
    if pick.source == "llm_verified":
        conf += 0.05
    if pick.fallback_used:
        conf -= 0.08
    return round(max(0.0, min(1.0, conf)), 3)


def summarize_code_cards(entries: list[sc.ClassificatorEntry], client: OllamaClient, batch_size: int, verbose: bool) -> dict[str, CodeSummary]:
    batches = [entries[index : index + batch_size] for index in range(0, len(entries), batch_size)]
    summaries: dict[str, CodeSummary] = {}
    for batch_index, batch in enumerate(batches, start=1):
        if verbose:
            print(f"Summary batch {batch_index}/{len(batches)} ({len(batch)} codes)")
        payload = {
            "codes": [
                {
                    "code": entry.code,
                    "group_name": entry.note,
                    "text": entry.text,
                }
                for entry in batch
            ]
        }
        try:
            response = client.chat_json(summary_system_prompt(), summary_user_prompt(payload), summary_schema())
            items = normalize_items(response)
            by_code = {str(item.get("code", "")).strip(): item for item in items}
        except Exception:
            by_code = {}
        for entry in batch:
            item = by_code.get(entry.code)
            short_text = compact_text(entry.text, 110)
            keywords = list(entry.features.stems[:6])
            if item:
                raw_text = str(item.get("short_text") or item.get("summary") or short_text).strip()
                raw_keywords = item.get("keywords") if isinstance(item.get("keywords"), list) else []
                short_text = raw_text[:110] if raw_text else short_text
                keywords = [str(token).strip() for token in raw_keywords if str(token).strip()][:6] or keywords
            summaries[entry.code] = CodeSummary(code=entry.code, short_text=short_text, keywords=keywords)
    return summaries


def build_group_cards(entries: list[sc.ClassificatorEntry], code_summary_by_code: dict[str, CodeSummary]) -> tuple[list[GroupCard], dict[str, str], dict[str, list[str]], dict[str, str]]:
    notes = [entry.note.strip() for entry in entries if entry.note.strip()]
    note_counts = Counter(notes)
    use_note = len(note_counts) >= 2 and sum(count for count in note_counts.values() if count > 1) >= max(10, len(entries) * 0.2)

    raw_groups: dict[str, list[sc.ClassificatorEntry]] = defaultdict(list)
    code_to_group: dict[str, str] = {}
    for entry in entries:
        if use_note and entry.note.strip():
            group_name = entry.note.strip()
        else:
            prefix_match = CODE_PREFIX_RE.match(entry.code)
            group_name = prefix_match.group(0) if prefix_match else entry.code[:1]
        raw_groups[group_name].append(entry)

    group_cards: list[GroupCard] = []
    group_to_codes: dict[str, list[str]] = {}
    all_group_docs = {}
    for group_name, group_entries in raw_groups.items():
        doc_tokens = []
        for entry in group_entries:
            summary = code_summary_by_code.get(entry.code)
            doc_tokens.extend(summary.keywords if summary else entry.features.stems)
        all_group_docs[group_name] = doc_tokens

    group_df: Counter[str] = Counter()
    for tokens in all_group_docs.values():
        for token in set(tokens):
            group_df[token] += 1
    total_groups = len(all_group_docs)

    for index, (group_name, group_entries) in enumerate(sorted(raw_groups.items(), key=lambda item: (-len(item[1]), item[0])), start=1):
        group_id = f"G{index:03d}"
        token_counts = Counter(all_group_docs[group_name])
        weighted = []
        for token, count in token_counts.items():
            idf = 1.0 + math.log((1 + total_groups) / (1 + group_df[token]))
            weighted.append((count * idf, token))
        weighted.sort(key=lambda item: (-item[0], item[1]))
        keywords = [token for _, token in weighted[:6]]
        sample_codes = [entry.code for entry in group_entries[:4]]
        sample_texts = [
            (code_summary_by_code[entry.code].short_text if entry.code in code_summary_by_code else compact_text(entry.text, 90))
            for entry in group_entries[:3]
        ]
        group_cards.append(
            GroupCard(
                group_id=group_id,
                group_name=group_name,
                code_count=len(group_entries),
                keywords=keywords,
                sample_codes=sample_codes,
                sample_texts=sample_texts,
            )
        )
        group_to_codes[group_id] = [entry.code for entry in group_entries]
        for entry in group_entries:
            code_to_group[entry.code] = group_id
    group_name_by_id = {card.group_id: card.group_name for card in group_cards}
    return group_cards, code_to_group, group_to_codes, group_name_by_id


def load_support_json(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        raise CliError(f"Suggest JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise CliError("Suggest JSON does not contain rows array")
    result = {}
    for row in rows:
        try:
            result[int(row["input_excel_row"])] = row
        except Exception:
            continue
    return result


def load_truth_rows(path: Path, sheet_name: str | None, forced_code_column: str | None) -> list[dict[str, Any]]:
    input_sheet, headers, rows = sc.read_sheet(path, sheet_name)
    _ = input_sheet
    code_column = forced_code_column or detect_header(headers, CODE_HEADER_HINTS)
    if not code_column:
        raise CliError("Could not detect evaluation code column")
    truth_rows = []
    for row in rows:
        truth_rows.append({"input_excel_row": int(row["__excel_row__"]), "code": sc.clean_cell(row.get(code_column))})
    return truth_rows


def detect_header(headers: list[str], hints: tuple[str, ...]) -> str | None:
    scored = []
    for header in headers:
        normalized = re.sub(r"[^A-Za-zА-Яа-я0-9]+", "", header.lower().replace("ё", "е"))
        score = sum(1 for hint in hints if hint in normalized)
        if score:
            scored.append((score, header))
    scored.sort(reverse=True)
    return scored[0][1] if scored else None


def evaluate(rows: list[dict[str, Any]], truth_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != len(truth_rows):
        raise CliError(f"Evaluation row count mismatch: result={len(rows)}, truth={len(truth_rows)}")
    baseline_correct = 0
    final_correct = 0
    clear_total = 0
    clear_correct = 0
    improved = 0
    worsened = 0
    for row, truth in zip(rows, truth_rows):
        true_code = truth["code"]
        baseline_ok = row.get("baseline_code") == true_code
        final_ok = row.get("final_code") == true_code
        if baseline_ok:
            baseline_correct += 1
        if final_ok:
            final_correct += 1
        if final_ok and not baseline_ok:
            improved += 1
        if baseline_ok and not final_ok:
            worsened += 1
        if row.get("clarity") == "clear":
            clear_total += 1
            if final_ok:
                clear_correct += 1
    total = len(rows) or 1
    return {
        "rows_total": total,
        "baseline_top1_percent": round(baseline_correct / total * 100, 2),
        "baseline_collisions_percent": round((total - baseline_correct) / total * 100, 2),
        "final_top1_percent": round(final_correct / total * 100, 2),
        "final_collisions_percent": round((total - final_correct) / total * 100, 2),
        "delta_top1_percent_points": round((final_correct - baseline_correct) / total * 100, 2),
        "improved_rows": improved,
        "improved_percent": round(improved / total * 100, 2),
        "worsened_rows": worsened,
        "worsened_percent": round(worsened / total * 100, 2),
        "clear_rows": clear_total,
        "clear_percent": round(clear_total / total * 100, 2),
        "clear_accuracy_percent": round(clear_correct / clear_total * 100, 2) if clear_total else None,
    }


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clarity = Counter(row.get("clarity", "review") for row in rows)
    source = Counter(row.get("llm_source", "unknown") for row in rows)
    changed = sum(1 for row in rows if row.get("changed_from_baseline"))
    fallback = sum(1 for row in rows if row.get("fallback_used"))
    total = len(rows) or 1
    return {
        "clear_rows": clarity.get("clear", 0),
        "clear_percent": round(clarity.get("clear", 0) / total * 100, 2),
        "review_rows": clarity.get("review", 0),
        "review_percent": round(clarity.get("review", 0) / total * 100, 2),
        "empty_rows": clarity.get("empty", 0),
        "empty_percent": round(clarity.get("empty", 0) / total * 100, 2),
        "changed_rows": changed,
        "changed_percent": round(changed / total * 100, 2),
        "fallback_rows": fallback,
        "fallback_percent": round(fallback / total * 100, 2),
        "source_counts": dict(source),
    }


def print_summary(summary: dict[str, Any]) -> None:
    print("Summary:")
    print(f"  clear_rows: {summary['clear_rows']} ({summary['clear_percent']}%)")
    print(f"  review_rows: {summary['review_rows']} ({summary['review_percent']}%)")
    print(f"  empty_rows: {summary['empty_rows']} ({summary['empty_percent']}%)")
    print(f"  changed_rows: {summary['changed_rows']} ({summary['changed_percent']}%)")
    print(f"  fallback_rows: {summary['fallback_rows']} ({summary['fallback_percent']}%)")


def print_evaluation(evaluation: dict[str, Any]) -> None:
    print("Evaluation:")
    print(f"  baseline_top1_percent: {evaluation['baseline_top1_percent']}%")
    print(f"  baseline_collisions_percent: {evaluation['baseline_collisions_percent']}%")
    print(f"  final_top1_percent: {evaluation['final_top1_percent']}%")
    print(f"  final_collisions_percent: {evaluation['final_collisions_percent']}%")
    print(f"  delta_top1_percent_points: {evaluation['delta_top1_percent_points']} pp")
    print(f"  improved_rows: {evaluation['improved_rows']} ({evaluation['improved_percent']}%)")
    print(f"  worsened_rows: {evaluation['worsened_rows']} ({evaluation['worsened_percent']}%)")
    if evaluation.get("clear_accuracy_percent") is not None:
        print(f"  clear_accuracy_percent: {evaluation['clear_accuracy_percent']}%")


def stage1_confidence(score: float, gap: float) -> float:
    return round(max(0.0, min(1.0, 0.76 * score + 0.24 * min(max(gap, 0.0), 1.0))), 3)


def compact_text(text: str, limit: int = 140) -> str:
    value = " ".join(str(text).split())
    if not value:
        return value
    value = re.split(r"[.;]", value)[0].strip()
    return value[:limit].rstrip(" ,")


def summary_system_prompt() -> str:
    return (
        "You compress classificator code descriptions into short operational hints. "
        "Return strict JSON array only."
    )


def summary_user_prompt(payload: dict[str, Any]) -> str:
    return (
        "For each code, create a very short operational short_text in Russian, 4-12 words. "
        "Also return up to 6 short keywords/stems. "
        "Keep the meaning but make it easier for classification. "
        "Return JSON array like [{\"code\":\"A050\",\"short_text\":\"неактуальная или неверная информация\",\"keywords\":[\"информация\",\"неактуальная\"]}].\n\n"
        f"{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )


def summary_schema() -> dict[str, Any]:
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "short_text": {"type": "string"},
                "keywords": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["code", "short_text", "keywords"],
        },
    }


def scan_system_prompt() -> str:
    return (
        "You scan one chunk of classificator codes and choose the most plausible codes from this chunk only. "
        "Return strict JSON array only."
    )


def scan_user_prompt(payload: dict[str, Any]) -> str:
    return (
        "From this chunk only, choose up to top_per_chunk codes that best match the description.\n"
        "If nothing fits, return [].\n"
        "Return JSON array like [{\"code\":\"A050\",\"confidence\":0.72}].\n\n"
        f"{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )


def scan_schema() -> dict[str, Any]:
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "confidence": {"type": "number"},
            },
            "required": ["code", "confidence"],
        },
    }


def route_system_prompt() -> str:
    return (
        "You route descriptions to relevant classificator groups. "
        "Use the current classificator groups only. "
        "Return strict JSON array only."
    )


def route_user_prompt(payload: dict[str, Any]) -> str:
    return (
        "Choose up to the requested number of most relevant group_ids for each row.\n"
        "Use support_hints only as weak hints. Do not trust them blindly.\n"
        "Return JSON array like [{\"input_excel_row\":2,\"group_ids\":[\"G001\",\"G002\"],\"confidence\":0.7}].\n\n"
        f"{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )


def route_schema() -> dict[str, Any]:
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "input_excel_row": {"type": "integer"},
                "group_ids": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "number"},
            },
            "required": ["input_excel_row", "group_ids", "confidence"],
        },
    }


def select_system_prompt() -> str:
    return (
        "You choose one final classificator code from candidate codes built from the current classificator. "
        "Choose the most semantically precise code. "
        "Return strict JSON array only."
    )


def select_user_prompt(payload: dict[str, Any]) -> str:
    return (
        "For each row choose exactly one picked_code from candidates.\n"
        "Do not invent new codes.\n"
        "Focus only on defect meaning. Ignore room numbers and route text.\n"
        "Return JSON array like [{\"input_excel_row\":2,\"picked_code\":\"C030\",\"confidence\":0.83,\"reason\":\"short reason\"}].\n\n"
        f"{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )


def select_schema() -> dict[str, Any]:
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "input_excel_row": {"type": "integer"},
                "picked_code": {"type": "string"},
                "confidence": {"type": "number"},
                "reason": {"type": "string"},
            },
            "required": ["input_excel_row", "picked_code", "confidence", "reason"],
        },
    }


def verify_system_prompt() -> str:
    return (
        "You verify a weak classificator choice among a very small set of alternatives. "
        "Choose only from the listed alternatives. Return strict JSON array only."
    )


def confirm_change_system_prompt() -> str:
    return (
        "You compare two classificator codes for one description and choose the better one. "
        "Choose only one of the two provided codes. Return strict JSON object only."
    )


def confirm_change_user_prompt(payload: dict[str, Any]) -> str:
    return (
        "Для одного описания выбери лучший код только из двух вариантов.\n"
        "Верни JSON вида {\"picked_code\":\"A050\",\"confidence\":0.0,\"reason\":\"short reason\"}.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )


def confirm_change_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "picked_code": {"type": "string"},
            "confidence": {"type": "number"},
            "reason": {"type": "string"},
        },
        "required": ["picked_code", "confidence", "reason"],
    }


def verify_user_prompt(payload: dict[str, Any]) -> str:
    return (
        "For each row, confirm the best code among the alternatives.\n"
        "Return JSON array like [{\"input_excel_row\":2,\"picked_code\":\"C030\",\"confidence\":0.81,\"reason\":\"short reason\"}].\n\n"
        f"{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )


def verify_schema() -> dict[str, Any]:
    return select_schema()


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


def parse_model_json(content: str) -> Any:
    text = THINK_BLOCK_RE.sub("", content).strip()
    if not text:
        raise ModelError("Empty model response")
    fenced = JSON_BLOCK_RE.search(text)
    if fenced:
        text = fenced.group(1)
    elif text.startswith("[") and text.endswith("]"):
        pass
    else:
        start = min(index for index in [text.find("["), text.find("{")] if index >= 0)
        if text[start] == "[":
            end = text.rfind("]")
            text = text[start : end + 1]
        else:
            end = text.rfind("}")
            text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelError(f"Model did not return valid JSON: {content[:600]}") from exc


def normalize_items(result: Any) -> list[dict[str, Any]]:
    if isinstance(result, list):
        return [item for item in result if isinstance(item, dict)]
    if isinstance(result, dict):
        if isinstance(result.get("rows"), list):
            return [item for item in result["rows"] if isinstance(item, dict)]
        if isinstance(result.get("results"), list):
            return [item for item in result["results"] if isinstance(item, dict)]
        items = []
        for key, value in result.items():
            if not isinstance(value, dict):
                continue
            row_match = re.search(r"(\d+)", str(key))
            row_id = int(row_match.group(1)) if row_match else None
            if row_id is None:
                raw_row = value.get("input_excel_row") or value.get("row") or value.get("excel_row")
                try:
                    row_id = int(raw_row)
                except Exception:
                    row_id = None
            if row_id is None:
                continue
            items.append({"input_excel_row": row_id, **value})
        return items
    return []


def clamp_confidence(value: Any) -> float:
    try:
        return round(max(0.0, min(1.0, float(value))), 3)
    except Exception:
        return 0.0


def load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    cache: dict[str, Any] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                cache[str(item["key"])] = item["value"]
            except Exception:
                continue
    return cache


def append_cache(path: Path, key: str, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
