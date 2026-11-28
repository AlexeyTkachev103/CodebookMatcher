from __future__ import annotations

import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from secrets import token_urlsafe
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_file, url_for

import pick_code_ollama as picker

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

WEBAPP_DIR = Path(__file__).resolve().parent
DATA_DIR = WEBAPP_DIR / "data"
LOG_DIR = DATA_DIR / "logs"
REPORT_DIR = DATA_DIR / "reports"
OUTPUT_DIR = DATA_DIR / "outputs"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "app.db"
SETTINGS_PATH = DATA_DIR / "settings.json"
JOB_THREADS: dict[int, threading.Thread] = {}
JOB_PROCESSES: dict[int, subprocess.Popen[str]] = {}
JOB_CANCEL_FLAGS: dict[int, threading.Event] = {}
DB_LOCK = threading.Lock()
JOB_STATE_LOCK = threading.Lock()

DEFAULT_SETTINGS: dict[str, Any] = {
    "paths": {
        "classificator": "classificator.xlsx",
        "examples": "",
        "block_xlsx": "training/training_dataset_1.xlsx\ntraining/training_dataset_2.xlsx",
        "generate_output_dir": "generator",
        "suggest_input": "",
        "pick_input": "",
        "pick_suggest": "",
        "pick_eval": "",
        "pick_training_xlsx": "training/training_dataset_1.xlsx\ntraining/training_dataset_2.xlsx",
    },
    "generate": {
        "mode": "both",
        "provider": "api",
        "ollama_base_url": "http://127.0.0.1:11434",
        "ollama_model": "",
        "api_base_url": "https://openrouter.ai/api/v1",
        "api_model": "openai/gpt-oss-20b:free",
        "api_key_env": "OPENROUTER_API_KEY",
        "rows_per_code": 2,
        "template_variants": 1,
        "ai_variants": 1,
        "style_examples": 3,
        "batch_size": 6,
        "max_codes": "",
        "timeout": 240,
        "env_file": ".env",
    },
    "suggest": {
        "top_n": 12,
        "min_score": 0.14,
        "perfect_score": 0.62,
        "perfect_gap": 0.14,
    },
    "pick": {
        "provider": "api",
        "change_verify_provider": "api",
        "model": "openai/gpt-oss-20b:free",
        "change_verify_model": "openai/gpt-oss-20b:free",
        "base_url": "http://127.0.0.1:11434",
        "api_base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "temperature": 0.0,
        "timeout": 240,
        "summary_batch": 30,
        "scan_chunk_size": 36,
        "scan_top_per_chunk": 2,
        "select_batch": 1,
        "verify_batch": 1,
        "support_top_n": 12,
        "candidate_limit": 18,
        "route_top_groups": 3,
        "verify_threshold": 0.68,
        "clarity_threshold": 0.82,
        "skip_strong_support": True,
        "skip_support_score": 0.65,
        "skip_support_gap": 0.03,
        "limit": "",
    },
    "pipeline": {
        "pick_limit": "",
    },
}


def maybe_load_dotenv() -> None:
    if load_dotenv is None:
        return
    for candidate in (ROOT_DIR / ".env", WEBAPP_DIR / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=False)


def ensure_paths() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not SETTINGS_PATH.exists():
        SETTINGS_PATH.write_text(json.dumps(DEFAULT_SETTINGS, ensure_ascii=False, indent=2), encoding="utf-8")


def db_connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with DB_LOCK:
        conn = db_connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    command_json TEXT NOT NULL,
                    form_json TEXT NOT NULL,
                    log_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    exit_code INTEGER,
                    result_json TEXT
                )
                """
            )
            conn.commit()
        finally:
            conn.close()


def load_settings() -> dict[str, Any]:
    ensure_paths()
    try:
        saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        saved = {}
    settings = deep_merge(DEFAULT_SETTINGS, saved)
    if settings["paths"].get("generate_output_dir") in {"", ".", "generated"}:
        settings["paths"]["generate_output_dir"] = "generator"
    settings["generate"]["rows_per_code"] = rows_per_code_value(settings["generate"])
    return settings


def save_settings(settings: dict[str, Any]) -> None:
    ensure_paths()
    SETTINGS_PATH.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(base))
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def now_text() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def new_report_path(kind: str, suffix: str = ".json") -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return REPORT_DIR / f"{kind}_{stamp}{suffix}"


def new_output_path(kind: str, suffix: str = ".json") -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return OUTPUT_DIR / f"{kind}_{stamp}{suffix}"


def relative_path(path: str | Path) -> str:
    target = Path(path).expanduser().resolve()
    try:
        return target.relative_to(ROOT_DIR).as_posix()
    except Exception:
        return str(target)


def split_paths(raw: str) -> list[str]:
    parts: list[str] = []
    for line in (raw or "").replace(";", "\n").replace(",", "\n").splitlines():
        item = line.strip()
        if item:
            parts.append(item)
    return parts


def normalize_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def normalize_optional(value: Any) -> str:
    return str(value).strip()


def to_int(value: Any, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except Exception:
        return default


def rows_per_code_value(generate_settings: dict[str, Any]) -> int:
    explicit = to_int(generate_settings.get("rows_per_code"), 0)
    if explicit > 0:
        return explicit
    template = max(0, to_int(generate_settings.get("template_variants"), 0))
    ai = max(0, to_int(generate_settings.get("ai_variants"), 0))
    return max(1, template + ai)


def split_generate_counts(rows_per_code: Any, provider: str) -> tuple[int, int]:
    total = max(1, to_int(rows_per_code, 2))
    if provider == "none":
        return total, 0
    template = 1 if total >= 1 else 0
    ai = max(0, total - template)
    return template, ai


def api_models_url(base_url: str) -> str:
    value = (base_url or "").strip().rstrip("/")
    if not value:
        value = "https://api.openai.com"
    if value.endswith("/chat/completions"):
        value = value[: -len("/chat/completions")]
    if value.endswith("/models"):
        return value
    if value.endswith("/v1"):
        return value + "/models"
    return value + "/v1/models"


def fetch_ollama_models(base_url: str, timeout: int = 12) -> list[str]:
    base = (base_url or "http://127.0.0.1:11434").strip().rstrip("/")
    request_obj = Request(f"{base}/api/tags", method="GET")
    with urlopen(request_obj, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    models = payload.get("models") if isinstance(payload, dict) else []
    names = [str(item.get("name", "")).strip() for item in models if isinstance(item, dict) and str(item.get("name", "")).strip()]
    return sorted(set(names), key=str.lower)


def fetch_api_models(base_url: str, api_key_env: str, timeout: int = 12) -> list[str]:
    headers: dict[str, str] = {}
    env_name = (api_key_env or "").strip()
    api_key = (os.environ.get(env_name, "") if env_name else "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request_obj = Request(api_models_url(base_url), headers=headers, method="GET")
    with urlopen(request_obj, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    raw_models = []
    if isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            raw_models = payload["data"]
        elif isinstance(payload.get("models"), list):
            raw_models = payload["models"]
    names: list[str] = []
    for item in raw_models:
        if isinstance(item, dict):
            value = item.get("id") or item.get("name") or item.get("model")
        else:
            value = item
        name = str(value or "").strip()
        if name:
            names.append(name)
    return sorted(set(names), key=str.lower)


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-zА-Яа-я0-9._-]+", "_", Path(name).name.strip())
    return cleaned.strip("._") or "file"


def save_uploaded_file(upload: Any, bucket: str, allowed_suffixes: tuple[str, ...] = (".xlsx", ".json")) -> str | None:
    if not upload or not getattr(upload, "filename", ""):
        return None
    filename = safe_filename(str(upload.filename))
    suffix = Path(filename).suffix.lower()
    if allowed_suffixes and suffix not in allowed_suffixes:
        raise ValueError(f"Unsupported file type: {filename}")
    target_dir = UPLOAD_DIR / bucket
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = target_dir / f"{stamp}_{filename}"
    upload.save(target)
    return relative_path(target)


def resolve_form_path(text_value: str, upload: Any = None, bucket: str = "generic", allowed_suffixes: tuple[str, ...] = (".xlsx", ".json")) -> str:
    uploaded_path = save_uploaded_file(upload, bucket=bucket, allowed_suffixes=allowed_suffixes)
    if uploaded_path:
        return uploaded_path
    return text_value.strip()


def resolve_multi_form_paths(text_value: str, uploads: list[Any], bucket: str = "generic", allowed_suffixes: tuple[str, ...] = (".xlsx", ".json")) -> str:
    paths = split_paths(text_value.strip())
    for upload in uploads or []:
        uploaded_path = save_uploaded_file(upload, bucket=bucket, allowed_suffixes=allowed_suffixes)
        if uploaded_path:
            paths.append(uploaded_path)
    return "\n".join(paths)


def resolve_any_path(path_value: str | Path) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = (ROOT_DIR / path).resolve()
    else:
        path = path.resolve()
    return path


def resolve_existing_file(path_value: str | Path) -> Path:
    path = resolve_any_path(path_value)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_json_if_exists(path_value: str | Path | None) -> dict[str, Any] | None:
    if not path_value:
        return None
    path = resolve_any_path(path_value)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def latest_file_matching(suffixes: tuple[str, ...], tokens: tuple[str, ...] = (), limit: int = 200) -> str:
    for item in scan_files(suffixes, limit=limit):
        name = Path(item).name.lower()
        if all(token.lower() in name for token in tokens):
            return item
    return ""


def extract_pick_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        rows = payload.get("rows")
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, dict)]
        nested_pick = payload.get("pick")
        if isinstance(nested_pick, dict):
            return extract_pick_rows(nested_pick)
    return []


def build_test_report(result_payload: dict[str, Any], truth_rows: list[dict[str, Any]]) -> dict[str, Any]:
    result_rows = extract_pick_rows(result_payload)
    truth_map = {int(row["input_excel_row"]): str(row.get("code", "")).strip() for row in truth_rows if str(row.get("code", "")).strip()}
    compared_rows: list[dict[str, Any]] = []
    baseline_correct = 0
    final_correct = 0
    clear_total = 0
    clear_correct = 0
    missing_truth = 0

    for row in result_rows:
        excel_row = int(row.get("input_excel_row", 0) or 0)
        truth_code = truth_map.get(excel_row, "")
        baseline_code = str(row.get("baseline_code") or "").strip()
        final_code = str(row.get("final_code") or row.get("llm_final_code") or "").strip()
        clarity = str(row.get("clarity") or "")
        matched = bool(truth_code) and truth_code == final_code
        if truth_code:
            baseline_correct += int(baseline_code == truth_code)
            final_correct += int(final_code == truth_code)
            if clarity == "clear":
                clear_total += 1
                clear_correct += int(final_code == truth_code)
        else:
            missing_truth += 1
        compared_rows.append(
            {
                "input_excel_row": excel_row,
                "description": str(row.get("description") or ""),
                "truth_code": truth_code,
                "baseline_code": baseline_code,
                "final_code": final_code,
                "final_confidence": row.get("final_confidence"),
                "clarity": clarity,
                "matched": matched,
            }
        )

    comparable = len(compared_rows) - missing_truth
    mismatches = [row for row in compared_rows if row.get("truth_code") and not row["matched"]]
    matches = [row for row in compared_rows if row.get("truth_code") and row["matched"]]
    return {
        "summary": {
            "result_rows": len(compared_rows),
            "truth_rows": len(truth_rows),
            "comparable_rows": comparable,
            "baseline_correct": baseline_correct,
            "baseline_accuracy_percent": round(baseline_correct / comparable * 100, 2) if comparable else None,
            "final_correct": final_correct,
            "final_accuracy_percent": round(final_correct / comparable * 100, 2) if comparable else None,
            "mismatches": len(mismatches),
            "mismatch_percent": round(len(mismatches) / comparable * 100, 2) if comparable else None,
            "clear_rows": clear_total,
            "clear_accuracy_percent": round(clear_correct / clear_total * 100, 2) if clear_total else None,
            "rows_without_truth": missing_truth,
        },
        "rows": compared_rows[:200],
        "matches": matches[:50],
        "mismatches": mismatches[:200],
    }


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def scan_files(suffixes: tuple[str, ...], limit: int = 200) -> list[str]:
    matches: list[tuple[float, str]] = []
    ignored = {".git", ".venv", "__pycache__", "webapp/data/logs"}
    for root, dirs, files in os.walk(ROOT_DIR):
        rel_root = Path(root).resolve()
        rel_text = relative_path(rel_root)
        dirs[:] = [item for item in dirs if f"{rel_text}/{item}" not in ignored and item not in {".git", ".venv", "__pycache__"}]
        if rel_text.startswith("webapp/data/logs"):
            continue
        for name in files:
            if not name.lower().endswith(suffixes):
                continue
            path = rel_root / name
            try:
                matches.append((path.stat().st_mtime, relative_path(path)))
            except FileNotFoundError:
                continue
    matches.sort(key=lambda item: (-item[0], item[1]))
    deduped: list[str] = []
    seen = set()
    for _, item in matches:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def recent_outputs(limit: int = 12) -> list[str]:
    return scan_files((".xlsx", ".json"), limit=limit)


def collect_result_files(payload: Any) -> list[str]:
    keys_single = {
        "saved_to",
        "report_json",
        "generated_code_file",
        "generated_no_code_file",
        "suggest_output",
        "pick_output",
        "pick_cache",
    }
    keys_list = {"saved_files"}
    found: list[str] = []
    seen = set()

    def add(value: Any) -> None:
        text = str(value or "").strip()
        if not text:
            return
        try:
            path = resolve_existing_file(text)
        except FileNotFoundError:
            return
        key = str(path)
        if key not in seen:
            seen.add(key)
            found.append(key)

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in keys_single:
                    add(value)
                elif key in keys_list and isinstance(value, list):
                    for item in value:
                        add(item)
                else:
                    walk(value)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(payload)
    return found


def get_summary_percent(summary: dict[str, Any], rows_total: int, key: str) -> float | None:
    value = summary.get(key)
    if not is_number(value) or not rows_total:
        return None
    return round(float(value) / float(rows_total) * 100, 2)


def build_compare_metrics(job: dict[str, Any]) -> dict[str, Any]:
    result = job.get("result") or {}
    kind = job.get("kind")
    metrics: dict[str, Any] = {}
    if kind == "generate":
        summary = result.get("summary") or {}
        metrics["rows_total"] = result.get("rows_total")
        metrics["unique_categories"] = summary.get("unique_categories")
        for source, count in (summary.get("sources") or {}).items():
            metrics[f"source.{source}"] = count
        return metrics
    if kind == "suggest":
        summary = result.get("summary") or {}
        rows_total = result.get("rows_total") or 0
        metrics["rows_total"] = result.get("rows_total")
        for key in ("perfect", "normal", "empty"):
            metrics[f"summary.{key}"] = summary.get(key)
            percent = get_summary_percent(summary, rows_total, key)
            if percent is not None:
                metrics[f"summary.{key}_percent"] = percent
        return metrics
    if kind == "pipeline":
        generate_result = result.get("generate") or {}
        suggest_result = result.get("suggest") or {}
        pick_result = result.get("pick") or {}
        metrics["generate.rows_total"] = generate_result.get("rows_total")
        generate_summary = generate_result.get("summary") or {}
        metrics["generate.unique_categories"] = generate_summary.get("unique_categories")
        for source, count in (generate_summary.get("sources") or {}).items():
            metrics[f"generate.source.{source}"] = count
        suggest_summary = suggest_result.get("summary") or {}
        suggest_rows_total = suggest_result.get("rows_total") or 0
        for key in ("perfect", "normal", "empty"):
            metrics[f"suggest.{key}"] = suggest_summary.get(key)
            percent = get_summary_percent(suggest_summary, suggest_rows_total, key)
            if percent is not None:
                metrics[f"suggest.{key}_percent"] = percent
        add_pick_metrics(metrics, pick_result, prefix="pick.")
        return metrics
    add_pick_metrics(metrics, result)
    return metrics


def add_pick_metrics(metrics: dict[str, Any], result: dict[str, Any], prefix: str = "") -> None:
    summary = result.get("summary") or {}
    evaluation = result.get("evaluation") or {}
    metrics[f"{prefix}rows_total"] = result.get("rows_total")
    for key in ("clear_rows", "review_rows", "changed_rows", "fallback_rows"):
        if key in summary:
            metrics[f"{prefix}{key}"] = summary.get(key)
    for key in (
        "baseline_top1_percent",
        "baseline_collisions_percent",
        "final_top1_percent",
        "final_collisions_percent",
        "delta_top1_percent_points",
        "improved_rows",
        "worsened_rows",
        "clear_accuracy_percent",
    ):
        if key in evaluation:
            metrics[f"{prefix}{key}"] = evaluation.get(key)


def display_metric_name(metric: str) -> str:
    return metric.replace("_", " ").replace(".", " / ")


def build_comparison_rows(left_job: dict[str, Any] | None, right_job: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not left_job or not right_job:
        return []
    left_metrics = build_compare_metrics(left_job)
    right_metrics = build_compare_metrics(right_job)
    keys = list(dict.fromkeys([*left_metrics.keys(), *right_metrics.keys()]))
    rows: list[dict[str, Any]] = []
    for key in keys:
        left_value = left_metrics.get(key)
        right_value = right_metrics.get(key)
        delta: float | None = None
        if is_number(left_value) and is_number(right_value):
            delta = round(float(right_value) - float(left_value), 2)
        rows.append(
            {
                "metric": key,
                "label": display_metric_name(key),
                "left": left_value,
                "right": right_value,
                "delta": delta,
            }
        )
    return rows


def create_job(kind: str, title: str, command: list[str], form_data: dict[str, Any]) -> int:
    ensure_paths()
    log_path = LOG_DIR / f"job_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.log"
    with DB_LOCK:
        conn = db_connect()
        try:
            cursor = conn.execute(
                "INSERT INTO jobs(kind, title, status, command_json, form_json, log_path, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    kind,
                    title,
                    "queued",
                    json.dumps(command, ensure_ascii=False),
                    json.dumps(form_data, ensure_ascii=False),
                    str(log_path),
                    now_text(),
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)
        finally:
            conn.close()


def update_job(job_id: int, **fields: Any) -> None:
    if not fields:
        return
    keys = list(fields)
    values = [fields[key] for key in keys]
    sql = "UPDATE jobs SET " + ", ".join(f"{key} = ?" for key in keys) + " WHERE id = ?"
    with DB_LOCK:
        conn = db_connect()
        try:
            conn.execute(sql, values + [job_id])
            conn.commit()
        finally:
            conn.close()


def get_job(job_id: int) -> dict[str, Any] | None:
    conn = db_connect()
    try:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    finally:
        conn.close()
    return hydrate_job(row) if row else None


def list_jobs(limit: int = 30) -> list[dict[str, Any]]:
    conn = db_connect()
    try:
        rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    finally:
        conn.close()
    return [hydrate_job(row) for row in rows]


def hydrate_job(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["command"] = json.loads(item.pop("command_json"))
    item["form_data"] = json.loads(item.pop("form_json"))
    item["result"] = json.loads(item["result_json"]) if item.get("result_json") else None
    item["command_text"] = shlex.join(item["command"])
    item["log_tail"] = read_log_tail(Path(item["log_path"]))
    item["result_files"] = collect_result_files(item["result"]) if item.get("result") else []
    return item


def read_log_tail(path: Path, limit_chars: int = 60000) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-limit_chars:]


def terminate_process(process: subprocess.Popen[str], grace_seconds: float = 3.0) -> None:
    if process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=grace_seconds)
    except Exception:
        try:
            process.kill()
            process.wait(timeout=grace_seconds)
        except Exception:
            pass


def cancel_job_request(job_id: int) -> tuple[bool, str]:
    job = get_job(job_id)
    if not job:
        return False, "Job not found"
    if job.get("status") not in {"queued", "running"}:
        return False, "Only queued or running jobs can be cancelled"

    with JOB_STATE_LOCK:
        cancel_event = JOB_CANCEL_FLAGS.setdefault(job_id, threading.Event())
        cancel_event.set()
        process = JOB_PROCESSES.get(job_id)

    if process is not None:
        terminate_process(process)
        return True, "Cancellation requested"

    if job.get("status") == "queued":
        update_job(
            job_id,
            status="cancelled",
            finished_at=now_text(),
            exit_code=130,
            result_json=json.dumps({"cancelled": True, "message": "Cancelled before start"}, ensure_ascii=False),
        )
        return True, "Queued job cancelled"

    return True, "Cancellation requested"


def build_generate_command(form: dict[str, Any]) -> tuple[str, list[str], dict[str, Any]]:
    report_json = form.get("report_json") or str(new_report_path("generate"))
    command = [sys.executable, "data_generator.py"]
    command += ["--classificator", form["classificator"], "--output-dir", form["output_dir"], "--mode", form["mode"], "--provider", form["provider"], "--rows-per-code", str(form["rows_per_code"])]
    for path in split_paths(form.get("examples", "")):
        command += ["--examples", path]
    for path in split_paths(form.get("block_xlsx", "")):
        command += ["--block-xlsx", path]
    for key in ("template_variants", "ai_variants", "style_examples", "batch_size", "timeout"):
        command += [f"--{key.replace('_', '-')}", str(form[key])]
    if form.get("max_codes"):
        command += ["--max-codes", str(form["max_codes"])]
    if form.get("env_file"):
        command += ["--env-file", form["env_file"]]
    command.append("--verbose")
    if form["provider"] == "ollama":
        command += ["--ollama-base-url", form["ollama_base_url"]]
        if form.get("ollama_model"):
            command += ["--ollama-model", form["ollama_model"]]
    elif form["provider"] == "api":
        command += ["--api-base-url", form["api_base_url"], "--api-model", form["api_model"], "--api-key-env", form["api_key_env"]]
    command += ["--report-json", report_json]
    metadata = {"report_json": report_json}
    return f"Data generator · {form['provider']}", command, metadata


def build_suggest_command(form: dict[str, Any]) -> tuple[str, list[str], dict[str, Any]]:
    output = form.get("output") or str(new_output_path("suggest"))
    command = [
        sys.executable,
        "suggest_codes.py",
        "--input",
        form["input"],
        "--classificator",
        form["classificator"],
        "--output",
        output,
        "--top-n",
        str(form["top_n"]),
        "--min-score",
        str(form["min_score"]),
        "--perfect-score",
        str(form["perfect_score"]),
        "--perfect-gap",
        str(form["perfect_gap"]),
    ]
    return "Checkpoint suggest", command, {"output": output}


def build_pick_command(form: dict[str, Any]) -> tuple[str, list[str], dict[str, Any]]:
    output = form.get("output") or str(new_output_path("pick"))
    cache = form.get("cache") or str(Path(output).with_suffix(".cache.jsonl"))
    command = [
        sys.executable,
        "pick_code_ollama.py",
        "--input",
        form["input"],
        "--classificator",
        form["classificator"],
        "--output",
        output,
        "--provider",
        form["provider"],
        "--change-verify-provider",
        form["change_verify_provider"],
        "--model",
        form["model"],
        "--change-verify-model",
        form["change_verify_model"],
        "--base-url",
        form["base_url"],
        "--api-base-url",
        form["api_base_url"],
        "--api-key-env",
        form["api_key_env"],
        "--temperature",
        str(form["temperature"]),
        "--timeout",
        str(form["timeout"]),
        "--summary-batch",
        str(form["summary_batch"]),
        "--scan-chunk-size",
        str(form["scan_chunk_size"]),
        "--scan-top-per-chunk",
        str(form["scan_top_per_chunk"]),
        "--select-batch",
        str(form["select_batch"]),
        "--verify-batch",
        str(form["verify_batch"]),
        "--support-top-n",
        str(form["support_top_n"]),
        "--candidate-limit",
        str(form["candidate_limit"]),
        "--route-top-groups",
        str(form["route_top_groups"]),
        "--verify-threshold",
        str(form["verify_threshold"]),
        "--clarity-threshold",
        str(form["clarity_threshold"]),
        "--skip-support-score",
        str(form["skip_support_score"]),
        "--skip-support-gap",
        str(form["skip_support_gap"]),
        "--cache",
        cache,
    ]
    if normalize_bool(form.get("skip_strong_support")):
        command.append("--skip-strong-support")
    if form.get("suggest"):
        command += ["--suggest", form["suggest"]]
    for path in split_paths(form.get("training_xlsx", "")):
        command += ["--training-xlsx", path]
    if form.get("eval_xlsx"):
        command += ["--eval-xlsx", form["eval_xlsx"]]
    if form.get("limit"):
        command += ["--limit", str(form["limit"])]
    return f"Final pick · {form['provider']}", command, {"output": output, "cache": cache}


def build_pipeline_job(form: dict[str, Any]) -> tuple[str, list[str], dict[str, Any]]:
    metadata = {
        "report_json": str(new_report_path("pipeline_generate")),
        "suggest_output": str(new_output_path("pipeline_suggest")),
        "pick_output": str(new_output_path("pipeline_pick")),
    }
    metadata["pick_cache"] = str(Path(metadata["pick_output"]).with_suffix(".cache.jsonl"))
    return f"Benchmark pipeline · gen:{form['generate_provider']} · pick:{form['pick_provider']}", ["pipeline"], metadata


def execute_command(job_id: int, command: list[str], log_handle: Any, title: str, cancel_event: threading.Event | None = None) -> int:
    if cancel_event and cancel_event.is_set():
        log_handle.write(f"\n=== {title} ===\n")
        log_handle.write("Cancellation requested before step start.\n")
        log_handle.flush()
        return 130

    log_handle.write(f"\n=== {title} ===\n")
    log_handle.write(f"$ {shlex.join(command)}\n\n")
    log_handle.flush()
    process = subprocess.Popen(
        command,
        cwd=ROOT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    with JOB_STATE_LOCK:
        JOB_PROCESSES[job_id] = process
    try:
        assert process.stdout is not None
        for line in process.stdout:
            log_handle.write(line)
            log_handle.flush()
            if cancel_event and cancel_event.is_set() and process.poll() is None:
                terminate_process(process)
        exit_code = process.wait()
    finally:
        with JOB_STATE_LOCK:
            JOB_PROCESSES.pop(job_id, None)

    if cancel_event and cancel_event.is_set():
        exit_code = 130
        log_handle.write(f"\n[{now_text()}] Cancellation requested.\n")
    log_handle.write(f"\n[{now_text()}] Step exit code: {exit_code}\n")
    log_handle.flush()
    return exit_code


def pick_generated_files(saved_files: list[str]) -> tuple[str | None, str | None]:
    code_file = next((item for item in saved_files if Path(item).name.startswith("train_code_")), None)
    no_code_file = next((item for item in saved_files if Path(item).name.startswith("train_no_code_")), None)
    return code_file, no_code_file


def run_pipeline_steps(job: dict[str, Any], log_handle: Any, cancel_event: threading.Event) -> tuple[int, dict[str, Any]]:
    form = job["form_data"]
    if cancel_event.is_set():
        return 130, {"cancelled": True, "message": "Cancelled before pipeline start"}
    generate_form = {
        "classificator": form["classificator"],
        "examples": form.get("examples", ""),
        "block_xlsx": form.get("block_xlsx", ""),
        "output_dir": form["output_dir"],
        "mode": "both",
        "provider": form["generate_provider"],
        "ollama_base_url": form.get("generate_ollama_base_url", ""),
        "ollama_model": form.get("generate_ollama_model", ""),
        "api_base_url": form.get("generate_api_base_url", ""),
        "api_model": form.get("generate_api_model", ""),
        "api_key_env": form.get("generate_api_key_env", "OPENAI_API_KEY"),
        "template_variants": form["template_variants"],
        "ai_variants": form["ai_variants"],
        "style_examples": form["style_examples"],
        "batch_size": form["batch_size"],
        "max_codes": form.get("max_codes", ""),
        "timeout": form["generate_timeout"],
        "env_file": form.get("env_file", ".env"),
        "report_json": form["report_json"],
    }
    _, generate_command, _ = build_generate_command(generate_form)
    exit_code = execute_command(job["id"], generate_command, log_handle, "Generate synthetic data", cancel_event)
    generate_result = read_json_if_exists(form["report_json"]) or {"report_json": form["report_json"]}
    if exit_code != 0:
        payload = {"failed_step": "generate", "generate": generate_result}
        if cancel_event.is_set() or exit_code == 130:
            payload["cancelled"] = True
        return exit_code, payload

    saved_files = generate_result.get("saved_files") or []
    generated_code_file, generated_no_code_file = pick_generated_files(saved_files)
    if not generated_code_file or not generated_no_code_file:
        log_handle.write("Could not find generated code/no_code files in report.\n")
        return 1, {"failed_step": "generate_parse", "generate": generate_result}

    suggest_form = {
        "input": generated_no_code_file,
        "classificator": form["classificator"],
        "output": form["suggest_output"],
        "top_n": form["top_n"],
        "min_score": form["min_score"],
        "perfect_score": form["perfect_score"],
        "perfect_gap": form["perfect_gap"],
    }
    _, suggest_command, _ = build_suggest_command(suggest_form)
    exit_code = execute_command(job["id"], suggest_command, log_handle, "Suggest baseline candidates", cancel_event)
    suggest_result = read_json_if_exists(form["suggest_output"]) or {"saved_to": form["suggest_output"]}
    if exit_code != 0:
        payload = {
            "failed_step": "suggest",
            "generate": generate_result,
            "suggest": suggest_result,
            "generated_code_file": generated_code_file,
            "generated_no_code_file": generated_no_code_file,
        }
        if cancel_event.is_set() or exit_code == 130:
            payload["cancelled"] = True
        return exit_code, payload

    pick_form = {
        "input": generated_no_code_file,
        "classificator": form["classificator"],
        "suggest": form["suggest_output"],
        "training_xlsx": form.get("training_xlsx", ""),
        "eval_xlsx": generated_code_file,
        "provider": form["pick_provider"],
        "change_verify_provider": form["change_verify_provider"],
        "model": form["pick_model"],
        "change_verify_model": form["change_verify_model"],
        "base_url": form["pick_base_url"],
        "api_base_url": form["pick_api_base_url"],
        "api_key_env": form["pick_api_key_env"],
        "temperature": form["pick_temperature"],
        "timeout": form["pick_timeout"],
        "summary_batch": form["summary_batch"],
        "scan_chunk_size": form["scan_chunk_size"],
        "scan_top_per_chunk": form["scan_top_per_chunk"],
        "select_batch": form["select_batch"],
        "verify_batch": form["verify_batch"],
        "support_top_n": form["support_top_n"],
        "candidate_limit": form["candidate_limit"],
        "route_top_groups": form["route_top_groups"],
        "verify_threshold": form["verify_threshold"],
        "clarity_threshold": form["clarity_threshold"],
        "skip_strong_support": form.get("skip_strong_support", ""),
        "skip_support_score": form["skip_support_score"],
        "skip_support_gap": form["skip_support_gap"],
        "limit": form.get("pick_limit", ""),
        "output": form["pick_output"],
        "cache": form["pick_cache"],
    }
    _, pick_command, _ = build_pick_command(pick_form)
    exit_code = execute_command(job["id"], pick_command, log_handle, "Pick final codes", cancel_event)
    pick_result = read_json_if_exists(form["pick_output"]) or {"saved_to": form["pick_output"]}
    result = {
        "generated_code_file": generated_code_file,
        "generated_no_code_file": generated_no_code_file,
        "suggest_output": form["suggest_output"],
        "pick_output": form["pick_output"],
        "pick_cache": form["pick_cache"],
        "report_json": form["report_json"],
        "generate": generate_result,
        "suggest": suggest_result,
        "pick": pick_result,
    }
    if exit_code != 0:
        result["failed_step"] = "pick"
        if cancel_event.is_set() or exit_code == 130:
            result["cancelled"] = True
    return exit_code, result


def parse_job_result(job: dict[str, Any]) -> dict[str, Any]:
    form = job["form_data"]
    if job["kind"] == "generate":
        report_path = resolve_any_path(form.get("report_json", ""))
        if report_path.exists():
            data = json.loads(report_path.read_text(encoding="utf-8"))
            return {
                "provider": data.get("provider"),
                "model": data.get("model"),
                "rows_total": data.get("rows_total"),
                "summary": data.get("summary", {}),
                "saved_files": data.get("saved_files", []),
                "report_json": str(report_path),
            }
        return {"report_json": str(report_path)}
    if job["kind"] == "pipeline":
        return {
            "report_json": form.get("report_json"),
            "generated_code_file": form.get("generated_code_file"),
            "generated_no_code_file": form.get("generated_no_code_file"),
            "suggest_output": form.get("suggest_output"),
            "pick_output": form.get("pick_output"),
            "pick_cache": form.get("pick_cache"),
            "generate": read_json_if_exists(form.get("report_json")) or {"report_json": form.get("report_json")},
            "suggest": read_json_if_exists(form.get("suggest_output")) or {"saved_to": form.get("suggest_output")},
            "pick": read_json_if_exists(form.get("pick_output")) or {"saved_to": form.get("pick_output")},
        }
    output = resolve_any_path(form.get("output", ""))
    if output.exists():
        data = json.loads(output.read_text(encoding="utf-8"))
        return {
            "saved_to": data.get("saved_to", str(output)),
            "rows_total": data.get("rows_total"),
            "summary": data.get("summary", {}),
            "evaluation": data.get("evaluation"),
            "provider": data.get("provider"),
            "model": data.get("model"),
            "change_verify_model": data.get("change_verify_model"),
        }
    return {"saved_to": str(output)}


def run_job(job_id: int) -> None:
    job = get_job(job_id)
    if not job:
        return
    log_path = Path(job["log_path"])
    cancel_event = JOB_CANCEL_FLAGS.setdefault(job_id, threading.Event())
    started_at = now_text()
    if cancel_event.is_set():
        update_job(
            job_id,
            status="cancelled",
            started_at=started_at,
            finished_at=now_text(),
            exit_code=130,
            result_json=json.dumps({"cancelled": True, "message": "Cancelled before start"}, ensure_ascii=False),
        )
        return

    update_job(job_id, status="running", started_at=started_at)
    try:
        with log_path.open("a", encoding="utf-8") as log_handle:
            log_handle.write(f"[{now_text()}] Starting job #{job_id}\n")
            if job["kind"] == "pipeline":
                exit_code, result = run_pipeline_steps(job, log_handle, cancel_event)
                log_handle.write(f"\n[{now_text()}] Pipeline exit code: {exit_code}\n")
            else:
                exit_code = execute_command(job_id, job["command"], log_handle, job["title"], cancel_event)
                if cancel_event.is_set() or exit_code == 130:
                    result = {"cancelled": True, "message": "Cancelled by user"}
                else:
                    job = get_job(job_id)
                    result = parse_job_result(job or {}) if job else None
        status = "cancelled" if cancel_event.is_set() or exit_code == 130 else ("done" if exit_code == 0 else "failed")
        update_job(job_id, status=status, finished_at=now_text(), exit_code=exit_code, result_json=json.dumps(result, ensure_ascii=False) if result else None)
    except Exception:
        message = traceback.format_exc()
        with log_path.open("a", encoding="utf-8") as log_handle:
            log_handle.write("\n" + message + "\n")
        status = "cancelled" if cancel_event.is_set() else "failed"
        exit_code = 130 if cancel_event.is_set() else 1
        payload = {"cancelled": True, "error": message} if cancel_event.is_set() else {"error": message}
        update_job(job_id, status=status, finished_at=now_text(), exit_code=exit_code, result_json=json.dumps(payload, ensure_ascii=False))
    finally:
        with JOB_STATE_LOCK:
            JOB_THREADS.pop(job_id, None)
            JOB_PROCESSES.pop(job_id, None)
            JOB_CANCEL_FLAGS.pop(job_id, None)


def launch_job(job_id: int) -> None:
    with JOB_STATE_LOCK:
        JOB_CANCEL_FLAGS[job_id] = threading.Event()
    thread = threading.Thread(target=run_job, args=(job_id,), daemon=True)
    JOB_THREADS[job_id] = thread
    thread.start()


def generate_defaults(settings: dict[str, Any]) -> dict[str, Any]:
    return {**settings["paths"], **settings["generate"], "rows_per_code": rows_per_code_value(settings["generate"])}


def classificator_defaults(settings: dict[str, Any]) -> dict[str, Any]:
    latest_suggest = latest_file_matching((".json",), tokens=("suggest",))
    return {
        "input": settings["paths"].get("pick_input") or settings["paths"].get("suggest_input") or "",
        "classificator": settings["paths"]["classificator"],
        "suggest": settings["paths"].get("pick_suggest") or latest_suggest,
        "eval_xlsx": settings["paths"].get("pick_eval") or "",
        "training_xlsx": settings["paths"].get("pick_training_xlsx") or "",
        "provider": settings["pick"]["provider"],
        "model": settings["pick"]["model"],
        "change_verify_provider": settings["pick"]["change_verify_provider"],
        "change_verify_model": settings["pick"]["change_verify_model"],
        "base_url": settings["pick"]["base_url"],
        "api_base_url": settings["pick"]["api_base_url"],
        "api_key_env": settings["pick"]["api_key_env"],
    }


def test_defaults(settings: dict[str, Any]) -> dict[str, Any]:
    latest_result = latest_file_matching((".json",), tokens=("pick",)) or latest_file_matching((".json",), tokens=("classify",))
    return {
        "result_json": latest_result,
        "truth_xlsx": settings["paths"].get("pick_eval") or "training/expert.xlsx",
        "truth_code_column": "",
    }


def suggest_defaults(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "input": settings["paths"].get("suggest_input") or settings["paths"].get("pick_input") or "",
        "classificator": settings["paths"]["classificator"],
        **settings["suggest"],
        "output": "",
    }


def pick_defaults(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "input": settings["paths"].get("pick_input") or settings["paths"].get("suggest_input") or "",
        "classificator": settings["paths"]["classificator"],
        "suggest": settings["paths"].get("pick_suggest") or "",
        "eval_xlsx": settings["paths"].get("pick_eval") or "",
        "training_xlsx": settings["paths"].get("pick_training_xlsx") or "",
        **settings["pick"],
        "output": "",
        "cache": "",
    }


def pipeline_defaults(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "classificator": settings["paths"]["classificator"],
        "examples": settings["paths"].get("examples") or "",
        "block_xlsx": settings["paths"].get("block_xlsx") or "",
        "output_dir": settings["paths"].get("generate_output_dir") or "generator",
        "generate_provider": settings["generate"]["provider"],
        "generate_ollama_base_url": settings["generate"]["ollama_base_url"],
        "generate_ollama_model": settings["generate"]["ollama_model"],
        "generate_api_base_url": settings["generate"]["api_base_url"],
        "generate_api_model": settings["generate"]["api_model"],
        "generate_api_key_env": settings["generate"]["api_key_env"],
        "template_variants": settings["generate"]["template_variants"],
        "ai_variants": settings["generate"]["ai_variants"],
        "style_examples": settings["generate"]["style_examples"],
        "batch_size": settings["generate"]["batch_size"],
        "max_codes": settings["generate"]["max_codes"],
        "generate_timeout": settings["generate"]["timeout"],
        "env_file": settings["generate"]["env_file"],
        "top_n": settings["suggest"]["top_n"],
        "min_score": settings["suggest"]["min_score"],
        "perfect_score": settings["suggest"]["perfect_score"],
        "perfect_gap": settings["suggest"]["perfect_gap"],
        "training_xlsx": settings["paths"].get("pick_training_xlsx") or "",
        "pick_provider": settings["pick"]["provider"],
        "change_verify_provider": settings["pick"]["change_verify_provider"],
        "pick_model": settings["pick"]["model"],
        "change_verify_model": settings["pick"]["change_verify_model"],
        "pick_base_url": settings["pick"]["base_url"],
        "pick_api_base_url": settings["pick"]["api_base_url"],
        "pick_api_key_env": settings["pick"]["api_key_env"],
        "pick_temperature": settings["pick"]["temperature"],
        "pick_timeout": settings["pick"]["timeout"],
        "summary_batch": settings["pick"]["summary_batch"],
        "scan_chunk_size": settings["pick"]["scan_chunk_size"],
        "scan_top_per_chunk": settings["pick"]["scan_top_per_chunk"],
        "select_batch": settings["pick"]["select_batch"],
        "verify_batch": settings["pick"]["verify_batch"],
        "support_top_n": settings["pick"]["support_top_n"],
        "candidate_limit": settings["pick"]["candidate_limit"],
        "route_top_groups": settings["pick"]["route_top_groups"],
        "verify_threshold": settings["pick"]["verify_threshold"],
        "clarity_threshold": settings["pick"]["clarity_threshold"],
        "skip_strong_support": settings["pick"]["skip_strong_support"],
        "skip_support_score": settings["pick"]["skip_support_score"],
        "skip_support_gap": settings["pick"]["skip_support_gap"],
        "pick_limit": settings.get("pipeline", {}).get("pick_limit", settings["pick"].get("limit", "")),
    }


def create_app() -> Flask:
    ensure_paths()
    init_db()
    app = Flask(__name__, template_folder=str(WEBAPP_DIR / "templates"), static_folder=str(WEBAPP_DIR / "static"))
    app.config.update(SECRET_KEY=token_urlsafe(48), TRUSTED_HOSTS=['localhost', '127.0.0.1'],
                      SESSION_COOKIE_SAMESITE='Strict', MAX_CONTENT_LENGTH=32 * 1024 * 1024)

    @app.before_request
    def local_requests_only():
        if request.remote_addr != '127.0.0.1':
            abort(403)
        origin = request.headers.get('Origin')
        if origin and origin != request.host_url.rstrip('/'):
            abort(403)
        if request.headers.get('Sec-Fetch-Site') == 'cross-site':
            abort(403)

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "recent_file_options": scan_files((".xlsx", ".json"), limit=250),
            "xlsx_file_options": scan_files((".xlsx",), limit=250),
            "json_file_options": scan_files((".json",), limit=250),
        }

    @app.route("/favicon.ico")
    def favicon() -> Any:
        return redirect(url_for("static", filename="favicon.svg"))

    @app.route("/api/models")
    def api_models() -> Any:
        maybe_load_dotenv()
        provider = request.args.get("provider", "").strip().lower()
        base_url = request.args.get("base_url", "").strip()
        api_key_env = request.args.get("api_key_env", "").strip()
        try:
            if provider == "ollama":
                models = fetch_ollama_models(base_url)
            elif provider == "api":
                models = fetch_api_models(base_url, api_key_env)
            else:
                return jsonify({"error": "provider must be 'ollama' or 'api'"}), 400
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            message = f"HTTP {exc.code}: {body[:300]}" if body else f"HTTP {exc.code}"
            return jsonify({"error": message}), 502
        except (URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            return jsonify({"error": str(exc)}), 502
        return jsonify({"provider": provider, "models": models})

    @app.route("/")
    def dashboard() -> str:
        jobs = list_jobs()
        comparable = [job for job in jobs if job.get("result") and job.get("status") == "done"]
        return render_template("dashboard.html", jobs=jobs, outputs=recent_outputs(), settings=load_settings(), comparable_jobs=comparable)

    @app.route("/classificator", methods=["GET", "POST"])
    def classify_view() -> str:
        settings = load_settings()
        defaults = classificator_defaults(settings)
        if request.method == "POST":
            step = request.form.get("step", "suggest").strip().lower()
            try:
                base_values = {
                    "input": resolve_form_path(request.form.get("input", ""), request.files.get("input_upload"), bucket="classificator_input", allowed_suffixes=(".xlsx",)),
                    "classificator": resolve_form_path(request.form.get("classificator", ""), request.files.get("classificator_upload"), bucket="classificator_codes", allowed_suffixes=(".xlsx",)),
                    "suggest": resolve_form_path(request.form.get("suggest", ""), request.files.get("suggest_upload"), bucket="classificator_checkpoint", allowed_suffixes=(".json",)),
                    "training_xlsx": request.form.get("training_xlsx", defaults.get("training_xlsx", "")).strip(),
                    "eval_xlsx": resolve_form_path(request.form.get("eval_xlsx", ""), request.files.get("eval_upload"), bucket="classificator_eval", allowed_suffixes=(".xlsx",)),
                }
            except ValueError as exc:
                flash(str(exc), "error")
                return render_template("classify.html", values=defaults, settings=settings)

            if not base_values["input"]:
                flash("Please choose or upload the descriptions Excel file.", "error")
                return render_template("classify.html", values={**defaults, **base_values}, settings=settings)
            if not base_values["classificator"]:
                flash("Please choose or upload the code list Excel file.", "error")
                return render_template("classify.html", values={**defaults, **base_values}, settings=settings)

            if step == "suggest":
                form = {
                    "input": base_values["input"],
                    "classificator": base_values["classificator"],
                    "output": request.form.get("output", "").strip(),
                    "top_n": str(settings["suggest"]["top_n"]),
                    "min_score": str(settings["suggest"]["min_score"]),
                    "perfect_score": str(settings["suggest"]["perfect_score"]),
                    "perfect_gap": str(settings["suggest"]["perfect_gap"]),
                }
                title, command, metadata = build_suggest_command(form)
                form.update(metadata)
                job_id = create_job("suggest", title, command, form)
                launch_job(job_id)
                flash(f"Checkpoint job started: suggest #{job_id}", "success")
                return redirect(url_for("job_detail", job_id=job_id))

            if step == "pick":
                if not base_values["suggest"]:
                    flash("Please choose or upload the checkpoint JSON from suggest_codes.py before running final pick.", "error")
                    return render_template("classify.html", values={**defaults, **base_values}, settings=settings)
                form = {
                    "input": base_values["input"],
                    "classificator": base_values["classificator"],
                    "suggest": base_values["suggest"],
                    "training_xlsx": base_values["training_xlsx"],
                    "eval_xlsx": base_values["eval_xlsx"],
                    "provider": settings["pick"]["provider"],
                    "change_verify_provider": settings["pick"]["change_verify_provider"],
                    "model": settings["pick"]["model"],
                    "change_verify_model": settings["pick"]["change_verify_model"],
                    "base_url": settings["pick"]["base_url"],
                    "api_base_url": settings["pick"]["api_base_url"],
                    "api_key_env": settings["pick"]["api_key_env"],
                    "temperature": str(settings["pick"]["temperature"]),
                    "timeout": str(settings["pick"]["timeout"]),
                    "summary_batch": str(settings["pick"]["summary_batch"]),
                    "scan_chunk_size": str(settings["pick"]["scan_chunk_size"]),
                    "scan_top_per_chunk": str(settings["pick"]["scan_top_per_chunk"]),
                    "select_batch": str(settings["pick"]["select_batch"]),
                    "verify_batch": str(settings["pick"]["verify_batch"]),
                    "support_top_n": str(settings["pick"]["support_top_n"]),
                    "candidate_limit": str(settings["pick"]["candidate_limit"]),
                    "route_top_groups": str(settings["pick"]["route_top_groups"]),
                    "verify_threshold": str(settings["pick"]["verify_threshold"]),
                    "clarity_threshold": str(settings["pick"]["clarity_threshold"]),
                    "skip_strong_support": "on" if settings["pick"]["skip_strong_support"] else "",
                    "skip_support_score": str(settings["pick"]["skip_support_score"]),
                    "skip_support_gap": str(settings["pick"]["skip_support_gap"]),
                    "limit": str(settings["pick"].get("limit", "")),
                    "output": request.form.get("pick_output", "").strip(),
                    "cache": request.form.get("pick_cache", "").strip(),
                }
                title, command, metadata = build_pick_command(form)
                form.update(metadata)
                job_id = create_job("pick", title, command, form)
                launch_job(job_id)
                flash(f"Final pick job started: pick #{job_id}", "success")
                return redirect(url_for("job_detail", job_id=job_id))

            flash("Unknown classificator step.", "error")
            return render_template("classify.html", values={**defaults, **base_values}, settings=settings)
        return render_template("classify.html", values=defaults, settings=settings)

    @app.route("/generator", methods=["GET", "POST"])
    def generate_view() -> str:
        settings = load_settings()
        defaults = generate_defaults(settings)
        if request.method == "POST":
            try:
                provider = request.form.get("provider", settings["generate"]["provider"]).strip().lower()
                if provider not in {"none", "ollama", "api"}:
                    raise ValueError("Generator provider must be none, ollama, or api.")
                mode = request.form.get("mode", settings["generate"]["mode"]).strip().lower()
                if mode not in {"code", "no_code", "both"}:
                    raise ValueError("Output mode must be code, no_code, or both.")
                rows_per_code = max(1, to_int(request.form.get("rows_per_code", rows_per_code_value(settings["generate"])), rows_per_code_value(settings["generate"])))
                template_variants, ai_variants = split_generate_counts(rows_per_code, provider)
                form = {
                    "classificator": resolve_form_path(request.form.get("classificator", ""), request.files.get("classificator_upload"), bucket="generator_classificator", allowed_suffixes=(".xlsx",)),
                    "examples": resolve_multi_form_paths(request.form.get("examples", ""), request.files.getlist("examples_upload"), bucket="generator_examples", allowed_suffixes=(".xlsx",)),
                    "block_xlsx": "",
                    "output_dir": request.form.get("output_dir", settings["paths"].get("generate_output_dir", "generator")).strip() or "generator",
                    "mode": mode,
                    "provider": provider,
                    "rows_per_code": str(rows_per_code),
                    "ollama_base_url": request.form.get("ollama_base_url", settings["generate"]["ollama_base_url"]).strip(),
                    "ollama_model": request.form.get("ollama_model", settings["generate"]["ollama_model"]).strip(),
                    "api_base_url": request.form.get("api_base_url", settings["generate"]["api_base_url"]).strip(),
                    "api_model": request.form.get("api_model", settings["generate"]["api_model"]).strip(),
                    "api_key_env": request.form.get("api_key_env", settings["generate"]["api_key_env"]).strip(),
                    "template_variants": str(template_variants),
                    "ai_variants": str(ai_variants),
                    "style_examples": request.form.get("style_examples", str(settings["generate"]["style_examples"])).strip(),
                    "batch_size": request.form.get("batch_size", str(settings["generate"]["batch_size"])).strip(),
                    "max_codes": request.form.get("max_codes", str(settings["generate"]["max_codes"])).strip(),
                    "timeout": request.form.get("timeout", str(settings["generate"]["timeout"])).strip(),
                    "env_file": request.form.get("env_file", settings["generate"]["env_file"]).strip(),
                }
            except ValueError as exc:
                flash(str(exc), "error")
                return render_template("generate.html", values=defaults, settings=settings)

            if not form["classificator"]:
                flash("Please choose or upload the classificator Excel file.", "error")
                return render_template("generate.html", values={**defaults, **form}, settings=settings)
            if form["provider"] == "api" and not form["api_model"]:
                flash("Please select an API model before running the generator.", "error")
                return render_template("generate.html", values={**defaults, **form}, settings=settings)

            settings["paths"].update(
                {
                    "classificator": form["classificator"],
                    "examples": form["examples"],
                    "block_xlsx": form["block_xlsx"],
                    "generate_output_dir": form["output_dir"],
                }
            )
            settings["generate"].update(
                {
                    "mode": form["mode"],
                    "provider": form["provider"],
                    "ollama_base_url": form["ollama_base_url"],
                    "ollama_model": form["ollama_model"],
                    "api_base_url": form["api_base_url"],
                    "api_model": form["api_model"],
                    "api_key_env": form["api_key_env"],
                    "rows_per_code": rows_per_code,
                    "template_variants": template_variants,
                    "ai_variants": ai_variants,
                    "style_examples": form["style_examples"],
                    "batch_size": form["batch_size"],
                    "max_codes": form["max_codes"],
                    "timeout": form["timeout"],
                    "env_file": form["env_file"],
                }
            )
            save_settings(settings)

            title, command, metadata = build_generate_command(form)
            form.update(metadata)
            job_id = create_job("generate", title, command, form)
            launch_job(job_id)
            flash(f"Started data generator job #{job_id}", "success")
            return redirect(url_for("job_detail", job_id=job_id))
        return render_template("generate.html", values=defaults, settings=settings)

    @app.route("/suggest", methods=["GET", "POST"])
    def suggest_view() -> str:
        settings = load_settings()
        defaults = suggest_defaults(settings)
        if request.method == "POST":
            form = {
                "input": request.form.get("input", "").strip(),
                "classificator": request.form.get("classificator", "").strip(),
                "output": request.form.get("output", "").strip(),
                "top_n": request.form.get("top_n", "12").strip(),
                "min_score": request.form.get("min_score", "0.14").strip(),
                "perfect_score": request.form.get("perfect_score", "0.62").strip(),
                "perfect_gap": request.form.get("perfect_gap", "0.14").strip(),
            }
            title, command, metadata = build_suggest_command(form)
            form.update(metadata)
            job_id = create_job("suggest", title, command, form)
            launch_job(job_id)
            flash(f"Started suggest job #{job_id}", "success")
            return redirect(url_for("job_detail", job_id=job_id))
        return render_template("suggest.html", values=defaults, settings=settings)

    @app.route("/pick", methods=["GET", "POST"])
    def pick_view() -> str:
        settings = load_settings()
        defaults = pick_defaults(settings)
        if request.method == "POST":
            form = {
                "input": request.form.get("input", "").strip(),
                "classificator": request.form.get("classificator", "").strip(),
                "suggest": request.form.get("suggest", "").strip(),
                "training_xlsx": request.form.get("training_xlsx", "").strip(),
                "eval_xlsx": request.form.get("eval_xlsx", "").strip(),
                "provider": request.form.get("provider", "ollama").strip(),
                "change_verify_provider": request.form.get("change_verify_provider", request.form.get("provider", "ollama")).strip(),
                "model": request.form.get("model", "").strip(),
                "change_verify_model": request.form.get("change_verify_model", "").strip(),
                "base_url": request.form.get("base_url", "").strip(),
                "api_base_url": request.form.get("api_base_url", "").strip(),
                "api_key_env": request.form.get("api_key_env", "OPENAI_API_KEY").strip(),
                "temperature": request.form.get("temperature", "0.0").strip(),
                "timeout": request.form.get("timeout", "240").strip(),
                "summary_batch": request.form.get("summary_batch", "30").strip(),
                "scan_chunk_size": request.form.get("scan_chunk_size", "36").strip(),
                "scan_top_per_chunk": request.form.get("scan_top_per_chunk", "2").strip(),
                "select_batch": request.form.get("select_batch", "1").strip(),
                "verify_batch": request.form.get("verify_batch", "1").strip(),
                "support_top_n": request.form.get("support_top_n", "12").strip(),
                "candidate_limit": request.form.get("candidate_limit", "18").strip(),
                "route_top_groups": request.form.get("route_top_groups", "3").strip(),
                "verify_threshold": request.form.get("verify_threshold", "0.68").strip(),
                "clarity_threshold": request.form.get("clarity_threshold", "0.82").strip(),
                "skip_strong_support": request.form.get("skip_strong_support", ""),
                "skip_support_score": request.form.get("skip_support_score", "0.65").strip(),
                "skip_support_gap": request.form.get("skip_support_gap", "0.03").strip(),
                "limit": request.form.get("limit", "").strip(),
                "output": request.form.get("output", "").strip(),
                "cache": request.form.get("cache", "").strip(),
            }
            title, command, metadata = build_pick_command(form)
            form.update(metadata)
            job_id = create_job("pick", title, command, form)
            launch_job(job_id)
            flash(f"Started pick job #{job_id}", "success")
            return redirect(url_for("job_detail", job_id=job_id))
        return render_template("pick.html", values=defaults, settings=settings)

    @app.route("/pipeline", methods=["GET", "POST"])
    def pipeline_view() -> str:
        settings = load_settings()
        defaults = pipeline_defaults(settings)
        if request.method == "POST":
            form = {
                "classificator": request.form.get("classificator", "").strip(),
                "examples": request.form.get("examples", "").strip(),
                "block_xlsx": request.form.get("block_xlsx", "").strip(),
                "output_dir": request.form.get("output_dir", ".").strip(),
                "generate_provider": request.form.get("generate_provider", "ollama").strip(),
                "generate_ollama_base_url": request.form.get("generate_ollama_base_url", "").strip(),
                "generate_ollama_model": request.form.get("generate_ollama_model", "").strip(),
                "generate_api_base_url": request.form.get("generate_api_base_url", "").strip(),
                "generate_api_model": request.form.get("generate_api_model", "").strip(),
                "generate_api_key_env": request.form.get("generate_api_key_env", "OPENAI_API_KEY").strip(),
                "template_variants": request.form.get("template_variants", "1").strip(),
                "ai_variants": request.form.get("ai_variants", "1").strip(),
                "style_examples": request.form.get("style_examples", "3").strip(),
                "batch_size": request.form.get("batch_size", "6").strip(),
                "max_codes": request.form.get("max_codes", "").strip(),
                "generate_timeout": request.form.get("generate_timeout", "240").strip(),
                "env_file": request.form.get("env_file", ".env").strip(),
                "top_n": request.form.get("top_n", "12").strip(),
                "min_score": request.form.get("min_score", "0.14").strip(),
                "perfect_score": request.form.get("perfect_score", "0.62").strip(),
                "perfect_gap": request.form.get("perfect_gap", "0.14").strip(),
                "training_xlsx": request.form.get("training_xlsx", "").strip(),
                "pick_provider": request.form.get("pick_provider", "ollama").strip(),
                "change_verify_provider": request.form.get("change_verify_provider", request.form.get("pick_provider", "ollama")).strip(),
                "pick_model": request.form.get("pick_model", "").strip(),
                "change_verify_model": request.form.get("change_verify_model", "").strip(),
                "pick_base_url": request.form.get("pick_base_url", "").strip(),
                "pick_api_base_url": request.form.get("pick_api_base_url", "").strip(),
                "pick_api_key_env": request.form.get("pick_api_key_env", "OPENAI_API_KEY").strip(),
                "pick_temperature": request.form.get("pick_temperature", "0.0").strip(),
                "pick_timeout": request.form.get("pick_timeout", "240").strip(),
                "summary_batch": request.form.get("summary_batch", "30").strip(),
                "scan_chunk_size": request.form.get("scan_chunk_size", "36").strip(),
                "scan_top_per_chunk": request.form.get("scan_top_per_chunk", "2").strip(),
                "select_batch": request.form.get("select_batch", "1").strip(),
                "verify_batch": request.form.get("verify_batch", "1").strip(),
                "support_top_n": request.form.get("support_top_n", "12").strip(),
                "candidate_limit": request.form.get("candidate_limit", "18").strip(),
                "route_top_groups": request.form.get("route_top_groups", "3").strip(),
                "verify_threshold": request.form.get("verify_threshold", "0.68").strip(),
                "clarity_threshold": request.form.get("clarity_threshold", "0.82").strip(),
                "skip_strong_support": request.form.get("skip_strong_support", ""),
                "skip_support_score": request.form.get("skip_support_score", "0.65").strip(),
                "skip_support_gap": request.form.get("skip_support_gap", "0.03").strip(),
                "pick_limit": request.form.get("pick_limit", "").strip(),
            }
            title, command, metadata = build_pipeline_job(form)
            form.update(metadata)
            job_id = create_job("pipeline", title, command, form)
            launch_job(job_id)
            flash(f"Started pipeline job #{job_id}", "success")
            return redirect(url_for("job_detail", job_id=job_id))
        return render_template("pipeline.html", values=defaults, settings=settings)

    @app.route("/test", methods=["GET", "POST"])
    def test_view() -> str:
        settings = load_settings()
        defaults = test_defaults(settings)
        report = None
        values = dict(defaults)
        if request.method == "POST":
            try:
                values = {
                    "result_json": resolve_form_path(request.form.get("result_json", ""), request.files.get("result_upload"), bucket="test_result", allowed_suffixes=(".json",)),
                    "truth_xlsx": resolve_form_path(request.form.get("truth_xlsx", ""), request.files.get("truth_upload"), bucket="test_truth", allowed_suffixes=(".xlsx",)),
                    "truth_code_column": request.form.get("truth_code_column", "").strip(),
                }
            except ValueError as exc:
                flash(str(exc), "error")
                return render_template("test.html", values=defaults, settings=settings, report=None)

            if not values["result_json"]:
                flash("Please choose or upload the picked result JSON file.", "error")
                return render_template("test.html", values={**defaults, **values}, settings=settings, report=None)
            if not values["truth_xlsx"]:
                flash("Please choose or upload the original labeled Excel file.", "error")
                return render_template("test.html", values={**defaults, **values}, settings=settings, report=None)

            result_payload = read_json_if_exists(values["result_json"])
            if not result_payload:
                flash("Could not read the picked result JSON file.", "error")
                return render_template("test.html", values={**defaults, **values}, settings=settings, report=None)
            try:
                truth_rows = picker.load_truth_rows(resolve_any_path(values["truth_xlsx"]), None, values["truth_code_column"] or None)
                report = build_test_report(result_payload, truth_rows)
            except Exception as exc:
                flash(f"Could not build test report: {exc}", "error")
                return render_template("test.html", values={**defaults, **values}, settings=settings, report=None)
        return render_template("test.html", values=values, settings=settings, report=report)

    @app.route("/settings", methods=["GET", "POST"])
    def settings_view() -> str:
        settings = load_settings()
        if request.method == "POST":
            settings["paths"].update(
                {
                    "classificator": request.form.get("classificator", "classificator.xlsx").strip(),
                    "suggest_input": request.form.get("suggest_input", "").strip(),
                    "pick_input": request.form.get("pick_input", "").strip(),
                    "pick_suggest": request.form.get("pick_suggest", "").strip(),
                    "pick_eval": request.form.get("pick_eval", "").strip(),
                    "pick_training_xlsx": request.form.get("pick_training_xlsx", "").strip(),
                }
            )
            settings["suggest"].update(
                {
                    "top_n": request.form.get("suggest_top_n", str(settings["suggest"]["top_n"])).strip(),
                    "min_score": request.form.get("suggest_min_score", str(settings["suggest"]["min_score"])).strip(),
                    "perfect_score": request.form.get("suggest_perfect_score", str(settings["suggest"]["perfect_score"])).strip(),
                    "perfect_gap": request.form.get("suggest_perfect_gap", str(settings["suggest"]["perfect_gap"])).strip(),
                }
            )
            settings["pick"].update(
                {
                    "provider": request.form.get("pick_provider", settings["pick"]["provider"]).strip(),
                    "change_verify_provider": request.form.get("pick_change_verify_provider", settings["pick"]["change_verify_provider"]).strip(),
                    "model": request.form.get("pick_model", settings["pick"]["model"]).strip(),
                    "change_verify_model": request.form.get("pick_change_verify_model", settings["pick"]["change_verify_model"]).strip(),
                    "base_url": request.form.get("pick_base_url", settings["pick"]["base_url"]).strip(),
                    "api_base_url": request.form.get("pick_api_base_url", settings["pick"]["api_base_url"]).strip(),
                    "api_key_env": request.form.get("pick_api_key_env", settings["pick"]["api_key_env"]).strip(),
                    "temperature": request.form.get("pick_temperature", str(settings["pick"]["temperature"])).strip(),
                    "timeout": request.form.get("pick_timeout", str(settings["pick"]["timeout"])).strip(),
                    "summary_batch": request.form.get("pick_summary_batch", str(settings["pick"]["summary_batch"])).strip(),
                    "scan_chunk_size": request.form.get("pick_scan_chunk_size", str(settings["pick"]["scan_chunk_size"])).strip(),
                    "scan_top_per_chunk": request.form.get("pick_scan_top_per_chunk", str(settings["pick"]["scan_top_per_chunk"])).strip(),
                    "select_batch": request.form.get("pick_select_batch", str(settings["pick"]["select_batch"])).strip(),
                    "verify_batch": request.form.get("pick_verify_batch", str(settings["pick"]["verify_batch"])).strip(),
                    "support_top_n": request.form.get("pick_support_top_n", str(settings["pick"]["support_top_n"])).strip(),
                    "candidate_limit": request.form.get("pick_candidate_limit", str(settings["pick"]["candidate_limit"])).strip(),
                    "route_top_groups": request.form.get("pick_route_top_groups", str(settings["pick"]["route_top_groups"])).strip(),
                    "verify_threshold": request.form.get("pick_verify_threshold", str(settings["pick"]["verify_threshold"])).strip(),
                    "clarity_threshold": request.form.get("pick_clarity_threshold", str(settings["pick"]["clarity_threshold"])).strip(),
                    "skip_strong_support": normalize_bool(request.form.get("pick_skip_strong_support", "")),
                    "skip_support_score": request.form.get("pick_skip_support_score", str(settings["pick"]["skip_support_score"])).strip(),
                    "skip_support_gap": request.form.get("pick_skip_support_gap", str(settings["pick"]["skip_support_gap"])).strip(),
                    "limit": request.form.get("pick_limit", str(settings["pick"].get("limit", ""))).strip(),
                }
            )
            settings["pipeline"]["pick_limit"] = request.form.get("pipeline_pick_limit", str(settings.get("pipeline", {}).get("pick_limit", ""))).strip()
            save_settings(settings)
            flash("Settings saved", "success")
            return redirect(url_for("settings_view"))
        return render_template("settings.html", settings=settings)

    @app.route("/jobs/<int:job_id>")
    def job_detail(job_id: int) -> str:
        job = get_job(job_id)
        if not job:
            flash("Job not found", "error")
            return redirect(url_for("dashboard"))
        compare_target = next((item for item in list_jobs(100) if item["id"] != job_id and item.get("result") and item.get("status") == "done"), None)
        return render_template("job_detail.html", job=job, compare_target=compare_target)

    @app.route("/jobs/<int:job_id>/cancel", methods=["POST"])
    def cancel_job(job_id: int) -> Any:
        ok, message = cancel_job_request(job_id)
        flash(message, "success" if ok else "error")
        return redirect(url_for("job_detail", job_id=job_id))

    @app.route("/compare")
    def compare_view() -> str:
        jobs = [job for job in list_jobs(100) if job.get("result") and job.get("status") == "done"]
        left_id = request.args.get("left", type=int)
        right_id = request.args.get("right", type=int)
        if not left_id and jobs:
            left_id = jobs[0]["id"]
        if not right_id and len(jobs) > 1:
            right_id = jobs[1]["id"]
        left_job = next((job for job in jobs if job["id"] == left_id), None)
        right_job = next((job for job in jobs if job["id"] == right_id), None)
        rows = build_comparison_rows(left_job, right_job)
        return render_template("compare.html", jobs=jobs, left_job=left_job, right_job=right_job, rows=rows)

    @app.route("/files/open")
    def open_file_view() -> Any:
        raw_path = request.args.get("path", "")
        try:
            path = resolve_existing_file(raw_path)
        except FileNotFoundError:
            abort(404)
        return send_file(path, as_attachment=False, download_name=path.name)

    @app.route("/files/download")
    def download_file_view() -> Any:
        raw_path = request.args.get("path", "")
        try:
            path = resolve_existing_file(raw_path)
        except FileNotFoundError:
            abort(404)
        return send_file(path, as_attachment=True, download_name=path.name)

    @app.route("/api/jobs/<int:job_id>")
    def job_status(job_id: int) -> Any:
        job = get_job(job_id)
        if not job:
            return jsonify({"error": "not found"}), 404
        return jsonify(
            {
                "id": job["id"],
                "status": job["status"],
                "title": job["title"],
                "started_at": job["started_at"],
                "finished_at": job["finished_at"],
                "exit_code": job["exit_code"],
                "log_tail": job["log_tail"],
                "result": job["result"],
                "result_files": job.get("result_files", []),
                "can_cancel": job["status"] in {"queued", "running"},
            }
        )

    return app


maybe_load_dotenv()
app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get('LEGACY_WEBAPP_PORT', '5001'))
    app.run(host='127.0.0.1', port=port, debug=False, use_reloader=False)
