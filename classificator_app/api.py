"""REST API for programmatic access to classification and generation.

All endpoints are under /api/v1/ and require a Bearer token (API_TOKEN env).
Both JSON and multipart/form-data request bodies are supported.

Endpoints:
  GET    /api/v1/                      — API info
  GET    /api/v1/health                 — health check (no auth)
  POST   /api/v1/classify               — classify descriptions
  POST   /api/v1/generate               — generate training examples
  GET    /api/v1/jobs                   — list jobs
  GET    /api/v1/jobs/<id>              — job status + result
  POST   /api/v1/jobs/<id>/cancel       — cancel a job
  GET    /api/v1/jobs/<id>/download/<f> — download result file
  GET    /api/v1/settings               — get AI settings
  POST   /api/v1/settings               — update AI settings
  GET    /api/v1/references             — get reference file paths
  POST   /api/v1/references             — set reference file paths
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Blueprint, jsonify, request, send_file
from werkzeug.utils import secure_filename

from .excel_io import (
    ClassificatorRow,
    ExampleRow,
    TargetRow,
    read_classificator,
    read_examples,
    read_targets,
    write_predictions,
    write_code_description_predictions,
)
from .pipeline import classify_rows
from .llm import ChatLLM
from .generator import generate_examples, write_generated
from .service_data import apply_service_data, read_service_data
from .ai_settings import load_ai_settings, save_ai_settings, resolve_api_key, select_chat_settings
from . import config as _cfg
from .config import ROOT, ensure_dirs, REFERENCE_CLASSIFICATOR, REFERENCE_TRAINING


def _api_token() -> str:
    return os.environ.get("API_TOKEN", "")


def _reference_settings_path() -> Path:
    return _cfg.DATA_DIR / "references.json"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _resolve_path(path_str: str | None) -> Path | None:
    """Resolve a file path relative to project root; return None if missing or outside allowed roots."""
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    try:
        p = p.resolve()
        # security: reject paths outside allowed roots
        from .config import get_data_dir, get_upload_dir, get_result_dir
        allowed_roots = [ROOT.resolve(), get_data_dir().resolve(), get_upload_dir().resolve(), get_result_dir().resolve()]
        for root in allowed_roots:
            try:
                p.relative_to(root)
                break
            except ValueError:
                continue
        else:
            return None
    except (ValueError, OSError):
        return None
    return p if p.exists() else None


def _save_uploads(field: str) -> list[Path]:
    """Save uploaded files from a multipart request; return list of paths."""
    out: list[Path] = []
    for f in request.files.getlist(field):
        if f and f.filename:
            _cfg.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            p = _cfg.UPLOAD_DIR / secure_filename(f.filename)
            f.save(p)
            out.append(p)
    return out


def _save_single(field: str) -> Path | None:
    """Save a single uploaded file from a multipart request."""
    f = request.files.get(field)
    if f and f.filename:
        _cfg.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        p = _cfg.UPLOAD_DIR / secure_filename(f.filename)
        f.save(p)
        return p
    return None


def _current_references() -> dict[str, Any]:
    """Return current reference file state (mirrors web.py logic)."""
    default = {"classificator": True, "training": True, "classificator_path": "", "training_paths": []}
    if _reference_settings_path().exists():
        try:
            data = json.loads(_reference_settings_path().read_text())
            default.update({
                "classificator": bool(data.get("classificator", True)),
                "training": bool(data.get("training", True)),
                "classificator_path": str(data.get("classificator_path") or ""),
                "training_paths": [str(p) for p in data.get("training_paths", []) if p],
            })
        except (json.JSONDecodeError, OSError):
            pass

    custom_cls = default.get("classificator_path")
    cls_candidates = [c for c in [custom_cls, str(REFERENCE_CLASSIFICATOR), str(_cfg.UPLOAD_DIR / "classificator.xlsx")] if c]
    classificator = None
    if default.get("classificator"):
        for c in cls_candidates:
            p = _resolve_path(c)
            if p:
                classificator = p
                break

    custom_training = default.get("training_paths", [])
    training_candidates = custom_training if custom_training else [str(t) for t in REFERENCE_TRAINING]
    training = []
    if default.get("training"):
        for t in training_candidates:
            p = _resolve_path(t)
            if p:
                training.append(p)

    return {
        "classificator_path": str(classificator) if classificator else "",
        "training_paths": [str(p) for p in training],
    }


def _build_llm(provider: str | None, model: str | None = None, settings: dict | None = None) -> ChatLLM | None:
    """Build a ChatLLM from explicit params or saved settings."""
    settings = select_chat_settings({'provider': provider}, settings)
    provider = settings['provider']
    if provider == 'none':
        return None
    return ChatLLM(
        provider=provider,
        model=model or settings['ollama_model' if provider == 'ollama' else 'api_model'],
        api_base_url=settings['api_base_url'],
        api_key_env=None,
        api_key=resolve_api_key(settings),
        ollama_base_url=settings['ollama_base_url'],
    )


def _is_json_request() -> bool:
    return request.content_type and "application/json" in request.content_type


def _get_param(name: str, default: str = "") -> str:
    """Get a parameter from JSON body or form data."""
    if _is_json_request():
        body = request.get_json(silent=True) or {}
        return body.get(name, default)
    return request.form.get(name, default)


def _parse_descriptions() -> list[str]:
    """Extract descriptions from JSON body, target file path, or uploaded file."""
    if _is_json_request():
        body = request.get_json(silent=True) or {}
        descs = body.get("descriptions")
        if isinstance(descs, list):
            return [str(d).strip() for d in descs if str(d).strip()]
        target_path = _resolve_path(body.get("target_file"))
        if target_path:
            return [t.description for t in read_targets(target_path)]
        return []
    # multipart: try uploaded target_file, then form field path
    uploaded = _save_single("target_file")
    if uploaded:
        return [t.description for t in read_targets(uploaded)]
    target_path = _resolve_path(request.form.get("target_file"))
    if target_path:
        return [t.description for t in read_targets(target_path)]
    raw = request.form.get("descriptions", "")
    return [line.strip() for line in raw.splitlines() if line.strip()]


def _get_classificator_path() -> Path | None:
    """Get classificator path: uploaded file > JSON/form path > reference."""
    if _is_json_request():
        body = request.get_json(silent=True) or {}
        p = _resolve_path(body.get("classificator_file"))
        if p:
            return p
    else:
        p = _save_single("classificator_file") or _resolve_path(request.form.get("classificator_file"))
        if p:
            return p
    refs = _current_references()
    return _resolve_path(refs.get("classificator_path"))


def _get_example_paths() -> list[Path]:
    """Get example file paths: uploaded files > JSON/form paths > reference."""
    out: list[Path] = []
    if _is_json_request():
        body = request.get_json(silent=True) or {}
        paths = body.get("examples_files", [])
        if isinstance(paths, list):
            for pf in paths:
                p = _resolve_path(pf)
                if p:
                    out.append(p)
    else:
        out = _save_uploads("examples_files")
        if not out:
            for pf in request.form.get("examples_files", "").split(","):
                p = _resolve_path(pf.strip())
                if p:
                    out.append(p)
    if not out:
        refs = _current_references()
        for tp in refs.get("training_paths", []):
            p = _resolve_path(tp)
            if p:
                out.append(p)
    return out


def _get_service_data_path() -> Path | None:
    if _is_json_request():
        body = request.get_json(silent=True) or {}
        return _resolve_path(body.get("service_data_file"))
    return _save_single("service_data_file") or _resolve_path(request.form.get("service_data_file"))


def _error(message: str, status: int = 400):
    return jsonify({"error": message}), status


# ---------------------------------------------------------------------------
# classify and generate task functions (for async mode)
# ---------------------------------------------------------------------------

def _classify_task(job, classificator_path, example_paths, descriptions, llm):
    job.log(f"classificator: {classificator_path.name if classificator_path else 'none'}")
    job.log(f"examples: {', '.join(p.name for p in example_paths) or 'none'}")
    job.log(f"descriptions: {len(descriptions)}")
    classificator = read_classificator(classificator_path) if classificator_path else []
    examples: list[ExampleRow] = []
    for p in example_paths:
        job.raise_if_cancelled()
        rows = read_examples(p)
        examples += rows
        job.log(f"loaded {len(rows)} examples from {p.name}")
    job.log(f"loaded {len(classificator)} classificator rows")
    predictions = []
    for i, desc in enumerate(descriptions, start=1):
        job.raise_if_cancelled()
        pred = classify_rows([TargetRow(desc)], classificator, examples, llm=llm)[0]
        predictions.append(pred)
        job.log_row(i, len(descriptions), f"{pred['suggested_code'] or 'no code'} · {pred['status']} · {desc[:90]}")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    full_out = _cfg.RESULT_DIR / f"result_{ts}.xlsx"
    code_out = _cfg.RESULT_DIR / f"result_codes_{ts}.xlsx"
    write_predictions(full_out, predictions)
    write_code_description_predictions(code_out, predictions)
    job.add_download(full_out.name, "Full result")
    job.add_download(code_out.name, "Code result")
    job.log(f"ready: {full_out.name}, {code_out.name}")
    return {"predictions": predictions, "full_file": full_out.name, "code_file": code_out.name}


def _generate_task(job, classificator_path, example_paths, service_data_path, duplicates_per_code, llm):
    job.log(f"classificator: {classificator_path.name if classificator_path else 'none'}")
    job.log(f"examples: {', '.join(p.name for p in example_paths) or 'none'}")
    if service_data_path:
        job.log(f"service data: {service_data_path.name}")
    job.log(f"duplicates per code: {duplicates_per_code}")
    classificator = read_classificator(classificator_path) if classificator_path else []
    examples: list[ExampleRow] = []
    for p in example_paths:
        job.raise_if_cancelled()
        rows = read_examples(p)
        examples += rows
        job.log(f"loaded {len(rows)} examples from {p.name}")
    service_fragments = []
    if service_data_path:
        service_fragments = read_service_data(service_data_path)
        job.log(f"loaded {len(service_fragments)} service data fragments")
    rows = generate_examples(classificator, examples, duplicates_per_code, llm=llm, service_data=service_fragments)
    job.log(f"generated {len(rows)} examples")
    for i, row in enumerate(rows, start=1):
        job.raise_if_cancelled()
        job.log_row(i, len(rows), f"{row['code']} · {row['description'][:90]}")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    code_path = _cfg.RESULT_DIR / f"generated_with_codes_{ts}.xlsx"
    nocode_path = _cfg.RESULT_DIR / f"generated_without_codes_{ts}.xlsx"
    write_generated(code_path, nocode_path, rows)
    job.add_download(code_path.name, "Generated with codes")
    job.add_download(nocode_path.name, "Generated without codes")
    job.log(f"ready: {code_path.name}, {nocode_path.name}")
    return {"rows": rows, "with_codes_file": code_path.name, "without_codes_file": nocode_path.name}


# ---------------------------------------------------------------------------
# blueprint
# ---------------------------------------------------------------------------

def create_api_blueprint(app, jobs) -> Blueprint:
    bp = Blueprint("api", __name__, url_prefix="/api/v1")
    JOBS = jobs

    @bp.before_request
    def check_token():
        if app.testing:
            return None
        # health endpoint is open
        if request.endpoint == "api.health":
            return None
        token = _api_token()
        if not token:
            return _error("API disabled — set API_TOKEN environment variable", 403)
        auth = request.headers.get("Authorization", "")
        supplied = auth.removeprefix("Bearer ").strip() if auth.startswith("Bearer ") else ""
        if not supplied or supplied != token:
            return _error("Invalid or missing API token", 401)
        return None

    # -- info ---------------------------------------------------------------

    @bp.get("/")
    def info():
        return jsonify({
            "name": "classificator-api",
            "version": "1",
            "endpoints": [
                "POST /api/v1/classify",
                "POST /api/v1/generate",
                "GET  /api/v1/jobs",
                "GET  /api/v1/jobs/<id>",
                "POST /api/v1/jobs/<id>/cancel",
                "GET  /api/v1/jobs/<id>/download/<filename>",
                "GET  /api/v1/settings",
                "POST /api/v1/settings",
                "GET  /api/v1/references",
                "POST /api/v1/references",
            ],
        })

    @bp.get("/health")
    def health():
        return jsonify({"status": "ok"})

    # -- classify -----------------------------------------------------------

    @bp.post("/classify")
    def classify():
        ensure_dirs()
        classificator_path = _get_classificator_path()
        if not classificator_path:
            return _error("No classificator file. Upload one or set a reference.", 400)
        example_paths = _get_example_paths()
        descriptions = _parse_descriptions()
        if not descriptions:
            return _error("No descriptions provided. Use 'descriptions' array or 'target_file' path.", 400)
        use_async = _get_param("async", "false").lower() in ("true", "1", "yes")
        provider = _get_param("provider") or None
        model = _get_param("model") or None
        llm = _build_llm(provider, model)

        settings = {"title": "API classify", "descriptions": len(descriptions), "provider": provider or "default"}

        if use_async:
            job = JOBS.start("api-classify", settings,
                             lambda job: _classify_task(job, classificator_path, example_paths, descriptions, llm))
            return jsonify({"job_id": job.id, "status": "running", "poll_url": f"/api/v1/jobs/{job.id}"})

        # synchronous
        classificator = read_classificator(classificator_path)
        examples: list[ExampleRow] = []
        for p in example_paths:
            rows = read_examples(p)
            examples += rows
        predictions = []
        for desc in descriptions:
            pred = classify_rows([TargetRow(desc)], classificator, examples, llm=llm)[0]
            predictions.append(pred)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        full_out = _cfg.RESULT_DIR / f"result_{ts}.xlsx"
        code_out = _cfg.RESULT_DIR / f"result_codes_{ts}.xlsx"
        write_predictions(full_out, predictions)
        write_code_description_predictions(code_out, predictions)
        return jsonify({
            "status": "done",
            "predictions": predictions,
            "downloads": {
                "full_file": full_out.name,
                "code_file": code_out.name,
            },
        })

    # -- generate -----------------------------------------------------------

    @bp.post("/generate")
    def generate():
        ensure_dirs()
        classificator_path = _get_classificator_path()
        if not classificator_path:
            return _error("No classificator file. Upload one or set a reference.", 400)
        example_paths = _get_example_paths()
        service_data_path = _get_service_data_path()
        duplicates_per_code = int(_get_param("duplicates_per_code", "1") or 1)
        use_async = _get_param("async", "false").lower() in ("true", "1", "yes")
        provider = _get_param("provider") or None
        model = _get_param("model") or None
        llm = _build_llm(provider, model)

        settings = {
            "title": "API generate",
            "duplicates_per_code": duplicates_per_code,
            "provider": provider or "default",
        }

        if use_async:
            job = JOBS.start("api-generate", settings,
                             lambda job: _generate_task(job, classificator_path, example_paths,
                                                        service_data_path, duplicates_per_code, llm))
            return jsonify({"job_id": job.id, "status": "running", "poll_url": f"/api/v1/jobs/{job.id}"})

        # synchronous
        classificator = read_classificator(classificator_path)
        examples: list[ExampleRow] = []
        for p in example_paths:
            rows = read_examples(p)
            examples += rows
        service_fragments = read_service_data(service_data_path) if service_data_path else []
        rows = generate_examples(classificator, examples, duplicates_per_code, llm=llm, service_data=service_fragments)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        code_path = _cfg.RESULT_DIR / f"generated_with_codes_{ts}.xlsx"
        nocode_path = _cfg.RESULT_DIR / f"generated_without_codes_{ts}.xlsx"
        write_generated(code_path, nocode_path, rows)
        return jsonify({
            "status": "done",
            "rows": rows,
            "downloads": {
                "with_codes_file": code_path.name,
                "without_codes_file": nocode_path.name,
            },
        })

    # -- jobs ---------------------------------------------------------------

    @bp.get("/jobs")
    def list_jobs():
        return jsonify({"jobs": JOBS.snapshots()})

    @bp.get("/jobs/<job_id>")
    def get_job(job_id):
        return jsonify(JOBS.snapshot(job_id))

    @bp.post("/jobs/<job_id>/cancel")
    def cancel_job(job_id):
        ok = JOBS.cancel(job_id)
        return jsonify(JOBS.snapshot(job_id))

    @bp.get("/jobs/<job_id>/download/<path:filename>")
    def download_job_file(job_id, filename):
        safe = secure_filename(filename)
        p = _cfg.RESULT_DIR / safe
        if not p.exists():
            return _error("File not found", 404)
        return send_file(p, as_attachment=True, download_name=safe)

    # -- settings -----------------------------------------------------------

    @bp.get("/settings")
    def get_settings():
        return jsonify(load_ai_settings())

    @bp.post("/settings")
    def update_settings():
        if _is_json_request():
            values = request.get_json(silent=True)
            if not isinstance(values, dict):
                return _error('Expected a JSON object')
        else:
            values = request.form
        try:
            return jsonify(save_ai_settings(values))
        except ValueError as exc:
            return _error(str(exc))

    # -- references ---------------------------------------------------------

    @bp.get("/references")
    def get_references():
        return jsonify(_current_references())

    @bp.post("/references")
    def set_references():
        if _is_json_request():
            body = request.get_json(silent=True) or {}
            classificator_path = body.get("classificator_path", "")
            training_paths = body.get("training_paths", [])
        else:
            classificator_path = request.form.get("classificator_path", "")
            training_paths = [p.strip() for p in request.form.get("training_paths", "").split(",") if p.strip()]

        # validate paths exist
        cls_p = _resolve_path(classificator_path) if classificator_path else None
        train_ps = [p for p in (_resolve_path(tp) for tp in training_paths) if p]

        state = {"classificator": bool(cls_p), "training": bool(train_ps)}
        if cls_p:
            state["classificator_path"] = str(cls_p)
        if train_ps:
            state["training_paths"] = [str(p) for p in train_ps]
        _reference_settings_path().parent.mkdir(parents=True, exist_ok=True)
        _reference_settings_path().write_text(json.dumps(state, ensure_ascii=False, indent=2))
        return jsonify({
            "classificator_path": str(cls_p) if cls_p else "",
            "training_paths": [str(p) for p in train_ps],
        })

    return bp