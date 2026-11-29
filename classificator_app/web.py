from __future__ import annotations
import json
import os
from pathlib import Path
from datetime import datetime
from math import isfinite
from secrets import token_urlsafe
from urllib.error import HTTPError, URLError
from flask import Flask, render_template, request, send_file, redirect, url_for, jsonify, session
from werkzeug.security import check_password_hash
from werkzeug.utils import secure_filename
from .codex_cli import CodexCLIError, list_codex_models
from .config import ROOT, DATA_DIR, UPLOAD_DIR, RESULT_DIR, ensure_dirs, load_env, REFERENCE_CLASSIFICATOR, REFERENCE_TRAINING
from .excel_io import ClassificatorRow, ExampleRow, read_classificator, read_examples, read_coded_rows, read_prediction_rows, read_targets, write_bad_rows_report, write_code_description_predictions, write_examples, write_predictions
from .pipeline import classify_rows
from .llm import ChatLLM
from .generator import write_generated
from .service_data import apply_service_data, extract_service_data, read_service_data, write_service_data
from .evaluation import evaluate_predictions
from .training_noise import analyze_training_examples
from .jobs import JobManager
from .ai_providers import CHAT_PROVIDERS, EMBEDDING_PROVIDERS
from .ai_settings import (DEFAULT_AI_SETTINGS, REPORT_BATCH_SIZES, SUGGESTION_MODES, chat_profiles, embedding_profiles,
                          load_ai_settings, load_classification_settings, save_ai_settings, resolve_api_key,
                          resolve_embedding_key, select_chat_settings, select_embedding_settings)
from .embedding_search import EmbeddingConfigurationError, EmbeddingResponseError, validate_base_url
from .api import create_api_blueprint
from openpyxl import Workbook

JOBS = JobManager()
REFERENCE_SETTINGS_PATH = DATA_DIR / 'references.json'
AUTH_USERNAME = os.environ.get('AUTH_USERNAME', 'admin')
AUTH_PASSWORD_HASH = os.environ.get('AUTH_PASSWORD_HASH', '')


def create_app():
    load_env(); ensure_dirs()
    app=Flask(__name__, template_folder=str(ROOT/'templates'), static_folder=str(ROOT/'static'))
    app.secret_key = os.environ.get('APP_SECRET_KEY') or token_urlsafe(48)
    app.config.update(
        SESSION_COOKIE_SAMESITE='Strict',
        SESSION_COOKIE_SECURE=os.environ.get('SESSION_COOKIE_SECURE') == '1',
        MAX_CONTENT_LENGTH=32 * 1024 * 1024,
    )

    @app.before_request
    def require_login():
        if app.testing:
            return None
        endpoint = request.endpoint or ''
        if endpoint in {'login', 'static'}:
            return None
        if endpoint.startswith('api.'):
            return None
        if session.get('authenticated'):
            return None
        return redirect(url_for('login', next=request.full_path if request.query_string else request.path), code=302)

    @app.route('/login', methods=['GET', 'POST'])
    def login():
        error = ''
        if request.method == 'POST':
            username = request.form.get('username', '')
            password = request.form.get('password', '')
            if AUTH_PASSWORD_HASH and username == AUTH_USERNAME and check_password_hash(AUTH_PASSWORD_HASH, password):
                session['authenticated'] = True
                target = request.args.get('next') or url_for('index')
                if not target.startswith('/') or target.startswith('//'):
                    target = url_for('index')
                return redirect(target, code=303)
            error = 'Invalid login or password'
        return render_template('login.html', error=error)

    @app.post('/logout')
    def logout():
        session.clear()
        return redirect(url_for('login'), code=303)

    @app.get('/')
    def index():
        references = _current_references()
        page = request.args.get('page', 'classification')
        if page not in {'classification', 'generate', 'settings'}:
            page = 'classification'
        settings_context = {}
        if page == 'settings':
            settings_context = dict(defaults=_defaults(), providers=CHAT_PROVIDERS, profiles=chat_profiles(),
                                    embedding_providers=EMBEDDING_PROVIDERS, embedding_profiles=embedding_profiles(),
                                    suggestion_modes=SUGGESTION_MODES, report_batch_sizes=REPORT_BATCH_SIZES,
                                    **load_classification_settings())
        return render_template('index.html', jobs=JOBS.snapshots()[:8], references=references,
                               page=page, **settings_context)

    @app.post('/settings/ai')
    def save_ai_settings_route():
        mode = request.form.get('suggest_mode')
        if mode is not None and mode not in SUGGESTION_MODES:
            return 'Unknown suggestion mode', 400
        batch_size = request.form.get('report_batch_size', type=int)
        if 'report_batch_size' in request.form and batch_size not in REPORT_BATCH_SIZES:
            return 'Unknown report batch size', 400
        save_ai_settings({
            'provider': request.form.get('provider'),
            'api_base_url': request.form.get('api_base_url'),
            'api_model': request.form.get('model', request.form.get('api_model')),
            'api_key': request.form.get('api_key'),
            'api_key_env': request.form.get('api_key_env'),
            'ollama_base_url': request.form.get('ollama_base_url'),
            'ollama_model': request.form.get('ollama_model'),
            'embedding_enabled': request.form.get('embedding_enabled'),
            'embedding_backend': request.form.get('embedding_backend') or None,
            'embedding_base_url': request.form.get('embedding_base_url'),
            'embedding_model': request.form.get('embedding_model'),
            'embedding_api_key_env': request.form.get('embedding_api_key_env'),
            'embedding_api_key': request.form.get('embedding_api_key'),
            'embedding_clear_key': request.form.get('embedding_clear_key'),
            'confidence_threshold': request.form.get('confidence_threshold') or None,
            'example_boost': request.form.get('example_boost') or None,
            'max_candidates': request.form.get('max_candidates') or None,
            'embedding_min_similarity': request.form.get('embedding_min_similarity') or None,
            'embedding_max_candidates': request.form.get('embedding_max_candidates') or None,
        }, suggest_mode=mode, report_batch_size=batch_size)
        return redirect(url_for('index', page='settings'))

    @app.post('/settings/ai/test')
    def test_ai_settings_route():
        result = _test_ai_connection(request.form)
        return jsonify(result)

    @app.post('/settings/codex/models')
    def codex_models_route():
        try:
            return jsonify(ok=True, **list_codex_models())
        except CodexCLIError as exc:
            return jsonify(ok=False, message=str(exc)), 503

    @app.post('/settings/embedding/test')
    def test_embedding_settings_route():
        return jsonify(_test_embedding_search(request.form))

    @app.post('/jobs/clear')
    def clear_jobs():
        JOBS.clear_recent()
        return redirect(url_for('index'), code=303)

    @app.get('/templates/<name>')
    def download_template(name):
        if name == 'classificator.xlsx':
            path = _write_template_xlsx('classificator.xlsx', ['category', 'describing', 'note'], [['A001', 'Water leak', 'Plumbing']])
        elif name == 'input.xlsx':
            path = _write_template_xlsx('input.xlsx', ['description'], [['Pipe leaking under sink']])
        elif name == 'expert.xlsx':
            path = _write_template_xlsx('expert.xlsx', ['code', 'description'], [['A001', 'Pipe leaking under sink']])
        else:
            return ('not found', 404)
        return send_file(path, as_attachment=True, download_name=name)

    @app.post('/references/save')
    def save_references():
        target = request.form.get('target', '')
        _save_reference(target)
        return redirect(url_for('index', page='settings'), code=303)

    @app.post('/references/clear')
    def clear_references():
        target = request.form.get('target', '')
        _clear_reference(target)
        return redirect(url_for('index', page='settings'), code=303)

    @app.post('/training/clean')
    def clean_training_examples():
        ensure_dirs(); ts=datetime.now().strftime('%Y%m%d_%H%M%S')
        references = _current_references()
        classificator_path=_save_optional('classificator_file') or references.get('classificator_path')
        example_paths=_save_many('clean_example_files')
        if not example_paths:
            raise ValueError('clean_example_files is required')
        settings={
            'title': 'Merge examples',
            'classificator': str(classificator_path) if classificator_path else 'none',
            'examples': [str(p) for p in example_paths],
            'reduce_noise': True,
        }

        def task(job):
            job.log(f"classificator: {Path(classificator_path).name if classificator_path else 'none'}")
            job.log(f"examples: {', '.join(Path(p).name for p in example_paths) or 'none'}")
            classificator=read_classificator(classificator_path) if classificator_path else []
            examples=[]
            for p in example_paths:
                job.raise_if_cancelled()
                rows=read_examples(p)
                examples += rows
                job.log(f"loaded {len(rows)} examples from {Path(p).name}")
            report, cleaned = analyze_training_examples(examples, classificator)
            job.log(f"problems identified: {report['problems']}")
            focus = ', '.join(str(row['row']) for row in report['focus_rows'][:20]) or 'none'
            job.log(f"focus rows: {focus}")
            cleaned_out=RESULT_DIR/f'cleaned_examples_{ts}.xlsx'
            report_out=RESULT_DIR/f'bad_rows_report_{ts}.xlsx'
            write_examples(cleaned_out, cleaned)
            write_bad_rows_report(report_out, report['focus_rows'])
            job.add_download(cleaned_out.name, 'Download cleaned examples')
            job.add_download(report_out.name, 'Download bad rows report')
            job.log(f"ready to download: {cleaned_out.name}, {report_out.name}")
            result = dict(report)
            result['clean_file'] = cleaned_out.name
            result['report_file'] = report_out.name
            return result

        job=JOBS.start('training-clean', settings, task)
        return redirect(url_for('job_page', job_id=job.id))

    @app.post('/run')
    def run():
        ensure_dirs(); ts=datetime.now().strftime('%Y%m%d_%H%M%S')
        references = _current_references()
        classificator_path=_save_or_ref('classificator_file', references.get('classificator_path'))
        classification = load_classification_settings()
        mode = classification['suggest_mode']
        batch_size = classification['report_batch_size']
        example_paths = [] if mode == 'all_candidates' else (_save_many('example_files') or references.get('training_paths', []))
        target_path=_save_required('target_file')
        settings=_settings('Suggest codes', classificator_path, example_paths, target_path=target_path)
        settings['suggest_mode'] = mode
        if mode == 'all_candidates':
            settings['report_batch_size'] = batch_size
        llm = _make_llm_from_settings(settings)

        def task(job):
            job.log(f"classificator: {Path(classificator_path).name}")
            job.log(f"examples: {', '.join(Path(p).name for p in example_paths) or 'none'}")
            job.log(f"target: {Path(target_path).name}")
            job.log(f"model: {settings['llm']}")
            classificator=read_classificator(classificator_path, official_only=mode in {'pilot18', 'pilot24'})
            examples=[]
            for p in example_paths:
                job.raise_if_cancelled()
                if Path(p).exists():
                    rows=read_examples(p); examples += rows; job.log(f"loaded {len(rows)} examples from {Path(p).name}")
            targets=read_targets(target_path)
            job.log(f"loaded {len(classificator)} classificator rows and {len(targets)} rows to suggest")
            all_candidates = None
            if mode == 'all_candidates':
                from .evidence import AllCandidatesMatcher
                matcher = AllCandidatesMatcher(classificator)
                all_candidates = matcher.cards
                size = len(json.dumps(all_candidates, ensure_ascii=False, separators=(',', ':')))
                job.log(f'All candidates: {len(all_candidates)} codes ({size} JSON characters) per AI request, '
                        f'up to {batch_size} reports; no filtering or expert examples.')
                predictions = _suggest_all_candidates(job, targets, matcher, llm, batch_size)
            else:
                runner = _classify_job_rows if mode == 'classic' else _evidence_job_rows
                predictions = runner(job, targets, classificator, examples, llm, settings)
            suffix = ts if mode == 'classic' else f'{ts}_{mode}_{job.id}'
            full_out=RESULT_DIR/f'result_{suffix}.xlsx'
            code_out=RESULT_DIR/f'result_codes_{suffix}.xlsx'
            write_predictions(full_out, predictions, all_candidates=all_candidates)
            write_code_description_predictions(code_out, predictions)
            job.add_download(full_out.name, 'Download full result')
            job.add_download(code_out.name, 'Download code result')
            job.log(f"ready to download: {full_out.name}, {code_out.name}")
            return {'rows': len(predictions), 'full_file': full_out.name, 'code_file': code_out.name}

        job=JOBS.start('suggest', settings, task)
        return redirect(url_for('job_page', job_id=job.id))

    @app.post('/generate')
    def generate():
        ensure_dirs(); ts=datetime.now().strftime('%Y%m%d_%H%M%S')
        references = _current_references()
        classificator_path=_save_or_ref('classificator_file', references.get('classificator_path'))
        example_paths=_save_many('example_files')
        service_data_path=_save_optional('service_data_file')
        duplicates_per_code=max(1, int(request.form.get('duplicates_per_code') or 1))
        settings=_settings('Generate examples', classificator_path, example_paths, duplicates_per_code=duplicates_per_code)
        llm = _make_llm_from_settings(settings)
        if service_data_path:
            settings['files']['service_data'] = Path(service_data_path).name

        def task(job):
            from .generator import generate_template_examples, complete_generated_rows
            job.log(f"classificator: {Path(classificator_path).name}")
            job.log(f"examples: {', '.join(Path(p).name for p in example_paths) or 'none'}")
            if service_data_path:
                job.log(f"service data: {Path(service_data_path).name}")
            else:
                job.log("service data: none")
            job.log(f"duplicates per code: {duplicates_per_code}")
            job.log(f"model: {settings['llm']}")
            classificator=read_classificator(classificator_path)
            examples=[]
            for p in example_paths:
                job.raise_if_cancelled()
                if Path(p).exists():
                    rows=read_examples(p); examples += rows; job.log(f"loaded {len(rows)} examples from {Path(p).name}")
            service_fragments=[]
            if service_data_path:
                service_fragments=read_service_data(service_data_path)
                job.log(f"loaded {len(service_fragments)} service data fragments")
            rows=[]
            if llm:
                job.log('asking LLM to generate examples')
                try:
                    rows=llm.generate_examples(classificator, examples, duplicates_per_code, progress=job.log, cancelled=job.cancelled)
                    rows=complete_generated_rows(classificator, examples, duplicates_per_code, rows)
                    job.log(f'LLM returned {len(rows)} clean examples')
                except Exception as exc:
                    job.raise_if_cancelled()
                    job.log(f'LLM generation failed, using template fallback: {exc.__class__.__name__}')
            job.raise_if_cancelled()
            if not rows:
                rows=generate_template_examples(classificator, examples, duplicates_per_code)
                job.log(f'template generated {len(rows)} examples')
            if service_fragments:
                rows=apply_service_data(rows, service_fragments)
                job.log('applied service data to generated descriptions')
            for i,row in enumerate(rows, start=1):
                job.raise_if_cancelled()
                job.log_row(i, len(rows), f"{row['code']} · {row['description'][:90]}")
            code=RESULT_DIR/f'generated_with_codes_{ts}.xlsx'; nocode=RESULT_DIR/f'generated_without_codes_{ts}.xlsx'
            write_generated(code, nocode, rows)
            job.add_download(code.name, 'Download generated with codes')
            job.add_download(nocode.name, 'Download no-code test file')
            job.log(f"ready to download: {code.name}, {nocode.name}")
            return {'rows': len(rows), 'file': code.name}

        job=JOBS.start('generate', settings, task)
        return redirect(url_for('job_page', job_id=job.id))

    @app.post('/service-data')
    def separate_service_data():
        ensure_dirs(); ts=datetime.now().strftime('%Y%m%d_%H%M%S')
        references = _current_references()
        classificator_path=_save_or_ref('classificator_file', references.get('classificator_path'))
        service_expert_path=_save_required('service_expert_file')
        clean_examples_path=_save_optional('clean_examples_file')
        settings=_settings('Separate service data', classificator_path, [])
        llm = _make_llm_from_settings(settings)
        settings['files']['service_expert'] = Path(service_expert_path).name
        if clean_examples_path:
            settings['files']['clean_examples'] = Path(clean_examples_path).name

        def task(job):
            job.log(f"classificator: {Path(classificator_path).name}")
            job.log(f"expert: {Path(service_expert_path).name}")
            if clean_examples_path:
                job.log(f"clean examples: {Path(clean_examples_path).name}")
            else:
                job.log("clean examples: none")
            job.log(f"model: {settings['llm']}")
            classificator=read_classificator(classificator_path)
            expert_rows=read_examples(service_expert_path)
            clean_rows=read_examples(clean_examples_path) if clean_examples_path else []
            job.log(f"loaded {len(classificator)} classificator rows, {len(expert_rows)} expert rows, {len(clean_rows)} clean examples")
            if llm and hasattr(llm, 'extract_service_data'):
                job.log('asking LLM to separate service data')
                try:
                    if hasattr(llm, 'timeout'):
                        llm.timeout=min(int(getattr(llm, 'timeout') or 120), 30)
                    if hasattr(llm, 'service_batch_size'):
                        llm.service_batch_size=min(int(getattr(llm, 'service_batch_size') or 20), 20)
                    fragments=llm.extract_service_data(classificator, expert_rows, clean_rows, progress=job.log, cancelled=job.cancelled)
                except Exception as exc:
                    job.raise_if_cancelled()
                    job.log(f'LLM service-data extraction failed: {exc}')
                    job.log('using deterministic fallback for service data')
                    fragments=extract_service_data(expert_rows, clean_rows)
            else:
                job.log('separating service data with deterministic fallback')
                fragments=extract_service_data(expert_rows, clean_rows)
            job.raise_if_cancelled()
            service_out=RESULT_DIR/f'service_data_{ts}.xlsx'
            write_service_data(service_out, fragments)
            job.add_download(service_out.name, 'Download service data')
            job.log(f"ready to download: {service_out.name}")
            return {'rows': len(fragments), 'file': service_out.name}

        job=JOBS.start('service-data', settings, task)
        return redirect(url_for('job_page', job_id=job.id))

    @app.post('/test')
    def test_quality():
        references = _current_references()
        expected_path=_save_required('expected_file')
        predicted_path=_save_required('predicted_file')
        settings=_settings('Check quality', references.get('classificator_path') or expected_path, references.get('training_paths', []))
        llm = _make_llm_from_settings(settings)
        settings['files'].update({'expected':Path(expected_path).name,'predicted':Path(predicted_path).name})

        def task(job):
            job.log(f"expected: {Path(expected_path).name}")
            job.log(f"predicted: {Path(predicted_path).name}")
            expected=[{'code':e.code,'description':e.description} for e in read_coded_rows(expected_path)]
            if not expected:
                raise ValueError('Expected file must contain a code column')
            predicted = read_prediction_rows(predicted_path)
            if predicted is not None:
                job.log(f"loaded {len(expected)} expected rows and {len(predicted)} predicted rows")
            else:
                targets=read_targets(predicted_path)
                job.log(f"loaded {len(expected)} expected rows and {len(targets)} no-code rows")
                classificator_path = references.get('classificator_path')
                if classificator_path:
                    classificator=read_classificator(classificator_path)
                    examples=[]
                    for p in references.get('training_paths', []):
                        job.raise_if_cancelled()
                        if Path(p).exists():
                            examples += read_examples(p)
                else:
                    classificator=[ClassificatorRow(row['code'], row['description']) for row in expected]
                    examples=[ExampleRow(row['code'], row['description']) for row in expected]
                    job.log('no classificator reference; using expected coded rows as comparison key')
                predicted = _classify_job_rows(job, targets, classificator, examples, llm, settings)
                job.log(f"classified {len(predicted)} no-code rows")
            report=evaluate_predictions(expected, predicted)
            for i,row in enumerate(report['wrong_rows'][:100], start=1):
                job.raise_if_cancelled()
                job.log_row(i, len(report['wrong_rows']), f"expected {row['expected_code']}, got {row['suggested_code']} · {row['description'][:80]}")
            job.log(f"accuracy: {report['accuracy']:.1%} ({report['correct']}/{report['total']})")
            return report

        job=JOBS.start('quality', settings, task)
        return redirect(url_for('job_page', job_id=job.id))

    @app.get('/jobs/<job_id>')
    def job_page(job_id):
        return render_template('job.html', job=JOBS.snapshot(job_id))

    @app.get('/jobs/<job_id>.json')
    def job_status(job_id):
        return jsonify(JOBS.snapshot(job_id))

    @app.post('/jobs/<job_id>/cancel')
    def cancel_job(job_id):
        JOBS.cancel(job_id)
        if request.headers.get('Accept') == 'application/json':
            return jsonify(JOBS.snapshot(job_id))
        return redirect(url_for('job_page', job_id=job_id))

    @app.get('/download/<name>')
    def download(name):
        return send_file(RESULT_DIR/secure_filename(name), as_attachment=True)

    app.register_blueprint(create_api_blueprint(app, JOBS))

    return app


def _defaults():
    return load_ai_settings()

def _reference_state():
    default = {'classificator': True, 'training': True, 'classificator_path': '', 'training_paths': []}
    if not REFERENCE_SETTINGS_PATH.exists():
        return default
    try:
        data = json.loads(REFERENCE_SETTINGS_PATH.read_text())
    except Exception:
        return default
    default.update({
        'classificator': bool(data.get('classificator', True)),
        'training': bool(data.get('training', True)),
        'classificator_path': str(data.get('classificator_path') or ''),
        'training_paths': [str(p) for p in data.get('training_paths', []) if p],
    })
    return default

def _save_reference_state(state):
    REFERENCE_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE_SETTINGS_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2))

def _existing_reference(candidates):
    for path in candidates:
        p = Path(path)
        if p.exists():
            return p
    return None


def _existing_training_references(candidates=None):
    paths = candidates if candidates is not None else list(REFERENCE_TRAINING) + [UPLOAD_DIR / 'training_dataset_1.xlsx', UPLOAD_DIR / 'training_dataset_2.xlsx']
    return [Path(p) for p in paths if Path(p).exists()]


def _current_references():
    state = _reference_state()
    custom_classificator = state.get('classificator_path')
    classificator_candidates = [custom_classificator, REFERENCE_CLASSIFICATOR, UPLOAD_DIR / 'classificator.xlsx']
    classificator = _existing_reference([p for p in classificator_candidates if p]) if state.get('classificator') else None
    custom_training = state.get('training_paths', [])
    training = _existing_training_references(custom_training) if custom_training and state.get('training') else (_existing_training_references() if state.get('training') else [])
    return {
        'classificator': str(classificator) if classificator else '',
        'classificator_path': classificator,
        'training': [str(p) for p in training],
        'training_paths': training,
        'has_classificator': bool(classificator),
        'has_training': bool(training),
    }

def _store_reference_file(file_storage):
    if not file_storage or not file_storage.filename:
        return None
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / secure_filename(file_storage.filename)
    file_storage.save(path)
    return path


def _save_reference(target):
    state = _reference_state()
    if target == 'classificator':
        path = _store_reference_file(request.files.get('classificator_file'))
        if path:
            state['classificator'] = True
            state['classificator_path'] = str(path)
    elif target == 'training':
        paths = []
        for uploaded in request.files.getlist('training_files'):
            path = _store_reference_file(uploaded)
            if path:
                paths.append(str(path))
        if paths:
            state['training'] = True
            state['training_paths'] = paths
    _save_reference_state(state)


def _clear_reference(target):
    state = _reference_state()
    if target == 'classificator':
        state['classificator'] = False
    elif target == 'training':
        state['training'] = False
    _save_reference_state(state)

def _settings(title, classificator_path, example_paths, target_path=None, duplicates_per_code=None):
    defaults = _defaults()
    provider = defaults['provider']
    model = defaults['ollama_model'] if provider == 'ollama' else defaults['api_model']
    label = 'API' if provider == 'api' else CHAT_PROVIDERS[provider].label if provider != 'none' else ''
    fields = ('provider', 'api_base_url', 'api_model', 'api_key_env', 'ollama_base_url', 'ollama_model',
              'embedding_enabled', 'embedding_backend', 'embedding_base_url', 'embedding_model', 'embedding_api_key_env',
              'confidence_threshold', 'example_boost', 'max_candidates', 'embedding_min_similarity',
              'embedding_max_candidates')
    settings={
        'title': title,
        **{field: defaults.get(field, DEFAULT_AI_SETTINGS[field]) for field in fields},
        'llm': (f'{label} · {model}' if model else label) if label else 'No AI',
        'files': {
            'classificator': Path(classificator_path).name,
            'examples': [Path(p).name for p in example_paths],
        }
    }
    if target_path: settings['files']['target'] = Path(target_path).name
    if duplicates_per_code is not None: settings['duplicates_per_code'] = duplicates_per_code
    return settings

def _test_chat_key(settings, values):
    if settings['provider'] in {'ollama', 'codex_cli'}:
        return ''
    explicit_provider = values.get('provider') == settings['provider']
    override = str(values.get('api_key') or '').strip()
    if explicit_provider and override and '•' not in override:
        return override
    if key := resolve_api_key(settings):
        return key
    # A new endpoint can be tested before saving when the form explicitly names the key to use.
    env_name = str(values.get('api_key_env') or '').strip()
    return os.environ.get(env_name, '') if explicit_provider and env_name else ''


def _make_llm_from_settings(settings, *, api_key=None, timeout=120):
    provider = settings['provider']
    if provider == 'none':
        return None
    model = settings['ollama_model'] if provider == 'ollama' else settings['api_model']
    return ChatLLM(provider=provider, model=model, api_base_url=settings['api_base_url'], api_key_env=None,
                   api_key=resolve_api_key(settings) if api_key is None else api_key,
                   ollama_base_url=settings['ollama_base_url'], timeout=timeout)

def _num(settings, key, default, cast):
    """Parse a tunable setting; fall back to default on blank/invalid input."""
    raw = settings.get(key, default)
    try:
        return cast(str(raw).replace(',', '.').strip())
    except (TypeError, ValueError):
        return cast(default)


def _tuning(settings):
    return {
        'auto_threshold': min(max(_num(settings, 'confidence_threshold', '0.72', float), 0.0), 1.0),
        'example_boost': max(_num(settings, 'example_boost', '1.25', float), 1.0),
        'max_candidates': max(_num(settings, 'max_candidates', '12', int), 1),
        'embedding_budget': max(_num(settings, 'embedding_max_candidates', '6', int), 0),
    }


def _embeddings_enabled(settings):
    return str(settings.get('embedding_enabled', 'false')).lower() in ('true', '1', 'yes', 'on')


def _make_embedder(settings, *, db_path=None, form=None):
    if not _embeddings_enabled(settings):
        return None
    min_sim = _num(settings, 'embedding_min_similarity', '0.35', float)
    min_sim = min(max(min_sim, 0.0), 1.0) if isfinite(min_sim) else 0.35
    backend = settings['embedding_backend']
    preset = EMBEDDING_PROVIDERS[backend]
    model = settings.get('embedding_model', '')
    if preset.protocol == 'fastembed':
        from .vector_store import PersistentEmbeddingSearch
        return PersistentEmbeddingSearch(model=model or preset.model, min_similarity=min_sim, db_path=db_path)

    from .embedding_search import CompatibleEmbeddingSearch, EmbeddingSearch
    url = settings.get('embedding_base_url', '')
    if not url or not model:
        raise EmbeddingConfigurationError('Enter an embedding URL and model.')
    validate_base_url(url)
    options = {'base_url': url, 'model': model, 'min_similarity': min_sim}
    if preset.protocol == 'embeddings':
        key = resolve_embedding_key(settings, form)
        if not key and settings.get('embedding_api_key_env'):
            raise EmbeddingConfigurationError('The embedding API key environment variable is empty. Paste a key or set the variable on the server.')
        if preset.needs_key and not key:
            raise EmbeddingConfigurationError('Paste an embedding API key or set its environment variable.')
        return CompatibleEmbeddingSearch(api_key=key, **options)
    return EmbeddingSearch(**options)


def _embedding_problem(exc, backend):
    if isinstance(exc, HTTPError):
        code = exc.code
        if code in (401, 403):
            message = 'The embedding API key was rejected or lacks access to this model.'
        elif code in (402, 429):
            quota_error = ''
            if exc.fp is not None:
                try:
                    error = json.loads(exc.read(8192)).get('error', {})
                    quota_error = error.get('code') or error.get('type', '') if isinstance(error, dict) else ''
                except (ValueError, AttributeError, OSError):
                    pass
            message = ('Embedding API quota or credits are exhausted. Check billing.' if code == 402 or quota_error == 'insufficient_quota'
                       else 'The provider rate-limited embedding requests. Wait and retry, or check quota.')
        elif code in (400, 404, 405, 422):
            message = ('Check the Ollama URL and installed model.' if backend == 'ollama'
                       else 'Check the embedding base URL and model ID. The endpoint must support /embeddings.')
        else:
            message = 'The embedding service returned an error. Check its status and retry.'
        return message, f'HTTP {code}'
    if isinstance(exc, (EmbeddingConfigurationError, EmbeddingResponseError)):
        return str(exc), None
    if isinstance(exc, ImportError) and backend == 'fastembed':
        return 'FastEmbed dependencies are missing. Run with --extra embeddings.', None
    if isinstance(exc, (URLError, TimeoutError)):
        return 'Could not reach the embedding service. Check its URL and status.', None
    if isinstance(exc, json.JSONDecodeError):
        return 'The endpoint returned invalid JSON. Check the embedding base URL.', None
    return 'Embedding search test failed.', type(exc).__name__


def _suggest_each(job, targets, suggest):
    predictions = []
    for i, target in enumerate(targets, 1):
        job.raise_if_cancelled()
        pred = suggest(target.description)
        job.raise_if_cancelled()
        predictions.append(pred)
        job.log_row(i, len(targets), f"{pred['suggested_code'] or 'no code'} · {pred['status']} · {target.description[:90]}")
    return predictions


def _suggest_all_candidates(job, targets, matcher, llm, batch_size):
    if batch_size == 1 or llm is None or not matcher.cards:
        return _suggest_each(job, targets, lambda text: matcher.suggest(text, llm, cancelled=job.cancelled))

    predictions = []
    for offset in range(0, len(targets), batch_size):
        job.raise_if_cancelled()
        reports = [{'row_id': i, 'description': target.description}
                   for i, target in enumerate(targets[offset:offset + batch_size], offset + 1)]
        job.log(f'AI batch: reports {offset + 1}–{offset + len(reports)} of {len(targets)}')
        batch = matcher.suggest_batch(reports, llm, cancelled=job.cancelled, progress=job.log)
        job.raise_if_cancelled()
        predictions.extend(batch)
        for i, pred in enumerate(batch, offset + 1):
            job.log_row(i, len(targets), f"{pred['suggested_code'] or 'no code'} · {pred['status']} · {pred['description'][:90]}")
    return predictions


def _evidence_job_rows(job, targets, classificator, examples, llm, settings):
    from .evidence import EvidenceMatcher

    extra = 3 if settings['suggest_mode'] == 'pilot18' else 6
    matcher = EvidenceMatcher(classificator, extra)
    verified = [row for row in examples if row.code in matcher.definitions]
    job.log(f'Evidence pilot: 12 keyword + {extra} definition + {extra} expert codes. Only unique exact matches bypass AI.')
    if not verified:
        job.log('No usable expert examples; the expert example search is unavailable.')
    if len(verified) != len(examples):
        job.log(f'Ignored {len(examples) - len(verified)} examples without an active codebook definition.')
    enabled = _embeddings_enabled(settings) and _tuning(settings)['embedding_budget'] > 0
    if not enabled:
        job.log('Embedding search disabled or budget zero; using keyword search only.')
    elif settings['embedding_backend'] != 'fastembed':
        enabled = False
        job.log('The pilot uses local FastEmbed only. Select it in Settings; using keyword search only.')
    embedder = None

    def semantic(description):
        nonlocal embedder, enabled
        if not enabled:
            return [], []
        try:
            if embedder is None:
                embedder = _make_embedder(settings)
                job.log(f'Local semantic search: {embedder.model}')
                embedder.warmup(classificator, verified, progress=job.log, cancelled=job.cancelled, all_definitions=True)
            return embedder.find_evidence(description)
        except Exception as exc:
            job.raise_if_cancelled()
            message, detail = _embedding_problem(exc, 'fastembed')
            job.log(f'Embedding search unavailable: {message} {detail or ""} Continuing with keywords only.')
            enabled = False
            return [], []

    try:
        return _suggest_each(job, targets, lambda text: matcher.suggest(text, llm, semantic, cancelled=job.cancelled))
    finally:
        if embedder is not None:
            embedder.close()


def _classify_job_rows(job, targets, classificator, examples, llm, settings):
    tuning = _tuning(settings)
    backend = settings['embedding_backend']
    embedder = active_embedder = None

    def embedding_failed(exc):
        nonlocal active_embedder
        job.raise_if_cancelled()
        message, detail = _embedding_problem(exc, backend)
        job.log(f'Embedding search unavailable: {message} {f"({detail}) " if detail else ""}Continuing without embeddings.')
        active_embedder = None

    try:
        if not _embeddings_enabled(settings):
            job.log('embedding: disabled')
        elif tuning['embedding_budget'] == 0:
            job.log('Embedding search skipped: embedding extra candidates is set to 0.')
        else:
            try:
                embedder = _make_embedder(settings)
                job.log(f'embedding: {backend} · {embedder.model}')
                embedder.warmup(classificator, examples, progress=job.log, cancelled=job.cancelled, strict=True)
                active_embedder = embedder
                job.log('embedding warmup complete')
            except Exception as exc:
                embedding_failed(exc)
        job.log(f"tuning: threshold={tuning['auto_threshold']} boost={tuning['example_boost']} candidates={tuning['max_candidates']}(+{tuning['embedding_budget']})")
        predictions = []
        for i, target in enumerate(targets, start=1):
            job.raise_if_cancelled()
            pred = classify_rows([target], classificator, examples, llm=llm, embedder=active_embedder,
                                 embedding_error=embedding_failed, **tuning)[0]
            predictions.append(pred)
            job.log_row(i, len(targets), f"{pred['suggested_code'] or 'no code'} · {pred['status']} · {target.description[:90]}")
        return predictions
    finally:
        if hasattr(embedder, 'close'):
            embedder.close()


def _test_embedding_search(values):
    # Use fictional examples and a temporary index, never saved user references.
    from make_demo import DEMO

    try:
        settings = select_embedding_settings(values)
    except ValueError:
        return {'ok': False, 'connection_ok': False, 'message': 'Unknown embedding backend.'}
    settings['embedding_enabled'] = 'true'
    backend = settings['embedding_backend']
    query = 'A joint in the compressed gas line is leaking'
    expected = 'M02'
    examples = [ExampleRow(*row) for row in DEMO['expert.xlsx'][1:]]
    embedder = None
    info = {'provider': EMBEDDING_PROVIDERS[backend].label, 'model': settings['embedding_model']}
    try:
        embedder = _make_embedder(settings, db_path=':memory:', form=values)
        hits = embedder.find_embedding_candidates(query, [], examples, top_n=3, strict=True)
        ok = bool(hits and hits[0].code == expected)
        if not hits:
            message = 'No demo matches met the similarity threshold.'
        elif ok:
            message = 'Embedding search found the expected example.'
        else:
            message = 'Embedding search returned a different top match.'
        return {
            **info, 'ok': ok, 'connection_ok': True, 'message': message, 'query': query,
            'expected_code': expected, 'model': embedder.model, 'threshold': embedder.min_similarity,
            'matches': [{'code': hit.code, 'text': hit.text, 'score': hit.score} for hit in hits],
        }
    except Exception as exc:
        message, detail = _embedding_problem(exc, backend)
        return {**info, 'ok': False, 'connection_ok': False, 'message': message, 'error_type': detail}
    finally:
        if hasattr(embedder, 'close'):
            embedder.close()


def _test_ai_connection(values):
    settings = select_chat_settings(values, _defaults())
    provider = settings['provider']
    if provider == 'none':
        return {'ok': False, 'message': 'No AI selected'}
    model = settings['ollama_model'] if provider == 'ollama' else settings['api_model']
    if not model and provider != 'codex_cli':
        return {'ok': False, 'message': 'Model is empty'}
    if provider not in {'ollama', 'codex_cli'} and not settings['api_base_url']:
        return {'ok': False, 'message': 'API base URL is empty'}
    key = _test_chat_key(settings, values)
    if CHAT_PROVIDERS[provider].needs_key and not key:
        return {'ok': False, 'message': 'API key is empty'}
    try:
        llm = _make_llm_from_settings(settings, api_key=key, timeout=90 if provider == 'codex_cli' else 30)
        response = llm.choose_code('test description', [{'code': 'TEST', 'text': 'test category'}])
        if isinstance(response, dict) and response.get('code') == 'TEST':
            return {'ok': True, 'message': 'AI response OK'}
        return {'ok': False, 'message': 'AI did not return the expected test code.'}
    except CodexCLIError as exc:
        return {'ok': False, 'message': str(exc)}
    except HTTPError as exc:
        return {'ok': False, 'message': f'AI test failed: HTTP {exc.code}'}
    except Exception as exc:
        return {'ok': False, 'message': f'AI test failed: {exc.__class__.__name__}'}


def _save_or_ref(field, ref):
    f=request.files.get(field)
    if f and f.filename:
        p=UPLOAD_DIR/secure_filename(f.filename); f.save(p); return p
    if not ref:
        raise ValueError(f'{field} is required')
    return ref

def _save_many(field):
    out=[]
    for f in request.files.getlist(field):
        if f and f.filename:
            p=UPLOAD_DIR/secure_filename(f.filename); f.save(p); out.append(p)
    return out

def _save_optional(field):
    f=request.files.get(field)
    if f and f.filename:
        p=UPLOAD_DIR/secure_filename(f.filename); f.save(p); return p
    return None


def _write_template_xlsx(name: str, headers: list[str], rows: list[list[str]]) -> Path:
    path = RESULT_DIR / secure_filename(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = 'template'
    ws.append(headers)
    for row in rows:
        ws.append(row)
    wb.save(path)
    return path


def _save_required(field):
    f=request.files.get(field)
    if not f or not f.filename: raise ValueError(f'{field} is required')
    p=UPLOAD_DIR/secure_filename(f.filename); f.save(p); return p
