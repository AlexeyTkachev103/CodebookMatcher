from io import BytesIO
from pathlib import Path

import pytest

from classificator_app.web import create_app
from werkzeug.security import generate_password_hash


@pytest.fixture
def reference_files(monkeypatch, tmp_path):
    """Create default reference files in tmp_path so tests don't depend on the host filesystem."""
    from classificator_app import web

    ref_dir = tmp_path / 'references'
    ref_dir.mkdir()
    classificator = ref_dir / 'classificator.xlsx'
    training = [ref_dir / 'training_dataset_1.xlsx', ref_dir / 'training_dataset_2.xlsx']
    for path in [classificator, *training]:
        path.write_bytes(b'')
    monkeypatch.setattr(web, 'REFERENCE_CLASSIFICATOR', classificator)
    monkeypatch.setattr(web, 'REFERENCE_TRAINING', training)
    return classificator, training


def test_docker_deployment_is_local_standalone_and_secret_safe():
    root = Path(__file__).resolve().parents[1]
    compose = (root / 'docker-compose.yml').read_text()
    dockerfile = (root / 'Dockerfile').read_text()
    env_example = (root / '.env.example').read_text()

    assert '127.0.0.1:${HOST_PORT:-5051}:8001' in compose
    assert 'app-data:/app/data' in compose
    assert 'external:' not in compose
    assert '/api/v1/health' in compose
    assert 'uv sync --locked' in dockerfile
    assert '"--workers", "1"' in dockerfile
    assert "AUTH_PASSWORD_HASH=''" in env_example
    assert 'scrypt:' not in env_example
    assert 'sk-or-' not in env_example

def test_login_required_and_accepts_configured_credentials(monkeypatch):
    from classificator_app import web

    monkeypatch.setattr(web, 'AUTH_USERNAME', 'deploy-user')
    monkeypatch.setattr(web, 'AUTH_PASSWORD_HASH', generate_password_hash('x'))
    app = create_app()
    app.testing = False
    client = app.test_client()

    response = client.get('/')
    assert response.status_code == 302
    assert response.headers['Location'].endswith('/login?next=/')

    login_html = client.get('/login').get_data(as_text=True)
    assert '<h2>Login</h2>' in login_html
    assert 'name="username"' in login_html
    assert 'name="password"' in login_html
    assert 'minlength' not in login_html and 'maxlength' not in login_html

    bad = client.post('/login', data={'username': 'deploy-user', 'password': 'wrong'})
    assert bad.status_code == 200
    assert 'Invalid login or password' in bad.get_data(as_text=True)

    ok = client.post('/login?next=/', data={'username': 'deploy-user', 'password': 'x'})
    assert ok.status_code == 303
    assert ok.headers['Location'] == '/'
    html = client.get('/').get_data(as_text=True)
    assert '<h2>Classification</h2>' in html
    assert 'Logout' in html


def test_logout_clears_session(monkeypatch):
    from classificator_app import web

    monkeypatch.setattr(web, 'AUTH_PASSWORD_HASH', generate_password_hash('correct-password'))
    app = create_app()
    app.testing = False
    client = app.test_client()

    client.post('/login', data={'username': 'admin', 'password': 'correct-password'})
    response = client.post('/logout')
    assert response.status_code == 303
    assert response.headers['Location'].endswith('/login')
    assert client.get('/').status_code == 302


def test_homepage_shows_saved_reference_file_paths(monkeypatch, tmp_path, reference_files):
    from classificator_app import web

    REFERENCE_CLASSIFICATOR, REFERENCE_TRAINING = reference_files

    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    app = create_app()
    app.testing = True

    response = app.test_client().get('/')
    html = response.get_data(as_text=True)

    assert str(REFERENCE_CLASSIFICATOR) in html
    for path in REFERENCE_TRAINING:
        assert str(path) in html


def test_task_pages_have_no_ai_controls_or_mode_explanations():
    app = create_app()
    app.testing = True
    client = app.test_client()

    for page in ('/', '/?page=generate'):
        html = client.get(page).get_data(as_text=True)
        assert 'AI settings for this task' not in html
        assert 'Test AI response' not in html
        assert 'name="provider"' not in html
        assert 'name="suggest_mode"' not in html
        assert 'name="report_batch_size"' not in html
        assert 'All candidates: the AI receives' not in html
        assert 'Pilot: only exact matches' not in html


def test_suggestion_modes_save_only_in_classification_accuracy():
    from classificator_app.ai_settings import load_ai_settings

    app = create_app()
    app.testing = True
    client = app.test_client()
    html = client.get('/?page=settings').get_data(as_text=True)
    accuracy = html.split('<h3 id="accuracy-settings-heading">Classification accuracy</h3>', 1)[1].split('</section>', 1)[0]
    assert 'name="suggest_mode"' in accuracy
    assert 'value="classic" selected' in accuracy
    for mode in ('all_candidates', 'pilot18', 'pilot24'):
        assert f'value="{mode}"' in accuracy
    batch_options = accuracy.split('name="report_batch_size"', 1)[1].split('</select>', 1)[0]
    assert '<option value="1" selected>1</option>' in batch_options
    for size in (5, 10, 50):
        assert f'<option value="{size}">{size}</option>' in batch_options
    assert 'All candidates: the AI receives' not in html and 'Pilot: only exact matches' not in html

    assert client.post('/settings/ai', data={'provider': 'ollama', 'embedding_enabled': 'true'}).status_code == 302
    assert client.post('/settings/ai', data={'suggest_mode': 'pilot24', 'report_batch_size': '50'}).status_code == 302
    assert client.post('/settings/ai', data={'suggest_mode': 'unknown', 'provider': 'none'}).status_code == 400
    for invalid_size in ('3', '0', 'invalid'):
        assert client.post('/settings/ai', data={'report_batch_size': invalid_size}).status_code == 400
    html = client.get('/?page=settings').get_data(as_text=True)
    assert 'value="pilot24" selected' in html
    assert '<option value="50" selected>50</option>' in html
    saved = load_ai_settings()
    assert saved['provider'] == 'ollama' and saved['embedding_enabled'] == 'true'


def test_global_settings_section_is_unified_and_at_bottom(monkeypatch, tmp_path, reference_files):
    from classificator_app import web

    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    app = create_app()
    app.testing = True

    response = app.test_client().get('/?page=settings')
    html = response.get_data(as_text=True)

    assert '<h2>Settings</h2>' in html
    assert '<h2>AI settings</h2>' not in html
    assert '<h2>Saved references</h2>' not in html
    assert html.index('Save AI settings') > html.index('<h2>Settings</h2>')
    assert html.index('Clear classificator reference') > html.index('<h2>Settings</h2>')


def test_check_quality_copy_uses_expert_and_classificator_terms():
    app = create_app()
    app.testing = True

    html = app.test_client().get('/?page=generate').get_data(as_text=True)
    js = Path('static/i18n.js').read_text()

    assert 'Compare expert data with the classificator result and calculate accuracy.' in html
    assert 'Compare expected codes with predicted codes and see accuracy.' not in html
    assert '<label>Expert XLSX<input required type="file" name="expected_file" accept=".xlsx"></label>' in html
    assert '<label>Classificator XLSX<input required type="file" name="predicted_file" accept=".xlsx"></label>' in html
    assert 'Predicted or no-code XLSX' not in html
    assert "'Compare expert data with the classificator result and calculate accuracy.':'Сравнивает данные эксперта с вариантом классификатора, определяет точность'" in js
    assert "'Expert XLSX':'Эксперт XLSX'" in js
    assert "'Classificator XLSX':'Классификатор XLSX'" in js
    assert 'Сравнивает ожидаемые и предсказанные коды и показывает точность.' not in js
    assert 'Ожидаемый XLSX' not in js
    assert 'Предсказанный или без кодов XLSX' not in js


def test_homepage_does_not_show_verbose_api_key_helper_text():
    app = create_app()
    app.testing = True

    response = app.test_client().get('/')
    html = response.get_data(as_text=True)

    assert 'Saved:' not in html
    assert 'symbols' not in html
    assert 'Showing prefix only' not in html
    assert 'dots hide the rest' not in html
    assert 'New value replaces it' not in html


def test_homepage_has_ai_test_button_and_result_target():
    app = create_app()
    app.testing = True

    response = app.test_client().get('/?page=settings')
    html = response.get_data(as_text=True)

    assert 'Test AI response' in html
    assert 'id="ai-test-result"' in html
    assert '/settings/ai/test' in html


def test_base_has_top_right_sun_moon_theme_toggle():
    app = create_app()
    app.testing = True

    response = app.test_client().get('/')
    html = response.get_data(as_text=True)

    assert 'class="theme-toggle"' in html
    assert 'theme-toggle__sun' in html
    assert 'theme-toggle__moon' in html
    assert '☀' in html
    assert '☾' in html
    assert "localStorage.getItem('theme')" in html


def test_base_has_top_right_language_selector_and_russian_translations():
    app = create_app()
    app.testing = True
    client = app.test_client()

    response = client.get('/')
    html = response.get_data(as_text=True)
    js = client.get('/static/i18n.js').get_data(as_text=True)

    assert 'class="top-controls"' in html
    assert 'class="language-select"' in html
    assert '<option value="ru">RU</option>' in html
    assert '<option value="en">EN</option>' in html
    assert 'static/i18n.js' in html
    assert 'Классификация' in js
    assert "localStorage.getItem('language') || 'ru'" in js


def test_ai_test_route_returns_ok_for_working_model(monkeypatch):
    from classificator_app import web

    class FakeLLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def choose_code(self, description, candidates):
            return {'code': 'TEST', 'confidence': 1, 'reason': 'ok'}

    monkeypatch.setattr(web, 'ChatLLM', FakeLLM)
    app = create_app()
    app.testing = True

    response = app.test_client().post('/settings/ai/test', data={
        'provider': 'api',
        'api_base_url': 'https://example.invalid/v1',
        'model': 'test-model',
        'api_key': 'test-secret',
    })

    assert response.status_code == 200
    data = response.get_json()
    assert data == {'ok': True, 'message': 'AI response OK'}


def test_ai_test_route_reports_no_ai_without_calling_model(monkeypatch):
    from classificator_app import web

    def fail_if_called(*args, **kwargs):
        raise AssertionError('ChatLLM should not be created for No AI')

    monkeypatch.setattr(web, 'ChatLLM', fail_if_called)
    app = create_app()
    app.testing = True

    response = app.test_client().post('/settings/ai/test', data={'provider': 'none'})

    assert response.status_code == 200
    assert response.get_json() == {'ok': False, 'message': 'No AI selected'}


def test_job_page_does_not_show_api_key_environment_variable_label():
    app = create_app()
    app.testing = True

    response = app.test_client().get('/jobs/demo')
    html = response.get_data(as_text=True)

    assert 'API key' not in html
    assert 'api_key_env' not in html
    assert 'OPENROUTER_API_KEY' not in html
    assert 'environment variable' not in html


def test_generate_examples_uses_duplicates_per_code_label():
    app = create_app()
    app.testing = True

    response = app.test_client().get('/?page=generate')
    html = response.get_data(as_text=True)

    assert 'Duplicates per code' in html
    assert 'Rows to create' not in html
    assert 'name="duplicates_per_code"' in html
    assert 'name="generate_limit"' not in html


def test_homepage_shows_clear_buttons_for_saved_references(monkeypatch, tmp_path, reference_files):
    from classificator_app import web

    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    app = create_app()
    app.testing = True

    response = app.test_client().get('/?page=settings')
    html = response.get_data(as_text=True)

    assert 'Clear classificator reference' in html
    assert 'Clear training references' in html
    assert 'action="/references/clear"' in html


def test_clear_classificator_reference_hides_saved_path(monkeypatch, tmp_path, reference_files):
    from classificator_app import web

    REFERENCE_CLASSIFICATOR, REFERENCE_TRAINING = reference_files

    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    app = create_app()
    app.testing = True
    client = app.test_client()

    response = client.post('/references/clear', data={'target': 'classificator'}, follow_redirects=True)
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert str(REFERENCE_CLASSIFICATOR) not in html
    assert 'No saved classificator reference' in html
    assert 'Clear classificator reference' not in html
    for path in REFERENCE_TRAINING:
        assert str(path) in html


def test_clear_training_references_hides_saved_paths(monkeypatch, tmp_path, reference_files):
    from classificator_app import web

    REFERENCE_CLASSIFICATOR, REFERENCE_TRAINING = reference_files

    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    app = create_app()
    app.testing = True
    client = app.test_client()

    response = client.post('/references/clear', data={'target': 'training'}, follow_redirects=True)
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    for path in REFERENCE_TRAINING:
        assert str(path) not in html
    assert 'No saved training references' in html
    assert 'Clear training references' not in html
    assert str(REFERENCE_CLASSIFICATOR) in html


def test_settings_can_save_classificator_reference(monkeypatch, tmp_path):
    from classificator_app import web

    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    monkeypatch.setattr(web, 'UPLOAD_DIR', tmp_path / 'uploads')
    app = create_app()
    app.testing = True
    client = app.test_client()

    response = client.post('/references/save', data={
        'target': 'classificator',
        'classificator_file': (BytesIO(b'classifier bytes'), 'my classifier.xlsx'),
    }, content_type='multipart/form-data', follow_redirects=True)
    html = response.get_data(as_text=True)

    saved_path = tmp_path / 'uploads' / 'my_classifier.xlsx'
    assert response.status_code == 200
    assert saved_path.read_bytes() == b'classifier bytes'
    assert str(saved_path) in html
    assert 'Clear classificator reference' in html


def test_settings_can_save_training_references(monkeypatch, tmp_path):
    from classificator_app import web

    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    monkeypatch.setattr(web, 'UPLOAD_DIR', tmp_path / 'uploads')
    app = create_app()
    app.testing = True
    client = app.test_client()

    response = client.post('/references/save', data={
        'target': 'training',
        'training_files': [
            (BytesIO(b'train one'), 'first examples.xlsx'),
            (BytesIO(b'train two'), 'second examples.xlsx'),
        ],
    }, content_type='multipart/form-data', follow_redirects=True)
    html = response.get_data(as_text=True)

    first = tmp_path / 'uploads' / 'first_examples.xlsx'
    second = tmp_path / 'uploads' / 'second_examples.xlsx'
    assert response.status_code == 200
    assert first.read_bytes() == b'train one'
    assert second.read_bytes() == b'train two'
    assert str(first) in html
    assert str(second) in html
    assert 'Clear training references' in html


def test_homepage_shows_reference_save_controls(monkeypatch, tmp_path):
    from classificator_app import web

    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    app = create_app()
    app.testing = True

    html = app.test_client().get('/?page=settings').get_data(as_text=True)

    assert 'action="/references/save"' in html
    assert 'Save classificator reference' in html
    assert 'Save examples references' in html
    assert 'name="classificator_file"' in html
    assert 'name="training_files"' in html


def test_clean_examples_section_has_clean_action_without_reduce_noise_checkbox(monkeypatch, tmp_path):
    from classificator_app import web

    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    app = create_app()
    app.testing = True

    html = app.test_client().get('/?page=generate').get_data(as_text=True)

    assert '<h2>Merge examples</h2>' in html
    clean_section = html[html.index('<h2>Merge examples</h2>'):html.index('<h2>Check quality</h2>')]
    assert 'action="/training/clean"' in clean_section
    assert 'name="clean_example_files"' in clean_section
    assert 'name="reduce_noise"' not in clean_section
    assert 'Reduce Noise' not in clean_section
    assert '<button class="ghost">Clean</button>' in clean_section
    settings_html = app.test_client().get('/?page=settings').get_data(as_text=True)
    training_settings = settings_html[settings_html.index('<span>Training examples</span>'):]
    assert 'action="/training/clean"' not in training_settings
    assert 'Reduce Noise' not in training_settings


def test_style_removes_eyebrow_and_lead_blocks_and_spaces_task_buttons():
    css = Path('static/style.css').read_text()

    assert '.eyebrow' not in css
    assert '.lead' not in css
    assert '.task-form>button{margin-top:18px}' in css


def test_style_has_phone_adaptive_layout_rules():
    css = Path('static/style.css').read_text()

    assert '@media (max-width:560px)' in css
    assert '.page-nav{grid-column:1/-1;grid-row:2}' in css
    assert '.panel{grid-template-columns:minmax(0,1fr)}' in css
    assert '.fields.two,.settings-grid{grid-template-columns:minmax(0,1fr)}' in css
    assert 'input[type=file]{padding:9px 10px;font-size:13px}' in css
    assert 'input::file-selector-button{display:block;width:100%' in css
    assert 'button,.button{width:100%;min-height:44px' in css
    assert '.template-card{display:grid;gap:10px;padding:12px;border:1px solid var(--line);background:var(--panel);min-width:0;overflow-x:auto}' in css


def test_homepage_removes_hero_helper_blocks_and_uses_start_button():
    app = create_app()
    app.testing = True

    html = app.test_client().get('/').get_data(as_text=True)
    js = Path('static/i18n.js').read_text()

    assert 'class="eyebrow"' not in html
    assert 'class="lead"' not in html
    assert '<header class="hero">' not in html
    assert '<h1>Classificator</h1>' not in html
    assert '<button>Start</button>' in html
    assert 'Download coded XLSX' not in html
    assert "'Start':'Старт'" in js


def test_homepage_event_log_and_template_downloads(monkeypatch, tmp_path):
    from classificator_app import web
    from openpyxl import load_workbook

    result_dir = tmp_path / 'results'
    result_dir.mkdir()
    monkeypatch.setattr(web, 'RESULT_DIR', result_dir)
    web.JOBS.start('manual', {'title': 'Manual task'}, lambda job: {'ok': True})
    app = create_app()
    app.testing = True
    client = app.test_client()

    html = client.get('/').get_data(as_text=True)
    generate_html = client.get('/?page=generate').get_data(as_text=True)
    settings_html = client.get('/?page=settings').get_data(as_text=True)
    js = Path('static/i18n.js').read_text()

    assert 'class="page-nav"' in html
    assert 'href="/">Classification</a>' in html
    assert 'href="/?page=generate">Generate</a>' in html
    assert 'href="/?page=settings">Settings</a>' in html
    assert '<h2>Event log</h2>' in html
    assert 'Open a task to see live logs, settings, cancel button and downloads.' not in html
    assert '>Clear</button>' in html
    assert 'Clean recent tasks' not in html
    assert '<h2>Classification</h2>' in html
    assert 'Fill in the templates below.' in html
    assert '<h2>Generate examples</h2>' not in html
    assert '<h2>Settings</h2>' not in html
    assert '<h2>Event log</h2>' not in generate_html
    assert '<h2>Classification</h2>' not in generate_html
    assert '<h2>Generate examples</h2>' in generate_html
    assert '<h2>Service data</h2>' in generate_html
    assert '<h2>Merge examples</h2>' in generate_html
    assert '<h2>Check quality</h2>' in generate_html
    assert '<h2>Settings</h2>' not in generate_html
    assert '<h2>Settings</h2>' in settings_html
    assert '<h2>Event log</h2>' not in settings_html
    assert '<h2>Classification</h2>' not in settings_html
    assert '<h2>Generate examples</h2>' not in settings_html
    assert 'Use the templates below.' not in html
    assert 'Use examples below for classification.' not in html
    assert 'Uses your classificator and examples first.' not in html
    assert 'Generate additional training data for the classificator.<br>Fill in the templates below.' in generate_html
    assert 'Create extra training rows and a no-code test copy. Useful when expert examples are missing.' not in generate_html
    assert 'expert.xlsx' in generate_html
    assert '<th>code</th><th>description</th>' in generate_html
    assert 'service.xlsx' in generate_html
    assert 'Get this file from the Service data section.' in generate_html
    assert 'Optional. Includes creating examples with additional information.' in generate_html
    assert 'Optional separated service data.' not in generate_html
    assert 'classificator.xlsx' in html
    assert '<th>category</th><th>describing</th><th>note</th>' in html
    assert 'input.xlsx' in html
    assert '<th>description</th>' in html
    assert "'Event log':'Журнал событий'" in js
    assert "'Classification':'Классификация'" in js
    assert "'Generate':'Генерация'" in js
    assert "'Fill in the templates below.':'Для использования заполните шаблоны ниже'" in js
    assert "Для использования используйте шаблоны ниже" not in js
    assert "'Generate additional training data for the classificator.':'Генерация дополнительных данных для обучения классификатора.'" in js
    assert 'Для использования заполните свой вариант шаблонов' not in js
    assert "'Get this file from the Service data section.':'Данный файл получите из раздела \"Сервисные данные\"'" in js
    assert "'Optional. Includes creating examples with additional information.':'Необязательно. Включает создание примеров с дополнительной информацией'" in js
    assert 'Необязательный файл отделённых сервисных данных.' not in js
    assert "'Clear':'Очистить'" in js

    class_response = client.get('/templates/classificator.xlsx')
    input_response = client.get('/templates/input.xlsx')
    expert_response = client.get('/templates/expert.xlsx')
    assert class_response.status_code == 200
    assert input_response.status_code == 200
    assert expert_response.status_code == 200

    class_wb = load_workbook(BytesIO(class_response.data), read_only=True)
    input_wb = load_workbook(BytesIO(input_response.data), read_only=True)
    expert_wb = load_workbook(BytesIO(expert_response.data), read_only=True)
    assert [cell.value for cell in next(class_wb.active.iter_rows(max_row=1))] == ['category', 'describing', 'note']
    assert [cell.value for cell in next(input_wb.active.iter_rows(max_row=1))] == ['description']
    assert [cell.value for cell in next(expert_wb.active.iter_rows(max_row=1))] == ['code', 'description']


def test_clean_examples_copy_and_job_page_labels_are_compact():
    app = create_app()
    app.testing = True

    home_html = app.test_client().get('/?page=generate').get_data(as_text=True)
    job_template = Path('templates/job.html').read_text()
    js = Path('static/i18n.js').read_text()

    assert 'Merge examples into one xlsx file with noise and duplicate rows considered.' in home_html
    assert '<h2>Merge examples</h2>' in home_html
    assert "'Merge examples':'Объединить примеры'" in js
    assert 'Очистить примеры' not in js
    assert 'Merge example files, remove duplicates/noise, and mark rows to review.' not in home_html
    assert "'Merge examples into one xlsx file with noise and duplicate rows considered.':'Объединение примеров в один xlsx файл с учетом шума и дублирующих строк'" in js
    assert 'Объединяет файлы примеров, удаляет дубли/шум и отмечает строки для проверки.' not in js
    assert '<h2>Task configuration</h2>' in job_template
    assert '<h2>Before start</h2>' not in job_template
    assert 'Files, provider and model used for this task.' not in job_template
    assert 'Live logs show what row is being generated, suggested or checked now.' not in job_template
    assert 'Перед стартом' not in js
    assert 'Файлы, провайдер и модель для этой задачи.' not in js
    assert 'Живые логи показывают текущую генерацию, подбор или проверку.' not in js


def test_training_clean_route_reports_focus_rows_and_download(monkeypatch, tmp_path):
    from classificator_app import web
    from openpyxl import load_workbook

    upload_dir = tmp_path / 'uploads'
    result_dir = tmp_path / 'results'
    upload_dir.mkdir(); result_dir.mkdir()
    monkeypatch.setattr(web, 'UPLOAD_DIR', upload_dir)
    monkeypatch.setattr(web, 'RESULT_DIR', result_dir)
    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    class_path = tmp_path / 'classificator.xlsx'
    examples_path = tmp_path / 'examples.xlsx'
    _write_xlsx(class_path, ['code', 'description'], [['A050', 'lamp issue']])
    _write_xlsx(examples_path, ['code', 'description'], [
        ['A050', 'broken lamp'],
        ['A050', 'broken lamp'],
        ['A050', 'ok'],
        ['B999', 'unknown code description'],
        ['A050', 'same description'],
        ['C777', 'same description'],
    ])
    app = web.create_app(); app.testing = True

    with class_path.open('rb') as class_file, examples_path.open('rb') as examples_file:
        response = app.test_client().post('/training/clean', data={
            'classificator_file': (class_file, 'classificator.xlsx'),
            'clean_example_files': (examples_file, 'examples.xlsx'),
        }, content_type='multipart/form-data')

    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=2)
    snapshot = web.JOBS.snapshot(job_id)
    assert snapshot['status'] == 'done'
    assert snapshot['result']['problems'] == 5
    assert snapshot['result']['summary']['duplicates'] == 1
    assert snapshot['result']['summary']['very_short_text'] == 1
    assert snapshot['result']['summary']['unknown_code'] == 2
    assert snapshot['result']['summary']['same_description_different_codes'] == 2
    assert [row['row'] for row in snapshot['result']['focus_rows'][:3]] == [2, 3, 4]
    assert any('focus rows: 2, 3, 4, 5, 6' in line for line in snapshot['logs'])
    assert snapshot['downloads'] == [
        {'name': snapshot['result']['clean_file'], 'label': 'Download cleaned examples'},
        {'name': snapshot['result']['report_file'], 'label': 'Download bad rows report'},
    ]
    rows = list(load_workbook(result_dir / snapshot['result']['clean_file']).active.iter_rows(values_only=True))
    assert rows == [('code', 'description'), ('A050', 'broken lamp'), ('A050', 'same description')]
    report_rows = list(load_workbook(result_dir / snapshot['result']['report_file']).active.iter_rows(values_only=True))
    assert report_rows[0] == ('row', 'code', 'description', 'issues')
    assert report_rows[1:4] == [
        (2, 'A050', 'broken lamp', 'duplicate'),
        (3, 'A050', 'ok', 'very short text'),
        (4, 'B999', 'unknown code description', 'code not in classificator'),
    ]


def test_suggest_codes_job_has_full_and_code_only_downloads(monkeypatch, tmp_path):
    from classificator_app import web
    from openpyxl import load_workbook

    upload_dir = tmp_path / 'uploads'
    result_dir = tmp_path / 'results'
    upload_dir.mkdir()
    result_dir.mkdir()
    monkeypatch.setattr(web, 'UPLOAD_DIR', upload_dir)
    monkeypatch.setattr(web, 'RESULT_DIR', result_dir)
    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    monkeypatch.setattr(web, '_defaults', lambda: {
        'provider': 'none', 'api_base_url': '', 'api_model': '', 'api_key_env': 'IGNORED',
        'api_key_saved': 'false', 'ollama_base_url': '', 'ollama_model': ''
    })
    class_path = tmp_path / 'classificator.xlsx'
    target_path = tmp_path / 'target.xlsx'
    _write_xlsx(class_path, ['code', 'description'], [['A050', 'broken lamp']])
    _write_xlsx(target_path, ['description'], [['broken lamp in hall']])
    app = web.create_app()
    app.testing = True

    with class_path.open('rb') as class_file, target_path.open('rb') as target_file:
        response = app.test_client().post('/run', data={
            'provider': 'none',
            'classificator_file': (class_file, 'classificator.xlsx'),
            'target_file': (target_file, 'target.xlsx'),
        }, content_type='multipart/form-data')

    assert response.status_code == 302
    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=2)
    snapshot = web.JOBS.snapshot(job_id)

    assert snapshot['status'] == 'done'
    assert snapshot['downloads'] == [
        {'name': snapshot['result']['full_file'], 'label': 'Download full result'},
        {'name': snapshot['result']['code_file'], 'label': 'Download code result'},
    ]
    full_rows = list(load_workbook(result_dir / snapshot['result']['full_file']).active.iter_rows(values_only=True))
    code_rows = list(load_workbook(result_dir / snapshot['result']['code_file']).active.iter_rows(values_only=True))
    assert full_rows[0] == ('description', 'suggested_code', 'confidence', 'status', 'reason', 'alternative_codes')
    assert code_rows == [('code', 'description'), ('A050', 'broken lamp in hall')]


def test_suggest_codes_code_download_has_code_for_rows_without_word_match(monkeypatch, tmp_path):
    from classificator_app import web
    from openpyxl import load_workbook

    upload_dir = tmp_path / 'uploads'
    result_dir = tmp_path / 'results'
    upload_dir.mkdir()
    result_dir.mkdir()
    monkeypatch.setattr(web, 'UPLOAD_DIR', upload_dir)
    monkeypatch.setattr(web, 'RESULT_DIR', result_dir)
    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    monkeypatch.setattr(web, '_defaults', lambda: {
        'provider': 'none', 'api_base_url': '', 'api_model': '', 'api_key_env': 'IGNORED',
        'api_key_saved': 'false', 'ollama_base_url': '', 'ollama_model': ''
    })
    class_path = tmp_path / 'classificator.xlsx'
    target_path = tmp_path / 'target.xlsx'
    _write_xlsx(class_path, ['code', 'description'], [['A050', 'lamp issue'], ['B100', 'pipe water leak']])
    _write_xlsx(target_path, ['description'], [['unrelated elevator noise']])
    app = web.create_app()
    app.testing = True

    with class_path.open('rb') as class_file, target_path.open('rb') as target_file:
        response = app.test_client().post('/run', data={
            'provider': 'none',
            'classificator_file': (class_file, 'classificator.xlsx'),
            'target_file': (target_file, 'target.xlsx'),
        }, content_type='multipart/form-data')

    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=2)
    snapshot = web.JOBS.snapshot(job_id)
    rows = list(load_workbook(result_dir / snapshot['result']['code_file']).active.iter_rows(values_only=True))

    assert rows[0] == ('code', 'description')
    assert rows[1][0] in {'A050', 'B100'}
    assert rows[1][1] == 'unrelated elevator noise'


def test_generate_examples_classificator_only_exports_all_sheets_and_no_examples(monkeypatch, tmp_path):
    from classificator_app import web
    from openpyxl import Workbook, load_workbook

    upload_dir = tmp_path / 'uploads'
    result_dir = tmp_path / 'results'
    upload_dir.mkdir()
    result_dir.mkdir()
    monkeypatch.setattr(web, 'UPLOAD_DIR', upload_dir)
    monkeypatch.setattr(web, 'RESULT_DIR', result_dir)
    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    monkeypatch.setattr(web, '_defaults', lambda: {
        'provider': 'none', 'api_base_url': '', 'api_model': '', 'api_key_env': 'IGNORED',
        'api_key_saved': 'false', 'ollama_base_url': '', 'ollama_model': ''
    })
    training_path = tmp_path / 'saved_training.xlsx'
    _write_xlsx(training_path, ['code', 'description'], [['Z999', 'saved example should not be used']])
    web._save_reference_state({
        'classificator': False,
        'training': True,
        'classificator_path': '',
        'training_paths': [str(training_path)],
    })
    class_path = tmp_path / 'multi_sheet_classificator.xlsx'
    wb = Workbook()
    ws = wb.active
    ws.title = 'First'
    ws.append(['code', 'description'])
    ws.append(['A050', None])
    ws2 = wb.create_sheet('Second')
    ws2.append(['code', 'description'])
    ws2.append(['B100', ''])
    ws2.append(['C200', 'door issue'])
    wb.save(class_path)
    app = web.create_app()
    app.testing = True

    with class_path.open('rb') as class_file:
        response = app.test_client().post('/generate', data={
            'provider': 'none',
            'duplicates_per_code': '2',
            'classificator_file': (class_file, 'multi_sheet_classificator.xlsx'),
        }, content_type='multipart/form-data')

    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=2)
    snapshot = web.JOBS.snapshot(job_id)
    rows = list(load_workbook(result_dir / snapshot['result']['file']).active.iter_rows(values_only=True))

    assert snapshot['result']['rows'] == 6
    assert [row[0] for row in rows[1:]] == ['A050', 'A050', 'B100', 'B100', 'C200', 'C200']
    assert any('examples: none' in line for line in snapshot['logs'])
    assert not any('loaded 1 examples from saved_training.xlsx' in line for line in snapshot['logs'])


# Fictional tabletop-model fixtures; exercise location extraction without using field reports.
_MODEL_CODE = 'T010'
_MODEL_ISSUE = 'Погнута стрелка макета'
_MODEL_BUILDING = 'Зд.ДЕМО'
_MODEL_PANEL = 'ЩУ-ДЕМО'
_MODEL_PREFIX = f'{_MODEL_BUILDING}. {_MODEL_PANEL}.'
_MODEL_REPORT = f'{_MODEL_PREFIX} {_MODEL_ISSUE}.'


def test_service_data_runs_as_separate_task_and_uses_llm(monkeypatch, tmp_path):
    from classificator_app import web
    from classificator_app.service_data import ServiceFragment
    from openpyxl import load_workbook

    upload_dir = tmp_path / 'uploads'
    result_dir = tmp_path / 'results'
    upload_dir.mkdir(); result_dir.mkdir()
    monkeypatch.setattr(web, 'UPLOAD_DIR', upload_dir)
    monkeypatch.setattr(web, 'RESULT_DIR', result_dir)
    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    monkeypatch.setattr(web, '_defaults', lambda: {
        'provider': 'api', 'api_base_url': 'https://example.invalid/v1', 'api_model': 'demo-model',
        'api_key_env': 'IGNORED', 'api_key_saved': 'false', 'ollama_base_url': '', 'ollama_model': ''
    })

    class FakeLLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def extract_service_data(self, classificator, expert_rows, clean_rows, progress=None, cancelled=None):
            seen['classificator'] = [(row.code, row.text) for row in classificator]
            seen['expert'] = [(row.code, row.description) for row in expert_rows]
            seen['clean'] = [(row.code, row.description) for row in clean_rows]
            return [ServiceFragment('location', _MODEL_BUILDING, 1, expert_rows[0].description)]

    seen = {}
    monkeypatch.setattr(web, 'ChatLLM', FakeLLM)
    class_path = tmp_path / 'classificator.xlsx'
    expert_path = tmp_path / 'expert.xlsx'
    clean_path = tmp_path / 'clean.xlsx'
    sample = f'{_MODEL_BUILDING}. {_MODEL_ISSUE}.'
    _write_xlsx(class_path, ['code', 'description'], [[_MODEL_CODE, _MODEL_ISSUE]])
    _write_xlsx(expert_path, ['code', 'description'], [[_MODEL_CODE, sample]])
    _write_xlsx(clean_path, ['code', 'description'], [[_MODEL_CODE, _MODEL_ISSUE + '.']])
    app = web.create_app(); app.testing = True

    with class_path.open('rb') as class_file, expert_path.open('rb') as expert_file, clean_path.open('rb') as clean_file:
        response = app.test_client().post('/service-data', data={
            'provider': 'none',  # Stale task forms cannot disable the saved provider.
            'classificator_file': (class_file, 'classificator.xlsx'),
            'service_expert_file': (expert_file, 'expert.xlsx'),
            'clean_examples_file': (clean_file, 'clean.xlsx'),
        }, content_type='multipart/form-data')

    assert response.status_code == 302
    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=2)
    snapshot = web.JOBS.snapshot(job_id)
    assert snapshot['settings']['title'] == 'Separate service data'
    assert snapshot['settings']['files']['service_expert'] == 'expert.xlsx'
    assert snapshot['settings']['files']['clean_examples'] == 'clean.xlsx'
    assert snapshot['status'] == 'done'
    assert seen['classificator'] == [(_MODEL_CODE, _MODEL_ISSUE)]
    assert seen['expert'] == [(_MODEL_CODE, sample)]
    assert seen['clean'] == [(_MODEL_CODE, _MODEL_ISSUE + '.')]
    assert snapshot['downloads'] == [{'name': snapshot['result']['file'], 'label': 'Download service data'}]
    service_rows = list(load_workbook(result_dir / snapshot['result']['file']).active.iter_rows(values_only=True))
    assert service_rows == [
        ('type', 'value', 'examples_count', 'sample_description'),
        ('location', _MODEL_BUILDING, 1, sample),
    ]


def test_service_data_falls_back_when_llm_times_out(monkeypatch, tmp_path):
    from classificator_app import web
    from openpyxl import load_workbook

    upload_dir = tmp_path / 'uploads'
    result_dir = tmp_path / 'results'
    upload_dir.mkdir(); result_dir.mkdir()
    monkeypatch.setattr(web, 'UPLOAD_DIR', upload_dir)
    monkeypatch.setattr(web, 'RESULT_DIR', result_dir)
    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    monkeypatch.setattr(web, '_defaults', lambda: {
        'provider': 'api', 'api_base_url': 'https://example.invalid/v1', 'api_model': 'demo-model',
        'api_key_env': 'IGNORED', 'api_key_saved': 'false', 'ollama_base_url': '', 'ollama_model': ''
    })

    class TimeoutLLM:
        def __init__(self, **kwargs):
            pass
        def extract_service_data(self, classificator, expert_rows, clean_rows, progress=None, cancelled=None):
            raise TimeoutError('LLM request timed out after 120s')

    monkeypatch.setattr(web, 'ChatLLM', TimeoutLLM)
    class_path = tmp_path / 'classificator.xlsx'
    expert_path = tmp_path / 'expert.xlsx'
    _write_xlsx(class_path, ['code', 'description'], [[_MODEL_CODE, _MODEL_ISSUE]])
    _write_xlsx(expert_path, ['code', 'description'], [[_MODEL_CODE, _MODEL_REPORT]])
    app = web.create_app(); app.testing = True

    with class_path.open('rb') as class_file, expert_path.open('rb') as expert_file:
        response = app.test_client().post('/service-data', data={
            'classificator_file': (class_file, 'classificator.xlsx'),
            'service_expert_file': (expert_file, 'expert.xlsx'),
        }, content_type='multipart/form-data')

    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=2)
    snapshot = web.JOBS.snapshot(job_id)
    assert snapshot['status'] == 'done'
    assert any('LLM service-data extraction failed: LLM request timed out after 120s' in line for line in snapshot['logs'])
    assert any('using deterministic fallback for service data' in line for line in snapshot['logs'])
    service_rows = list(load_workbook(result_dir / snapshot['result']['file']).active.iter_rows(values_only=True))
    assert ('location', _MODEL_BUILDING, 1, _MODEL_REPORT) in service_rows
    assert ('location', _MODEL_PANEL, 1, _MODEL_REPORT) in service_rows


def test_generate_examples_no_longer_extracts_or_injects_service_data(monkeypatch, tmp_path):
    from classificator_app import web
    from openpyxl import load_workbook

    upload_dir = tmp_path / 'uploads'
    result_dir = tmp_path / 'results'
    upload_dir.mkdir(); result_dir.mkdir()
    monkeypatch.setattr(web, 'UPLOAD_DIR', upload_dir)
    monkeypatch.setattr(web, 'RESULT_DIR', result_dir)
    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    monkeypatch.setattr(web, '_defaults', lambda: {
        'provider': 'none', 'api_base_url': '', 'api_model': '', 'api_key_env': 'IGNORED',
        'api_key_saved': 'false', 'ollama_base_url': '', 'ollama_model': ''
    })
    class_path = tmp_path / 'classificator.xlsx'
    expert_path = tmp_path / 'expert.xlsx'
    _write_xlsx(class_path, ['code', 'description'], [[_MODEL_CODE, _MODEL_ISSUE]])
    _write_xlsx(expert_path, ['code', 'description'], [[_MODEL_CODE, _MODEL_REPORT]])
    app = web.create_app(); app.testing = True

    with class_path.open('rb') as class_file, expert_path.open('rb') as expert_file:
        response = app.test_client().post('/generate', data={
            'provider': 'none',
            'duplicates_per_code': '1',
            'classificator_file': (class_file, 'classificator.xlsx'),
            'service_expert_file': (expert_file, 'expert.xlsx'),
            'extract_service_data': '1',
            'use_service_data': '1',
        }, content_type='multipart/form-data')

    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=2)
    snapshot = web.JOBS.snapshot(job_id)
    generated_rows = list(load_workbook(result_dir / snapshot['result']['file']).active.iter_rows(values_only=True))
    assert [d['label'] for d in snapshot['downloads']] == ['Download generated with codes', 'Download no-code test file']
    assert not generated_rows[1][1].startswith(_MODEL_PREFIX)


def test_generate_examples_uses_uploaded_service_data(monkeypatch, tmp_path):
    from classificator_app import web
    from classificator_app.service_data import ServiceFragment, write_service_data
    from openpyxl import load_workbook

    upload_dir = tmp_path / 'uploads'
    result_dir = tmp_path / 'results'
    upload_dir.mkdir(); result_dir.mkdir()
    monkeypatch.setattr(web, 'UPLOAD_DIR', upload_dir)
    monkeypatch.setattr(web, 'RESULT_DIR', result_dir)
    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    monkeypatch.setattr(web, '_defaults', lambda: {
        'provider': 'none', 'api_base_url': '', 'api_model': '', 'api_key_env': 'IGNORED',
        'api_key_saved': 'false', 'ollama_base_url': '', 'ollama_model': ''
    })
    class_path = tmp_path / 'classificator.xlsx'
    service_path = tmp_path / 'service.xlsx'
    _write_xlsx(class_path, ['code', 'description'], [[_MODEL_CODE, _MODEL_ISSUE]])
    write_service_data(service_path, [
        ServiceFragment('location', _MODEL_BUILDING, 1, _MODEL_REPORT),
        ServiceFragment('location', _MODEL_PANEL, 1, _MODEL_REPORT),
    ])
    app = web.create_app(); app.testing = True

    with class_path.open('rb') as class_file, service_path.open('rb') as service_file:
        response = app.test_client().post('/generate', data={
            'provider': 'none',
            'duplicates_per_code': '1',
            'classificator_file': (class_file, 'classificator.xlsx'),
            'service_data_file': (service_file, 'service.xlsx'),
        }, content_type='multipart/form-data')

    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=2)
    snapshot = web.JOBS.snapshot(job_id)
    rows = list(load_workbook(result_dir / snapshot['result']['file']).active.iter_rows(values_only=True))
    assert snapshot['settings']['files']['service_data'] == 'service.xlsx'
    assert any('loaded 2 service data fragments' in line for line in snapshot['logs'])
    assert rows[1][1] == _MODEL_REPORT


def _write_xlsx(path, headers, rows):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.append(headers)
    for row in rows:
        ws.append(row)
    wb.save(path)


def test_check_quality_can_score_generated_answer_key_against_no_code_file(monkeypatch, tmp_path):
    from classificator_app import web

    expected_path = tmp_path / 'with_codes.xlsx'
    target_path = tmp_path / 'without_codes.xlsx'
    class_path = tmp_path / 'classificator.xlsx'
    train_path = tmp_path / 'training.xlsx'
    _write_xlsx(expected_path, ['code', 'description'], [['A050', 'pump leak'], ['A060', 'late info']])
    _write_xlsx(target_path, ['description'], [['pump leak'], ['late info']])
    _write_xlsx(class_path, ['code', 'description'], [['A050', 'leak'], ['A060', 'info']])
    _write_xlsx(train_path, ['code', 'description'], [['A050', 'old leak']])

    monkeypatch.setattr(web, '_current_references', lambda: {
        'classificator_path': class_path,
        'training_paths': [train_path],
        'classificator': str(class_path),
        'training': [str(train_path)],
        'has_classificator': True,
        'has_training': True,
    })
    monkeypatch.setattr(web, '_defaults', lambda: {
        'provider': 'api', 'api_base_url': 'https://example.invalid/v1', 'api_model': 'demo-model',
        'api_key_env': 'IGNORED', 'api_key_saved': 'false', 'ollama_base_url': '', 'ollama_model': ''
    })

    class FakeLLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.provider = kwargs.get('provider')

    seen = []
    def fake_classify_rows(targets, classificator, examples, llm=None, **kwargs):
        target, = targets
        seen.append((llm.provider, target.description))
        return [{
            'description': target.description, 'suggested_code': {'pump leak': 'A050', 'late info': 'A060'}[target.description],
            'confidence': 1, 'status': 'ai', 'reason': '',
        }]

    monkeypatch.setattr(web, 'ChatLLM', FakeLLM)
    monkeypatch.setattr(web, 'classify_rows', fake_classify_rows)
    app = web.create_app(); app.testing = True
    client = app.test_client()

    with expected_path.open('rb') as expected, target_path.open('rb') as predicted:
        response = client.post('/test', data={
            'provider': 'none',  # A stale task override must not bypass saved AI.
            'confidence_threshold': '0',
            'expected_file': (expected, 'with_codes.xlsx'),
            'predicted_file': (predicted, 'without_codes.xlsx'),
        }, content_type='multipart/form-data')

    assert response.status_code == 302
    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=2)
    snapshot = web.JOBS.snapshot(job_id)

    assert snapshot['settings']['provider'] == 'api'
    assert snapshot['settings']['llm'] == 'API · demo-model'
    assert snapshot['settings']['confidence_threshold'] == '0.72'
    assert seen == [('api', 'pump leak'), ('api', 'late info')]
    assert snapshot['result']['accuracy'] == 1.0
    assert snapshot['result']['correct'] == 2
    assert any('classified 2 no-code rows' in line for line in snapshot['logs'])


def test_job_page_has_final_report():
    app = create_app(); app.testing = True
    assert 'id="final-report"' in app.test_client().get('/jobs/demo').get_data(as_text=True)


def test_homepage_shows_separate_service_data_task():
    app = create_app()
    app.testing = True
    client = app.test_client()

    html = client.get('/?page=generate').get_data(as_text=True)

    generate_form = html[html.index('action="/generate"'):html.index('action="/service-data"')]
    service_form = html[html.index('action="/service-data"'):html.index('action="/test"')]
    assert 'Service data' in html
    assert 'action="/service-data"' in html
    assert 'Separate data' in service_form
    assert 'name="service_expert_file"' in service_form
    assert 'name="clean_examples_file"' in service_form
    assert 'name="extract_service_data"' not in html
    assert 'name="use_service_data"' not in html
    assert 'name="use_service_cleanup"' not in html
    assert 'Use service cleanup' not in html
    classification_html = client.get('/').get_data(as_text=True)
    assert 'name="service_data_file"' not in classification_html[classification_html.index('action="/run"'):]
    assert 'name="service_data_file"' in generate_form
    assert 'name="service_expert_file"' not in generate_form
    assert 'name="clean_examples_file"' not in generate_form
