from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import monotonic

from openpyxl import Workbook
import pytest

from classificator_app import codex_cli, web
from classificator_app.ai_settings import load_ai_settings, resolve_api_key, save_ai_settings
from classificator_app.excel_io import ClassificatorRow
from classificator_app.llm import ChatLLM
from classificator_app.web import create_app


def test_cli_requires_server_opt_in():
    with pytest.raises(codex_cli.CodexCLIError, match='CODEX_CLI_ENABLED=1'):
        codex_cli.run_codex('system', 'input')


def test_cli_reports_missing_installation(monkeypatch):
    monkeypatch.setenv('CODEX_CLI_ENABLED', '1')
    monkeypatch.setattr(codex_cli.shutil, 'which', lambda name: None)
    with pytest.raises(codex_cli.CodexCLIError, match='server PATH'):
        codex_cli.run_codex('system', 'input')


def test_cli_uses_chatgpt_sign_in_instead_of_api_key(monkeypatch, tmp_path):
    monkeypatch.setenv('CODEX_CLI_ENABLED', '1')
    monkeypatch.setenv('CODEX_HOME', str(tmp_path))
    monkeypatch.setenv('OPENAI_API_KEY', 'not-used')
    monkeypatch.setenv('CODEX_API_KEY', 'not-used')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://not-used.invalid')
    monkeypatch.setattr(codex_cli.shutil, 'which', lambda name: '/trusted/codex')
    calls = []

    def run(args, *, cwd, env, input_text, **kwargs):
        assert args[0] == '/trusted/codex'
        assert 'forced_login_method="chatgpt"' in args
        assert env['CODEX_HOME'] == str(tmp_path)
        assert not {'OPENAI_API_KEY', 'CODEX_API_KEY', 'OPENAI_BASE_URL'} & env.keys()
        assert Path(cwd).name.startswith('codebook-codex-')
        calls.append(args[1])
        if args[1] == 'login':
            assert args[-1] == 'status' and input_text is None
            return 0, '', 'Logged in using ChatGPT'
        assert '--ignore-user-config' in args and '--ephemeral' in args
        assert 'read-only' in args and 'shell_tool' in args and 'apps' in args
        assert args[-1] == '-' and '--model' not in args
        assert 'private fictional description' in input_text and 'private fictional description' not in args
        Path(args[args.index('--output-last-message') + 1]).write_text('{"code":"TEST"}', encoding='utf-8')
        return 0, '', ''

    monkeypatch.setattr(codex_cli, '_run', run)
    answer = ChatLLM(provider='codex_cli').choose_code('private fictional description', [{'code': 'TEST'}])
    assert answer == {'code': 'TEST'} and calls == ['login', 'exec']


def test_cli_does_not_accept_api_key_login(monkeypatch):
    monkeypatch.setenv('CODEX_CLI_ENABLED', '1')
    monkeypatch.setattr(codex_cli.shutil, 'which', lambda name: '/trusted/codex')
    calls = []

    def run(args, **kwargs):
        calls.append(args[1])
        return 0, 'Logged in using an API key', ''

    monkeypatch.setattr(codex_cli, '_run', run)
    with pytest.raises(codex_cli.CodexCLIError, match='codex login with ChatGPT'):
        codex_cli.run_codex('system', 'input')
    assert calls == ['login']


def test_settings_probe_and_save_codex_cli_without_credentials(monkeypatch):
    def run(system, user, *, model, **kwargs):
        assert model == ''
        assert 'TEST' in user
        return '{"code":"TEST"}'

    monkeypatch.setattr('classificator_app.llm.run_codex', run)
    app = create_app()
    app.testing = True
    client = app.test_client()
    response = client.post('/settings/ai/test', data={'provider': 'codex_cli', 'model': ''})
    assert response.json == {'ok': True, 'message': 'AI response OK'}
    response = client.post('/settings/ai', data={'provider': 'codex_cli', 'model': '', 'api_key': 'ignored'})
    assert response.status_code == 302
    settings = load_ai_settings()
    assert settings['provider'] == 'codex_cli' and settings['api_model'] == ''
    assert settings['api_key_saved'] == 'false' and resolve_api_key(settings) == ''
    html = client.get('/?page=settings').get_data(as_text=True)
    assert 'value="codex_cli" selected' in html and '>Codex</option>' in html
    assert '>ChatGPT API</option>' in html and '<option value="codex"' not in html
    assert 'Connect Codex without an API key' in html
    assert 'class="codex-cli-hint" hidden' not in html


def test_cli_parses_generation_json_as_the_existing_chat_backends_do(monkeypatch):
    monkeypatch.setattr('classificator_app.llm.run_codex', lambda *args, **kwargs: '[{"code":"C1","description":"Worn feed rollers"}]')
    llm = ChatLLM(provider='codex_cli', model='demo-model')
    rows = llm.generate_examples([ClassificatorRow('C1', 'Feed problem')], [], 1)
    assert rows == [{'code': 'C1', 'description': 'Worn feed rollers'}]


def test_codex_catalog_uses_handshake_and_pagination(tmp_path):
    script = tmp_path / 'mock_app_server.py'
    script.write_text('''
import json
import sys

def read(method):
    item = json.loads(sys.stdin.readline())
    assert item['method'] == method
    return item

def reply(item, result):
    print(json.dumps({'id': item['id'], 'result': result}), flush=True)

reply(read('initialize'), {'userAgent': 'codebookmatcher/0.172.0 (test)', 'codexHome': '/private'})
assert 'id' not in read('initialized')
first = read('model/list')
assert first['params']['includeHidden'] is False
print(json.dumps({'method': 'notification', 'params': {}}), flush=True)
reply(first, {'data': [
    {'id': 'model-one-alias', 'model': 'model-one', 'displayName': 'Model One', 'isDefault': True},
    {'model': 'hidden-model', 'hidden': True},
], 'nextCursor': 'page-two'})
second = read('model/list')
assert second['params']['cursor'] == 'page-two'
reply(second, {'data': [{'id': 'model-two'}], 'nextCursor': None})
''', encoding='utf-8')
    result = codex_cli._model_catalog([sys.executable, str(script)], cwd=tmp_path,
                                      env=os.environ.copy(), deadline=monotonic() + 5)
    assert result == {'cli_version': '0.172.0', 'models': [
        {'id': 'model-one', 'name': 'Model One', 'is_default': True},
        {'id': 'model-two', 'name': 'model-two', 'is_default': False},
    ]}


def test_codex_catalog_runs_after_login_with_staff_config_only(monkeypatch):
    monkeypatch.setenv('CODEX_CLI_ENABLED', '1')
    monkeypatch.setenv('OPENAI_API_KEY', 'not-used')
    monkeypatch.setattr(codex_cli.shutil, 'which', lambda name: '/trusted/codex')
    calls = []

    def login(binary, cwd, env, deadline):
        assert binary == '/trusted/codex' and 'OPENAI_API_KEY' not in env
        calls.append('login')

    def catalog(args, *, cwd, env, deadline):
        assert args[:4] == ['/trusted/codex', 'app-server', '--listen', 'stdio://']
        assert 'forced_login_method="chatgpt"' in args and 'mcp_servers={}' in args
        assert Path(cwd).name.startswith('codebook-codex-')
        calls.append('catalog')
        return {'models': [{'id': 'model-one', 'name': 'Model One', 'is_default': False}], 'cli_version': '0.172.0'}

    monkeypatch.setattr(codex_cli, '_require_chatgpt_login', login)
    monkeypatch.setattr(codex_cli, '_model_catalog', catalog)
    assert codex_cli.list_codex_models()['models'][0]['id'] == 'model-one'
    assert calls == ['login', 'catalog']


def test_codex_catalog_route_requires_login_and_handles_unavailable_cli(monkeypatch):
    app = create_app()
    client = app.test_client()
    assert client.post('/settings/codex/models').status_code == 302
    app.testing = True
    blocked = client.post('/settings/codex/models')
    assert blocked.status_code == 503
    assert 'CODEX_CLI_ENABLED=1' in blocked.json['message']
    models = [{'id': 'chosen-model', 'name': 'Chosen Model', 'is_default': False}]
    catalog = {'models': models, 'cli_version': '0.172.0'}
    monkeypatch.setattr('classificator_app.web.list_codex_models', lambda: catalog)
    assert client.post('/settings/codex/models').json == {'ok': True, **catalog}
    assert client.post('/settings/ai', data={'provider': 'codex_cli', 'model': 'chosen-model'}).status_code == 302
    assert load_ai_settings()['api_model'] == 'chosen-model'


@pytest.mark.parametrize(('page', 'route', 'model'), [('', '/run', 'gpt-6.2-sol'), ('?page=generate', '/generate', 'gpt-6.2-astra')])
def test_task_uses_saved_codex_model_not_the_settings_test_model(monkeypatch, page, route, model):
    # Raise the auto-pick threshold so a weak classification match is sent to Codex.
    save_ai_settings({'provider': 'codex_cli', 'api_model': 'saved-model', 'confidence_threshold': '1'})
    models_used = []

    def codex_reply(system, user, *, model, **kwargs):
        models_used.append(model)
        if 'test description' in user:
            return '{"code":"TEST"}'
        if 'Generate realistic' in system:
            return '[{"code":"A1","description":"A motor vibrates on startup"}]'
        return '{"code":"A1","confidence":0.8,"reason":"test"}'

    monkeypatch.setattr('classificator_app.llm.run_codex', codex_reply)
    app = create_app()
    app.testing = True
    client = app.test_client()
    html = client.get('/' + page).get_data(as_text=True)
    assert f'action="{route}"' in html and 'saved-model' not in html
    assert 'id="ai-test-button"' not in html
    assert 'id="ai-test-button"' in client.get('/?page=settings').get_data(as_text=True)
    data = {'provider': 'codex_cli', 'model': model}
    assert client.post('/settings/ai/test', data=data).json['ok']

    def xlsx(headers, row):
        file = BytesIO()
        workbook = Workbook()
        workbook.active.append(headers)
        workbook.active.append(row)
        workbook.save(file)
        file.seek(0)
        return file

    data['classificator_file'] = (xlsx(['category', 'describing'], ['A1', 'Motor vibration']), 'book.xlsx')
    if route == '/run':
        data['confidence_threshold'] = '0'
        data['target_file'] = (xlsx(['description'], ['Motor runs loudly']), 'reports.xlsx')
    response = client.post(route, data=data)
    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=5)
    job = web.JOBS.snapshot(job_id)
    assert job['status'] == 'done', job
    assert job['settings']['api_model'] == 'saved-model'
    assert job['settings']['confidence_threshold'] == '1'
    assert models_used == [model, 'saved-model']
    assert load_ai_settings()['api_model'] == 'saved-model'
