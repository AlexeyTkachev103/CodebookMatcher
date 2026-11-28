import io
import json
from urllib.error import HTTPError

from openpyxl import Workbook, load_workbook
import pytest

from classificator_app import web
from classificator_app.ai_settings import embedding_profiles, load_ai_settings, resolve_embedding_key, save_ai_settings
from make_demo import make_demo


class VectorResponse(io.BytesIO):
    def __init__(self, vector):
        super().__init__(json.dumps({'data': [{'embedding': vector}]}).encode())


@pytest.fixture
def client():
    app = web.create_app()
    app.testing = True
    return app.test_client()


@pytest.mark.parametrize(('provider', 'url', 'model'), [
    ('openai', 'https://api.openai.com/v1', 'text-embedding-3-small'),
    ('openrouter', 'https://openrouter.ai/api/v1', 'openai/text-embedding-3-small'),
])
def test_hosted_presets_accept_pasted_key_before_save(client, monkeypatch, provider, url, model):
    def send(request, timeout):
        assert request.full_url == url + '/embeddings'
        assert request.get_header('Authorization') == 'Bearer unsaved-key'
        payload = json.loads(request.data)
        assert payload['model'] == model
        key_text = payload['input'].startswith(('A joint', 'Air escaping'))
        return VectorResponse([1, 0] if key_text else [0, 1])

    monkeypatch.setattr('classificator_app.embedding_search.urlopen', send)
    probe = client.post('/settings/embedding/test', data={
        'embedding_backend': provider, 'embedding_api_key': 'unsaved-key', 'embedding_base_url': 'https://ignored.invalid/v1',
    }).get_json()
    assert probe['ok'] and probe['connection_ok']
    assert probe['model'] == model and probe['matches'][0]['code'] == 'M02'
    assert 'unsaved-key' not in str(probe)
    assert load_ai_settings()['embedding_backend'] == 'fastembed'


def test_embedding_profiles_preserve_model_and_keep_keys_bound_to_endpoint(tmp_path, monkeypatch):
    path = tmp_path / 'settings.json'
    path.write_text(json.dumps({'embedding_backend': 'api', 'embedding_model': 'old/model',
                                'embedding_base_url': 'https://old.invalid/v1', 'embedding_api_key_env': 'LEGACY_EMBED'}))
    monkeypatch.setenv('LEGACY_EMBED', 'env-key')
    settings = load_ai_settings(path)
    assert resolve_embedding_key(settings, path=path) == 'env-key'
    first = {'embedding_backend': 'api', 'embedding_base_url': 'https://old.invalid/v1', 'embedding_api_key': 'saved-key'}
    save_ai_settings(first, path)
    save_ai_settings({'embedding_backend': 'openai', 'embedding_api_key': 'openai-key'}, path)
    assert resolve_embedding_key(load_ai_settings(path), path=path) == 'openai-key'
    saved = save_ai_settings({'embedding_backend': 'api', 'embedding_base_url': 'https://old.invalid/v1/'}, path)
    assert saved['embedding_model'] == 'old/model' and saved['embedding_key_saved'] == 'true'
    assert resolve_embedding_key(saved, path=path) == 'saved-key'
    assert 'saved-key' not in str(embedding_profiles(path)) and 'openai-key' not in str(saved)
    changed = save_ai_settings({'embedding_base_url': 'https://new.invalid/v1'}, path)
    assert changed['embedding_key_saved'] == 'false' and resolve_embedding_key(changed, path=path) == ''
    save_ai_settings({'embedding_backend': 'openai'}, path)
    cleared = save_ai_settings({'embedding_clear_key': '1'}, path)
    assert cleared['embedding_key_saved'] == 'false'


@pytest.mark.parametrize(('code', 'body', 'hint'), [
    (401, {}, 'key was rejected'), (403, {}, 'lacks access'), (404, {}, 'model ID'),
    (429, {'error': {'code': 'insufficient_quota'}}, 'credits are exhausted'), (429, {}, 'rate-limited'),
])
def test_probe_explains_hosted_errors(client, monkeypatch, code, body, hint):
    def send(request, timeout):
        raise HTTPError(request.full_url, code, 'internal details', {}, io.BytesIO(json.dumps(body).encode()))

    monkeypatch.setattr('classificator_app.embedding_search.urlopen', send)
    data = client.post('/settings/embedding/test', data={'embedding_backend': 'openai', 'embedding_api_key': 'x'}).get_json()
    assert data['ok'] is False and data['connection_ok'] is False
    assert hint in data['message'] and data['error_type'] == f'HTTP {code}'
    assert 'internal details' not in str(data)


def test_probe_validates_key_and_custom_base_url_before_sending(client, monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setattr('classificator_app.embedding_search.urlopen', lambda *args, **kwargs: pytest.fail('Unexpected request'))
    missing = client.post('/settings/embedding/test', data={'embedding_backend': 'openai'}).get_json()
    assert missing['ok'] is False and 'environment variable is empty' in missing['message']
    invalid = client.post('/settings/embedding/test', data={
        'embedding_backend': 'api', 'embedding_base_url': 'https://some.invalid/v1/embeddings', 'embedding_model': 'custom-model',
    }).get_json()
    assert invalid['ok'] is False and 'base URL without' in invalid['message']


def test_saved_hosted_embeddings_are_used_in_job_and_fallback_is_reported(client, monkeypatch, tmp_path):
    demo = tmp_path / 'demo'
    make_demo(demo)
    source = tmp_path / 'targets.xlsx'
    workbook = Workbook()
    workbook.active.append(['description'])
    workbook.active.append(['Whoosh'])
    workbook.active.append(['A hiss'])
    workbook.save(source)
    requests = []
    fail_on_query = False

    def send(request, timeout):
        text = json.loads(request.data)['input']
        requests.append(text)
        assert request.full_url == 'https://semantic.invalid/v1/embeddings'
        assert request.get_header('Authorization') == 'Bearer saved-embedding-key'
        if fail_on_query and text == 'Whoosh':
            raise HTTPError(request.full_url, 401, 'response body not logged', {}, None)
        return VectorResponse([1, 0] if text in {'Whoosh', 'A hiss'} or 'Compressed air leak' in text else [0, 1])

    monkeypatch.setattr('classificator_app.embedding_search.urlopen', send)
    response = client.post('/settings/ai', data={
        'provider': 'none', 'embedding_enabled': 'true', 'embedding_backend': 'api',
        'embedding_base_url': 'https://semantic.invalid/v1', 'embedding_model': 'my-model', 'embedding_api_key': 'saved-embedding-key',
    })
    assert response.status_code == 302
    app = web.create_app()
    app.testing = True
    new_client = app.test_client()
    page = new_client.get('/?page=settings').get_data(as_text=True)
    assert 'value="api" selected' in page and 'saved-embedding-key' not in page

    def run():
        with (demo / 'classificator.xlsx').open('rb') as codes, source.open('rb') as reports:
            resp = new_client.post('/run', data={'classificator_file': (codes, 'book.xlsx'), 'target_file': (reports, 'reports.xlsx')})
        job_id = resp.headers['Location'].rsplit('/', 1)[-1]
        web.JOBS.wait(job_id, timeout=5)
        return web.JOBS.snapshot(job_id)

    job = run()
    assert job['status'] == 'done' and 'embedding warmup complete' in str(job['logs'])
    result = load_workbook(web.RESULT_DIR / job['result']['code_file'], read_only=True)
    try:
        assert result.active['A2'].value == 'M02'
    finally:
        result.close()

    requests.clear()
    fail_on_query = True
    job = run()
    assert job['status'] == 'done'
    assert 'HTTP 401' in str(job['logs']) and 'Continuing without embeddings' in str(job['logs'])
    assert 'saved-embedding-key' not in str(job) and 'A hiss' not in requests

    requests.clear()
    save_ai_settings({'embedding_max_candidates': '0'})
    job = run()
    assert job['status'] == 'done' and 'set to 0' in str(job['logs'])
    assert not requests
