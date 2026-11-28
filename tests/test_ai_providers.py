import json

import pytest

from classificator_app.ai_settings import chat_profiles, load_ai_settings, resolve_api_key, save_ai_settings, select_chat_settings
from classificator_app.llm import ChatLLM
from classificator_app.web import create_app


class Response:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.data).encode()


ANSWER = '{"code":"TEST"}'
RESPONSES = {'output': [{'type': 'reasoning'}, {'type': 'message', 'content': [{'type': 'output_text', 'text': ANSWER}]}]}


@pytest.mark.parametrize(('provider', 'base', 'endpoint', 'header', 'auth', 'shape', 'data'), [
    ('ollama_cloud', '', 'https://ollama.com/api/chat', 'Authorization', 'Bearer demo', 'messages',
     {'message': {'content': ANSWER}}),
    ('anthropic', 'https://other.invalid', 'https://api.anthropic.com/v1/messages', 'X-api-key', 'demo', 'system',
     {'content': [{'type': 'thinking'}, {'type': 'text', 'text': ANSWER}]}),
    ('openai', '', 'https://api.openai.com/v1/responses', 'Authorization', 'Bearer demo', 'instructions', RESPONSES),
    ('codex', '', 'https://api.openai.com/v1/responses', 'Authorization', 'Bearer demo', 'instructions', RESPONSES),
    ('custom', 'https://other.invalid/v1', 'https://other.invalid/v1/chat/completions', 'Authorization', 'Bearer demo',
     'messages', {'choices': [{'message': {'content': ANSWER}}]}),
])
def test_provider_protocol(provider, base, endpoint, header, auth, shape, data, monkeypatch):
    def send(request, timeout):
        assert request.full_url == endpoint
        assert request.get_header(header) == auth
        assert header not in request.headers  # secrets are not forwarded on redirects
        payload = json.loads(request.data)
        assert payload['model'] == 'example-model'
        assert shape in payload
        if provider == 'anthropic':
            assert request.get_header('Anthropic-version') == '2023-06-01'
            assert payload['max_tokens'] > 0
        if provider in {'openai', 'codex'}:
            assert payload['store'] is False and 'temperature' not in payload
        if provider == 'ollama_cloud':
            assert payload['stream'] is False and 'format' not in payload
        return Response(data)

    monkeypatch.setattr('classificator_app.llm.urlopen', send)
    llm = ChatLLM(provider=provider, api_base_url=base, api_key='demo', model='example-model')
    assert llm.choose_code('description', [{'code': 'TEST'}]) == {'code': 'TEST'}


def test_profiles_preserve_legacy_credentials_and_isolate_custom_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'openai-env-key')
    path = tmp_path / 'ai_settings.json'
    path.write_text(json.dumps({'provider': 'api', 'api_model': 'old/model', 'api_key': 'legacy-secret'}))
    save_ai_settings({'provider': 'anthropic', 'api_key': 'anthropic-secret'}, path)
    assert load_ai_settings(path)['api_model'] == 'claude-sonnet-4-6'
    assert resolve_api_key(path=path) == 'anthropic-secret'
    public = chat_profiles(path)
    assert 'anthropic-secret' not in str(public) and 'legacy-secret' not in str(public)
    assert public['api']['api_model'] == 'old/model'
    save_ai_settings({'provider': 'api'}, path)
    assert resolve_api_key(path=path) == 'legacy-secret'
    save_ai_settings({'provider': 'custom', 'api_base_url': 'https://one.invalid/v1', 'api_key': 'custom-key'}, path)
    assert resolve_api_key(path=path) == 'custom-key'
    assert resolve_api_key({'provider': 'custom', 'api_base_url': 'https://two.invalid/v1'}, path) == ''
    save_ai_settings({'provider': 'custom', 'api_base_url': 'https://two.invalid/v1'}, path)
    assert resolve_api_key(path=path) == ''
    save_ai_settings({'provider': 'codex'}, path)
    assert resolve_api_key(path=path) == 'openai-env-key'


def test_api_and_web_can_select_new_providers_without_sending_old_key():
    save_ai_settings({'provider': 'anthropic', 'api_key': 'claude-secret'})
    requested = select_chat_settings({'provider': 'codex'})
    assert requested['api_base_url'] == 'https://api.openai.com/v1'
    assert requested['api_key_env'] == 'OPENAI_API_KEY'
    assert resolve_api_key(requested) != 'claude-secret'
    app = create_app()
    app.testing = True
    client = app.test_client()
    assert client.post('/api/v1/settings', json={'provider': 'codex', 'api_model': 'gpt-5.2-codex'}).get_json()['provider'] == 'codex'
    assert client.post('/api/v1/settings', json=[]).status_code == 400
    page = client.get('/?page=settings').get_data(as_text=True)
    assert 'AI provider guide' in page and 'Semantic search provider guide' in page
    assert 'value="openai" selected' in page and 'claude-secret' not in page
    assert '<option value="codex"' not in page
    assert 'value="gpt-5.2-codex"' in page


def test_saving_consolidated_openai_option_keeps_active_legacy_codex_key():
    save_ai_settings({'provider': 'openai', 'api_key': 'separate-project-key'})
    save_ai_settings({'provider': 'codex', 'api_key': 'legacy-codex-key', 'api_model': 'gpt-5.2-codex'})
    app = create_app()
    app.testing = True
    assert app.test_client().post('/settings/ai', data={
        'provider': 'openai', 'model': 'gpt-5.2-codex', 'api_key': '',
    }).status_code == 302
    assert load_ai_settings()['provider'] == 'openai'
    assert resolve_api_key() == 'legacy-codex-key'


def test_unsaved_custom_endpoint_uses_explicit_environment_key(monkeypatch):
    monkeypatch.setenv('TEST_CUSTOM_KEY', 'explicit-token')
    save_ai_settings({'provider': 'custom', 'api_base_url': 'https://saved.invalid/v1', 'api_key': 'old-token'})

    def send(request, timeout):
        assert request.full_url == 'https://unsaved.invalid/v1/chat/completions'
        assert request.get_header('Authorization') == 'Bearer explicit-token'
        return Response({'choices': [{'message': {'content': ANSWER}}]})

    monkeypatch.setattr('classificator_app.llm.urlopen', send)
    app = create_app()
    app.testing = True
    response = app.test_client().post('/settings/ai/test', data={
        'provider': 'custom', 'api_base_url': 'https://unsaved.invalid/v1', 'model': 'my-model',
        'api_key_env': 'TEST_CUSTOM_KEY',
    })
    assert response.get_json()['ok'] is True
    assert load_ai_settings()['api_base_url'] == 'https://saved.invalid/v1'
    assert resolve_api_key() == 'old-token'


def test_hosted_embedding_test_uses_selected_endpoint_and_separate_key(monkeypatch):
    monkeypatch.setenv('DEMO_EMBEDDING_KEY', 'embedding-token')
    save_ai_settings({'provider': 'openai', 'api_key': 'chat-token'})

    def send(request, timeout):
        assert request.full_url == 'https://semantic.invalid/v1/embeddings'
        assert request.get_header('Authorization') == 'Bearer embedding-token'
        assert 'Authorization' not in request.headers
        payload = json.loads(request.data)
        assert payload['model'] == 'embedding-model'
        text = payload['input']
        coords = [1, 0] if text.startswith(('A joint', 'Air escaping')) else [0, 1]
        return Response({'data': [{'embedding': coords}]})

    monkeypatch.setattr('classificator_app.embedding_search.urlopen', send)
    app = create_app()
    app.testing = True
    response = app.test_client().post('/settings/embedding/test', data={
        'embedding_backend': 'api', 'embedding_model': 'embedding-model',
        'embedding_base_url': 'https://semantic.invalid/v1', 'embedding_api_key_env': 'DEMO_EMBEDDING_KEY',
    })
    assert response.get_json()['ok'] is True
    assert response.get_json()['matches'][0]['code'] == 'M02'
