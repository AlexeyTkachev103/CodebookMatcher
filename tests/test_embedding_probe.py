import os
from urllib.error import HTTPError

import pytest

from classificator_app import web
from classificator_app.ai_settings import load_ai_settings
from classificator_app.embedding_search import EmbeddingSearch
from make_demo import DEMO


@pytest.fixture
def client():
    app = web.create_app()
    app.testing = True
    return app.test_client()


def test_probe_uses_unsaved_settings_and_fictional_examples_only(client, monkeypatch):
    settings_html = client.get('/?page=settings').get_data(as_text=True)
    assert 'id="embedding-test-button"' in settings_html
    assert 'data-url="/settings/embedding/test"' in settings_html
    monkeypatch.setattr(web, '_current_references', lambda: pytest.fail('Probe must not read stored references'))
    texts = []
    example = 'Air escaping at the pneumatic coupling'

    def embed(self, text):
        texts.append(text)
        assert self.model == 'demo-model'
        assert self.base_url == 'http://localhost:11434'
        return [1, 0] if text in {example, 'A joint in the compressed gas line is leaking'} else [0, 1]

    monkeypatch.setattr(EmbeddingSearch, '_embed', embed)
    response = client.post('/settings/embedding/test', data={
        'embedding_backend': 'ollama', 'embedding_model': 'demo-model',
        'embedding_base_url': 'http://localhost:11434', 'embedding_min_similarity': '0.5',
    })
    assert response.status_code == 200
    data = response.get_json()
    assert data['ok'] and data['expected_code'] == 'M02' and data['threshold'] == 0.5
    assert data['matches'] == [{'code': 'M02', 'text': example, 'score': 1.0}]
    assert set(texts) == {data['query']} | {text for _, text in DEMO['expert.xlsx'][1:]}
    saved = load_ai_settings()
    assert saved['embedding_backend'] == 'fastembed' and saved['embedding_enabled'] == 'false'


def test_probe_reports_no_match_above_configured_threshold(client, monkeypatch):
    def embed(self, text):
        return [1, 0] if text.startswith('A joint') else [1, 1]

    monkeypatch.setattr(EmbeddingSearch, '_embed', embed)
    data = client.post('/settings/embedding/test', data={
        'embedding_backend': 'ollama', 'embedding_min_similarity': '0.9',
    }).get_json()
    assert data['ok'] is False and data['connection_ok'] is True
    assert data['matches'] == []
    assert 'threshold' in data['message']


def test_probe_surfaces_backend_errors(client, monkeypatch):
    def fail(self, text):
        raise HTTPError(self.base_url, 404, 'Model not found', {}, None)

    monkeypatch.setattr(EmbeddingSearch, '_embed', fail)
    data = client.post('/settings/embedding/test', data={'embedding_backend': 'ollama'}).get_json()
    assert data['ok'] is False
    assert 'installed model' in data['message']


def test_probe_requires_login():
    client = web.create_app().test_client()
    response = client.post('/settings/embedding/test')
    assert response.status_code == 302
    assert response.headers['Location'].startswith('/login')


@pytest.mark.skipif(os.environ.get('RUN_FASTEMBED') != '1', reason='opt in to loading the real FastEmbed model')
def test_live_fastembed_demo_query(client, tmp_path):
    data = client.post('/settings/embedding/test', data={'embedding_backend': 'fastembed'}).get_json()
    assert data['ok'], data
    assert data['matches'][0]['code'] == 'M02'
    assert not (tmp_path / 'vectors.db').exists()
