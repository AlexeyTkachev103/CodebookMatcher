from pathlib import Path

from dotenv import dotenv_values
from openpyxl import Workbook, load_workbook
import pytest
from werkzeug.security import check_password_hash

from classificator_app import web
from classificator_app.embedding_search import EmbeddingSearch
import setup_local
from make_demo import make_demo


def test_setup_writes_credentials_once(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_local, '__file__', str(tmp_path / 'setup_local.py'))
    monkeypatch.setattr('sys.argv', ['setup_local.py', '--enable-api'])
    password = 'я'
    monkeypatch.setattr(setup_local, 'getpass', lambda prompt: password)
    assert setup_local.main() == 0
    env_file = tmp_path / '.env'
    values = dotenv_values(env_file)
    assert password not in env_file.read_text()
    assert check_password_hash(values['AUTH_PASSWORD_HASH'], password)
    assert values['APP_SECRET_KEY'] and values['API_TOKEN'] != values['APP_SECRET_KEY']
    with pytest.raises(SystemExit):
        setup_local.main()
    assert dotenv_values(env_file) == values


def test_saved_embedding_backend_retrieves_for_web_classification(tmp_path, monkeypatch):
    demo = tmp_path / 'demo'
    make_demo(demo)
    # Deliberately no lexical match. The selected backend supplies a semantic hit.
    workbook = Workbook()
    workbook.active.append(['description'])
    workbook.active.append(['Whoosh'])
    reports = tmp_path / 'reports.xlsx'
    workbook.save(reports)

    def embed(client, text):
        assert client.model == 'demo-model'
        return [1.0, 0.0] if text == 'Whoosh' or 'Compressed air leak' in text else [0.0, 1.0]

    monkeypatch.setattr(EmbeddingSearch, '_embed', embed)
    app = web.create_app()
    app.testing = True
    client = app.test_client()
    assert client.post('/settings/ai', data={
        'provider': 'none', 'embedding_enabled': 'true', 'embedding_backend': 'ollama', 'embedding_model': 'demo-model',
    }).status_code == 302
    assert 'value="ollama" selected' in client.get('/?page=settings').get_data(as_text=True)
    with (demo / 'classificator.xlsx').open('rb') as codebook, reports.open('rb') as source:
        response = client.post('/run', data={
            'classificator_file': (codebook, 'codebook.xlsx'), 'target_file': (source, 'reports.xlsx'),
        })
    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=5)
    job = web.JOBS.snapshot(job_id)
    assert job['status'] == 'done', job
    assert any('embedding: ollama' in line for line in job['logs'])
    result = load_workbook(Path(web.RESULT_DIR) / job['result']['code_file'], read_only=True)
    try:
        assert result.active['A2'].value == 'M02'
    finally:
        result.close()
