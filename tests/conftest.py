import pytest


@pytest.fixture(autouse=True)
def isolate_deployment_data(monkeypatch, tmp_path):
    """Tests must not read or overwrite an installed app's workbooks or settings."""
    from classificator_app import web

    monkeypatch.setenv('PYTHON_DOTENV_DISABLED', '1')
    monkeypatch.setenv('CLASSIFICATOR_DATA_DIR', str(tmp_path))
    monkeypatch.delenv('CODEX_CLI_ENABLED', raising=False)
    for name in ('DEFAULT_AI_PROVIDER', 'DEFAULT_API_BASE_URL', 'DEFAULT_API_MODEL', 'DEFAULT_API_KEY_ENV',
                 'OLLAMA_BASE_URL', 'OLLAMA_MODEL', 'EMBEDDING_ENABLED', 'EMBEDDING_BACKEND',
                 'EMBEDDING_BASE_URL', 'EMBEDDING_MODEL', 'EMBEDDING_API_KEY_ENV', 'CONFIDENCE_THRESHOLD', 'EXAMPLE_BOOST',
                 'MAX_CANDIDATES', 'EMBEDDING_MIN_SIMILARITY', 'EMBEDDING_MAX_CANDIDATES'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(web, 'UPLOAD_DIR', tmp_path / 'uploads')
    monkeypatch.setattr(web, 'RESULT_DIR', tmp_path / 'results')
    monkeypatch.setattr(web, 'REFERENCE_SETTINGS_PATH', tmp_path / 'references.json')
    monkeypatch.setattr(web, 'REFERENCE_CLASSIFICATOR', tmp_path / 'references' / 'classificator.xlsx')
    monkeypatch.setattr(web, 'REFERENCE_TRAINING', [])
