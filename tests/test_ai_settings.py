from pathlib import Path

from classificator_app.ai_settings import load_ai_settings, save_ai_settings, resolve_api_key


def test_ai_settings_save_and_load_persist_across_calls(tmp_path):
    path = tmp_path / 'ai_settings.json'
    saved = save_ai_settings({
        'provider': 'api',
        'api_base_url': 'https://example.test/v1',
        'api_model': 'vendor/model',
        'api_key_env': 'MY_API_KEY',
        'ollama_base_url': 'http://127.0.0.1:11434',
        'ollama_model': 'local-model',
    }, path)

    loaded = load_ai_settings(path)

    assert saved['provider'] == 'api'
    assert loaded['api_model'] == 'vendor/model'
    assert loaded['api_key_env'] == 'MY_API_KEY'
    assert loaded['ollama_model'] == 'local-model'


def test_ai_settings_defaults_when_file_missing(tmp_path):
    loaded = load_ai_settings(tmp_path / 'missing.json')

    assert loaded['provider'] == 'none'
    assert loaded['api_base_url'] == 'https://openrouter.ai/api/v1'
    assert loaded['api_model']
    assert loaded['ollama_base_url'] == 'http://127.0.0.1:11434'


def test_ai_settings_saves_api_key_value_but_load_masks_it(tmp_path):
    path = tmp_path / 'ai_settings.json'
    secret = 'sk-or-secret-value'

    saved = save_ai_settings({'api_key': secret}, path=path)
    loaded = load_ai_settings(path=path)

    assert saved['api_key_saved'] == 'true'
    assert loaded['api_key_saved'] == 'true'
    assert loaded['api_key'] == ''
    assert loaded['api_key_display'].startswith(secret[:8])
    assert '•' in loaded['api_key_display']
    assert loaded['api_key_length'] == str(len(secret))
    assert secret not in str(loaded)
    assert resolve_api_key(loaded, path=path) == secret


def test_blank_api_key_keeps_existing_saved_key(tmp_path):
    path = tmp_path / 'ai_settings.json'
    save_ai_settings({'api_key': 'sk-or-...alue'}, path=path)

    save_ai_settings({'api_model': 'new/model', 'api_key': ''}, path=path)
    loaded = load_ai_settings(path=path)

    assert loaded['api_model'] == 'new/model'
    assert loaded['api_key_saved'] == 'true'
    assert resolve_api_key(loaded, path=path) == 'sk-or-...alue'


def test_masked_api_key_display_keeps_existing_saved_key(tmp_path):
    path = tmp_path / 'ai_settings.json'
    save_ai_settings({'api_key': 'sk-or-v1-real-secret'}, path=path)
    loaded = load_ai_settings(path=path)

    save_ai_settings({'api_model': 'new/model', 'api_key': loaded['api_key_display']}, path=path)

    assert resolve_api_key(load_ai_settings(path), path=path) == 'sk-or-v1-real-secret'


def test_tuning_settings_saved_and_loaded(tmp_path):
    path = tmp_path / 'ai_settings.json'
    save_ai_settings({'confidence_threshold': '0.5', 'max_candidates': '20'}, path)
    loaded = load_ai_settings(path)
    assert loaded['confidence_threshold'] == '0.5'
    assert loaded['max_candidates'] == '20'
    # unspecified tuning keys keep their defaults
    assert loaded['example_boost'] == '1.25'
    assert loaded['embedding_min_similarity'] == '0.35'
    assert loaded['embedding_max_candidates'] == '6'
