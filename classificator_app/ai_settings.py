from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .ai_providers import CHAT_PROVIDERS, EMBEDDING_PROVIDERS
from .config import get_data_dir


def _path(path: str | Path | None) -> Path:
    return get_data_dir() / 'ai_settings.json' if path is None else Path(path)

DEFAULT_SUGGESTION_MODE = 'classic'
REPORT_BATCH_SIZES = (1, 5, 10, 50)
DEFAULT_REPORT_BATCH_SIZE = REPORT_BATCH_SIZES[0]
SUGGESTION_MODES = {
    'classic': 'Classic',
    'all_candidates': 'All candidates',
    'pilot24': 'Evidence pilot — up to 24 codes',
    'pilot18': 'Evidence pilot — up to 18 codes',
}

DEFAULT_AI_SETTINGS = {
    'provider': 'none',
    'api_base_url': 'https://openrouter.ai/api/v1',
    'api_model': 'openai/gpt-oss-20b:free',
    'api_key_env': 'OPENROUTER_API_KEY',
    'api_key': '',
    'api_key_saved': 'false',
    'api_key_display': '',
    'api_key_length': '0',
    'ollama_base_url': 'http://127.0.0.1:11434',
    'ollama_model': 'qwen3.5:4b',
    'embedding_enabled': 'false',
    'embedding_backend': 'fastembed',
    'embedding_base_url': 'http://127.0.0.1:11434',
    'embedding_model': 'nomic-embed-text',
    'embedding_api_key_env': '',
    # Classification accuracy (see pipeline.classify_rows / merge_candidates).
    'confidence_threshold': '0.72',
    'example_boost': '1.25',
    'max_candidates': '12',
    'embedding_min_similarity': '0.35',
    'embedding_max_candidates': '6',
}


def _env_defaults() -> dict[str, str]:
    return {
        'provider': os.environ.get('DEFAULT_AI_PROVIDER', DEFAULT_AI_SETTINGS['provider']),
        'api_base_url': os.environ.get('DEFAULT_API_BASE_URL', DEFAULT_AI_SETTINGS['api_base_url']),
        'api_model': os.environ.get('DEFAULT_API_MODEL', DEFAULT_AI_SETTINGS['api_model']),
        'api_key_env': os.environ.get('DEFAULT_API_KEY_ENV', DEFAULT_AI_SETTINGS['api_key_env']),
        'api_key': '',
        'api_key_saved': 'false',
        'api_key_display': '',
        'api_key_length': '0',
        'ollama_base_url': os.environ.get('OLLAMA_BASE_URL', DEFAULT_AI_SETTINGS['ollama_base_url']),
        'ollama_model': os.environ.get('OLLAMA_MODEL', DEFAULT_AI_SETTINGS['ollama_model']),
        'embedding_enabled': os.environ.get('EMBEDDING_ENABLED', DEFAULT_AI_SETTINGS['embedding_enabled']),
        'embedding_backend': os.environ.get('EMBEDDING_BACKEND', DEFAULT_AI_SETTINGS['embedding_backend']),
        'embedding_base_url': os.environ.get('EMBEDDING_BASE_URL', DEFAULT_AI_SETTINGS['embedding_base_url']),
        'embedding_model': os.environ.get('EMBEDDING_MODEL', DEFAULT_AI_SETTINGS['embedding_model']),
        'embedding_api_key_env': os.environ.get('EMBEDDING_API_KEY_ENV', ''),
        'confidence_threshold': os.environ.get('CONFIDENCE_THRESHOLD', DEFAULT_AI_SETTINGS['confidence_threshold']),
        'example_boost': os.environ.get('EXAMPLE_BOOST', DEFAULT_AI_SETTINGS['example_boost']),
        'max_candidates': os.environ.get('MAX_CANDIDATES', DEFAULT_AI_SETTINGS['max_candidates']),
        'embedding_min_similarity': os.environ.get('EMBEDDING_MIN_SIMILARITY', DEFAULT_AI_SETTINGS['embedding_min_similarity']),
        'embedding_max_candidates': os.environ.get('EMBEDDING_MAX_CANDIDATES', DEFAULT_AI_SETTINGS['embedding_max_candidates']),
    }


def _read_raw(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _mask_api_key(secret: str) -> str:
    if not secret:
        return ''
    visible = 8 if len(secret) > 12 else 0
    hidden = max(len(secret) - visible, 0)
    return secret[:visible] + ('•' * hidden)


_API_FIELDS = ('api_base_url', 'api_model', 'api_key_env')
_PRIVATE_FIELDS = {'api_key', 'api_key_saved', 'api_key_display', 'api_key_length', 'embedding_key_saved'}
_EMBED_FIELDS = ('embedding_base_url', 'embedding_model', 'embedding_api_key_env')


def _profiles(raw: dict) -> dict[str, dict]:
    data = raw.get('chat_profiles')
    if isinstance(data, dict):
        profiles = {name: dict(profile) for name, profile in data.items() if isinstance(profile, dict)}
    else:
        # Migrate the single API profile from earlier releases without losing its key.
        profiles = {'api': {field: raw[field] for field in (*_API_FIELDS, 'api_key') if raw.get(field) is not None}}
    # If the old key-based Codex preset is active, the consolidated UI must
    # inherit exactly that profile, not a different saved OpenAI project key.
    if raw.get('provider', os.environ.get('DEFAULT_AI_PROVIDER')) == 'codex':
        profiles['openai'] = {'api_model': CHAT_PROVIDERS['codex'].model, **profiles.get('codex', {})}
    return profiles


def _profile(provider: str, profiles: dict[str, dict]) -> dict[str, str]:
    preset = CHAT_PROVIDERS[provider]
    if provider == 'api':
        result = {field: _env_defaults()[field] for field in _API_FIELDS}
    else:
        result = dict(zip(_API_FIELDS, (preset.url, preset.model, preset.key_env)))
    saved = profiles.get(provider, {})
    for field in _API_FIELDS:
        if saved.get(field) is not None and (field != 'api_base_url' or preset.editable_url):
            result[field] = str(saved[field])
    return result


def chat_profiles(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    profiles = _profiles(_read_raw(_path(path)))
    return {name: _profile(name, profiles) for name in CHAT_PROVIDERS if name != 'ollama'}


def _embedding_profiles(raw: dict) -> dict[str, dict]:
    data = raw.get('embedding_profiles')
    if isinstance(data, dict):
        return {name: dict(profile) for name, profile in data.items() if isinstance(profile, dict)}
    # The earlier flat config is associated only with its originally selected backend.
    backend = raw.get('embedding_backend', _env_defaults()['embedding_backend'])
    if isinstance(backend, str) and backend in EMBEDDING_PROVIDERS:
        return {backend: {field: raw[field] for field in _EMBED_FIELDS if raw.get(field) is not None}}
    return {}


def _embedding_profile(backend: str, profiles: dict[str, dict]) -> dict[str, str]:
    preset = EMBEDDING_PROVIDERS[backend]
    profile = dict(zip(_EMBED_FIELDS, (preset.url, preset.model, preset.key_env)))
    if backend == 'ollama':
        profile['embedding_base_url'] = os.environ.get('EMBEDDING_BASE_URL') or _env_defaults()['ollama_base_url']
    # Environment defaults belong to their selected backend, not every provider in the picker.
    if backend == _env_defaults()['embedding_backend']:
        for field in _EMBED_FIELDS:
            if value := os.environ.get(field.upper()):
                profile[field] = value
    return _overlay_embedding_profile(backend, profile, profiles.get(backend, {}))


def _overlay_embedding_profile(backend: str, profile: dict, fields) -> dict[str, str]:
    preset = EMBEDDING_PROVIDERS[backend]
    result = {field: str(fields[field]).strip() if fields.get(field) is not None else profile[field]
              for field in _EMBED_FIELDS}
    if not preset.editable_url:
        result['embedding_base_url'] = preset.url
    if backend == 'fastembed' and '/' not in result['embedding_model']:
        result['embedding_model'] = preset.model
    if preset.protocol != 'embeddings':
        result['embedding_api_key_env'] = ''
    return result


def embedding_profiles(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    saved = _embedding_profiles(_read_raw(_path(path)))
    return {backend: {**_embedding_profile(backend, saved),
                      'key_saved': 'true' if saved.get(backend, {}).get('embedding_api_key') else 'false'}
            for backend in EMBEDDING_PROVIDERS}


def select_embedding_settings(values, path: str | Path | None = None) -> dict[str, str]:
    defaults = load_ai_settings(path)
    backend = values.get('embedding_backend') or defaults['embedding_backend']
    if not isinstance(backend, str) or backend not in EMBEDDING_PROVIDERS:
        raise ValueError('Unknown embedding backend.')
    saved = _embedding_profiles(_read_raw(_path(path)))
    profile = _embedding_profile(backend, saved)
    effective = _overlay_embedding_profile(backend, profile, values)
    if (effective['embedding_base_url'].rstrip('/') != profile['embedding_base_url'].rstrip('/')
            and values.get('embedding_api_key_env') is None):
        effective['embedding_api_key_env'] = ''
    return {**defaults, **effective, 'embedding_backend': backend,
            'embedding_min_similarity': str(values.get('embedding_min_similarity', defaults['embedding_min_similarity'])).strip()}


def resolve_embedding_key(settings: dict, values=None, path: str | Path | None = None) -> str:
    backend = settings['embedding_backend']
    if EMBEDDING_PROVIDERS[backend].protocol != 'embeddings':
        return ''
    values = values or {}
    if typed := str(values.get('embedding_api_key') or '').strip():
        return typed
    profiles = _embedding_profiles(_read_raw(_path(path)))
    saved = profiles.get(backend, {})
    previous = _embedding_profile(backend, profiles)
    same_endpoint = previous['embedding_base_url'].rstrip('/') == settings['embedding_base_url'].rstrip('/')
    if same_endpoint and values.get('embedding_clear_key') != '1' and saved.get('embedding_api_key'):
        return str(saved['embedding_api_key'])
    return os.environ.get(settings.get('embedding_api_key_env', ''), '')


def load_ai_settings(path: str | Path | None = None) -> dict[str, str]:
    settings = _env_defaults()
    raw = _read_raw(_path(path))
    for field in settings.keys() - _PRIVATE_FIELDS - set(_API_FIELDS) - set(_EMBED_FIELDS):
        if raw.get(field) is not None:
            settings[field] = str(raw[field])
    provider = settings['provider']
    if provider not in CHAT_PROVIDERS:
        settings['provider'] = 'none'
    owner = provider if provider in CHAT_PROVIDERS and provider != 'ollama' else 'api'
    profiles = _profiles(raw)
    settings.update(_profile(owner, profiles))
    if secret := str(profiles.get(owner, {}).get('api_key') or ''):
        settings.update(api_key_saved='true', api_key_display=_mask_api_key(secret), api_key_length=str(len(secret)))
    backend = settings['embedding_backend']
    if backend not in EMBEDDING_PROVIDERS:
        backend = settings['embedding_backend'] = 'fastembed'
    embedded = embedding_profiles(path)[backend]
    settings.update({field: embedded[field] for field in _EMBED_FIELDS})
    settings['embedding_key_saved'] = embedded['key_saved']
    return settings


def _classification_settings(raw: dict) -> dict[str, str | int]:
    mode = raw.get('suggest_mode')
    size = raw.get('report_batch_size')
    return {
        'suggest_mode': mode if isinstance(mode, str) and mode in SUGGESTION_MODES else DEFAULT_SUGGESTION_MODE,
        'report_batch_size': size if type(size) is int and size in REPORT_BATCH_SIZES else DEFAULT_REPORT_BATCH_SIZE,
    }


def load_classification_settings(path: str | Path | None = None) -> dict[str, str | int]:
    return _classification_settings(_read_raw(_path(path)))


def save_ai_settings(values: dict[str, Any], path: str | Path | None = None, *,
                     suggest_mode: str | None = None, report_batch_size: int | None = None) -> dict[str, str]:
    if suggest_mode is not None and suggest_mode not in SUGGESTION_MODES:
        raise ValueError('Unknown suggestion mode')
    if report_batch_size is not None and (type(report_batch_size) is not int or report_batch_size not in REPORT_BATCH_SIZES):
        raise ValueError('Unknown report batch size')
    p = _path(path)
    raw = _read_raw(p)
    profiles = _profiles(raw)
    current = load_ai_settings(p)
    stored = {field: str(values[field]).strip() if values.get(field) is not None else current[field]
              for field in current.keys() - _PRIVATE_FIELDS - set(_API_FIELDS) - set(_EMBED_FIELDS)}
    # Web Classification preferences are not part of the REST settings schema.
    stored.update(_classification_settings(raw))
    if suggest_mode is not None:
        stored['suggest_mode'] = suggest_mode
    if report_batch_size is not None:
        stored['report_batch_size'] = report_batch_size
    provider = stored['provider']
    if provider not in CHAT_PROVIDERS:
        stored['provider'] = 'none'
    if provider != 'ollama':
        owner = provider if provider in CHAT_PROVIDERS else 'api'
        previous = _profile(owner, profiles)
        profile = previous.copy()
        for field in _API_FIELDS:
            if values.get(field) is not None and (field != 'api_base_url' or CHAT_PROVIDERS[owner].editable_url):
                profile[field] = str(values[field]).strip()
        same_endpoint = previous['api_base_url'].rstrip('/') == profile['api_base_url'].rstrip('/')
        if not same_endpoint and values.get('api_key_env') is None:
            profile['api_key_env'] = ''
        old_key = str(profiles.get(owner, {}).get('api_key') or '')
        key = str(values.get('api_key') or '').strip()
        if owner != 'codex_cli':
            if key and key != _mask_api_key(old_key):
                profile['api_key'] = key
            elif old_key and same_endpoint:
                profile['api_key'] = old_key
        profiles[owner] = profile
    stored['chat_profiles'] = profiles
    embedding = _embedding_profiles(raw)
    effective = select_embedding_settings(values, p)
    backend = stored['embedding_backend'] = effective['embedding_backend']
    profile = {field: effective[field] for field in _EMBED_FIELDS}
    previous = _embedding_profile(backend, embedding)
    if EMBEDDING_PROVIDERS[backend].protocol == 'embeddings':
        if key := str(values.get('embedding_api_key') or '').strip():
            profile['embedding_api_key'] = key
        elif (values.get('embedding_clear_key') != '1'
              and previous['embedding_base_url'].rstrip('/') == profile['embedding_base_url'].rstrip('/')
              and embedding.get(backend, {}).get('embedding_api_key')):
            profile['embedding_api_key'] = embedding[backend]['embedding_api_key']
    embedding[backend] = profile
    stored['embedding_profiles'] = embedding
    p.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=p.parent, encoding='utf-8', delete=False) as handle:
        tmp = Path(handle.name)
        json.dump(stored, handle, ensure_ascii=False, indent=2)
    try:
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)
    return load_ai_settings(p)


def select_chat_settings(values, defaults: dict | None = None) -> dict[str, str]:
    defaults = defaults if defaults is not None else load_ai_settings()
    provider = values.get('provider') or 'base'
    if not isinstance(provider, str):
        provider = 'none'
    if provider == 'base':
        return {**defaults, 'provider': defaults['provider']}
    if provider not in CHAT_PROVIDERS:
        return {**defaults, 'provider': 'none'}
    if provider == 'ollama':
        return {**defaults, 'provider': provider,
                **{field: str(values.get(field) or defaults[field]).strip() for field in ('ollama_base_url', 'ollama_model')}}
    preset = CHAT_PROVIDERS[provider]
    if provider == defaults['provider']:
        base = {field: defaults[field] for field in _API_FIELDS}
    else:
        base = chat_profiles()[provider]
    model = values.get('model', values.get('api_model'))
    if model is None or (not model and provider != 'codex_cli'):
        model = base['api_model']
    return {
        **defaults, 'provider': provider,
        'api_base_url': str(values.get('api_base_url') or base['api_base_url']).strip() if preset.editable_url else preset.url,
        'api_model': str(model).strip(),
        'api_key_env': str(values.get('api_key_env') if values.get('api_key_env') is not None else base['api_key_env']).strip(),
    }


def resolve_api_key(settings: dict[str, Any] | None = None, path: str | Path | None = None) -> str:
    settings = settings or load_ai_settings(path)
    provider = settings.get('provider', 'none')
    if provider in {'ollama', 'codex_cli'}:
        return ''
    if provider not in CHAT_PROVIDERS:
        provider = 'api'
    profiles = _profiles(_read_raw(_path(path)))
    profile = _profile(provider, profiles)
    if str(settings.get('api_base_url', profile['api_base_url'])).rstrip('/') != profile['api_base_url'].rstrip('/'):
        # A task override may use a different endpoint, but not a saved credential for another one.
        return ''
    if key := profiles.get(provider, {}).get('api_key'):
        return str(key)
    return os.environ.get(str(settings.get('api_key_env', profile['api_key_env'])), '')
