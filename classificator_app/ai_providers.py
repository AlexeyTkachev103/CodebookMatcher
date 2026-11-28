"""Provider presets shared by the UI, settings, and HTTP transports."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Provider:
    label: str
    protocol: str
    url: str = ''
    model: str = ''
    key_env: str = ''
    editable_url: bool = False
    needs_key: bool = True
    listed: bool = True


CHAT_PROVIDERS = {
    'api': Provider('OpenRouter / API', 'completions', 'https://openrouter.ai/api/v1',
                    'openai/gpt-oss-20b:free', 'OPENROUTER_API_KEY', editable_url=True, needs_key=False),
    'ollama': Provider('Local Ollama', 'ollama', 'http://127.0.0.1:11434', 'qwen3.5:4b',
                       editable_url=True, needs_key=False),
    'ollama_cloud': Provider('Ollama Cloud', 'ollama', 'https://ollama.com', 'gpt-oss:120b', 'OLLAMA_API_KEY'),
    'anthropic': Provider('Claude API (Anthropic)', 'messages', 'https://api.anthropic.com/v1',
                          'claude-sonnet-4-6', 'ANTHROPIC_API_KEY'),
    'openai': Provider('ChatGPT API', 'responses', 'https://api.openai.com/v1',
                       'gpt-5-mini', 'OPENAI_API_KEY'),
    # Retain the old ID for saved settings and callers of the REST API.
    'codex': Provider('ChatGPT API', 'responses', 'https://api.openai.com/v1',
                      'gpt-5.2-codex', 'OPENAI_API_KEY', listed=False),
    'codex_cli': Provider('Codex', 'codex_cli', needs_key=False),
    'custom': Provider('Custom (OpenAI-compatible)', 'completions', key_env='CUSTOM_API_KEY',
                       editable_url=True, needs_key=False),
}


EMBEDDING_PROVIDERS = {
    'fastembed': Provider('FastEmbed (local)', 'fastembed',
                          model='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', needs_key=False),
    'ollama': Provider('Ollama (local)', 'ollama', 'http://127.0.0.1:11434', 'nomic-embed-text',
                       editable_url=True, needs_key=False),
    'openai': Provider('OpenAI embeddings', 'embeddings', 'https://api.openai.com/v1',
                       'text-embedding-3-small', 'OPENAI_API_KEY'),
    'openrouter': Provider('OpenRouter embeddings', 'embeddings', 'https://openrouter.ai/api/v1',
                           'openai/text-embedding-3-small', 'OPENROUTER_API_KEY'),
    'api': Provider('Custom (OpenAI-compatible)', 'embeddings', editable_url=True, needs_key=False),
}
