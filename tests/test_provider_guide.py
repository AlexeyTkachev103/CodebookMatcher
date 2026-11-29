from pathlib import Path

from classificator_app.web import create_app


def test_provider_guides_are_under_setup_in_readme():
    readme = (Path(__file__).resolve().parents[1] / 'README.md').read_text(encoding='utf-8')
    setup = readme.split('## Start on your computer\n', 1)[1].split('\n## ', 1)[0]
    assert setup.index('### Set up AI and semantic search') < setup.index('### AI provider guide')
    assert setup.index('### AI provider guide') < setup.index('### Semantic search provider guide')
    assert 'uv run --locked --no-dev --extra embeddings python app.py' in setup
    assert '<summary>Инструкция на русском</summary>' in setup


def test_settings_keep_ai_controls_without_provider_guides():
    app = create_app()
    app.testing = True
    client = app.test_client()
    response = client.get('/?page=settings')
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    for title in ('Set up AI and semantic search', 'AI provider guide', 'Semantic search provider guide'):
        assert title not in html
    for control in ('Test AI response', 'Test embedding search', 'Save AI settings'):
        assert control in html
    assert 'href="/help/providers/' not in html
    assert client.get('/help/providers/ru').status_code == 404
    assert client.get('/help/providers/en').status_code == 404
