import re

from classificator_app.web import create_app


def test_provider_guides_render_complete_language_pairs():
    app = create_app()
    app.testing = True
    client = app.test_client()
    html = client.get('/?page=settings').get_data(as_text=True)
    copies = {}
    for guide in ('chat-provider-guide', 'embedding-provider-guide'):
        section = re.search(rf'<details[^>]*id="{guide}"[^>]*>(.*?)</details>', html, re.S)
        assert section, guide
        language_tags = re.findall(r'data-guide-lang="(en|ru)" lang="\1"', section[1])
        assert language_tags == ['en', 'ru'] * (len(language_tags) // 2)
        for lang in ('en', 'ru'):
            copies[guide, lang] = re.findall(rf'data-guide-lang="{lang}" lang="{lang}">([^<]+)', section[1])
        assert len(copies[guide, 'en']) >= 20
        assert not any(re.search('[А-Яа-яЁё]', text) for text in copies[guide, 'en'])
    assert 'OpenAI (GPT and Codex)' in copies['chat-provider-guide', 'en']
    assert 'OpenAI (GPT и Codex)' in copies['chat-provider-guide', 'ru']
    assert 'Модель Codex' in copies['chat-provider-guide', 'ru']
    assert 'Эмбеддинги OpenAI' in copies['embedding-provider-guide', 'ru']
    assert any('успешное подключение' in text.lower() for text in copies['embedding-provider-guide', 'ru'])
    css = client.get('/static/style.css').get_data(as_text=True)
    assert ':root[lang="ru"] [data-guide-lang="en"]' in css
    assert ':root[lang="en"] [data-guide-lang="ru"]' in css
    assert 'href="/help/providers/' not in html
    assert client.get('/help/providers/ru').status_code == 404
    assert client.get('/help/providers/en').status_code == 404
