import json
import time

import pytest

from classificator_app.excel_io import ClassificatorRow, ExampleRow
from classificator_app.llm import AIOutputLimitError, parse_llm_json, FakeLLM, ChatLLM


def test_parse_llm_json_accepts_fenced_json():
    data = parse_llm_json('```json\n{"code":"A050","confidence":0.8,"reason":"ok"}\n```')
    assert data["code"] == "A050"


def test_fake_llm_records_candidates():
    llm = FakeLLM({"code":"A", "confidence":1, "reason":"ok"})
    assert llm.choose_code("desc", [{"code":"A"}])["code"] == "A"
    assert llm.calls[0]["description"] == "desc"


@pytest.mark.parametrize(('provider', 'response'), [
    ('api', {'choices': [{'finish_reason': 'length', 'message': {'content': '{'}}]}),
    ('ollama', {'done_reason': 'length', 'message': {'content': '{'}}),
    ('anthropic', {'stop_reason': 'max_tokens', 'content': [{'type': 'text', 'text': '{'}]}),
    ('openai', {'status': 'incomplete', 'incomplete_details': {'reason': 'max_output_tokens'}}),
])
def test_classification_batch_detects_provider_output_limits(monkeypatch, provider, response):
    from io import BytesIO

    monkeypatch.setattr('classificator_app.llm.urlopen', lambda *_args, **_kwargs: BytesIO(json.dumps(response).encode()))
    llm = ChatLLM(provider=provider, model='test', api_key='test-key')
    with pytest.raises(AIOutputLimitError):
        llm.judge_report_batch([{'row_id': 1, 'description': 'Report'}], [{'code': 'A'}])


def test_chat_llm_reports_generation_progress(monkeypatch):
    messages = []

    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": '[{"code":"A050","description":"generated lamp issue"}]'}}]
            }).encode()

    def fake_urlopen(req, timeout):
        return FakeResponse()

    monkeypatch.setattr('classificator_app.llm.urlopen', fake_urlopen)
    llm = ChatLLM(provider='api', model='test-model', api_key='test-key')

    rows = llm.generate_examples(
        [ClassificatorRow('A050', 'lamp', '')],
        [],
        duplicates_per_code=1,
        progress=messages.append,
    )

    assert rows == [{"code": "A050", "description": "generated lamp issue"}]
    text = '\n'.join(messages)
    assert 'preparing LLM request' in text
    assert 'sending request to model' in text
    assert 'waiting for LLM response' in text
    assert 'received LLM response' in text
    assert 'parsed 1 valid examples' in text


def test_chat_llm_prompt_demands_problem_only_descriptions(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": '[{"code":"A050","description":"short problem"}]'}}]
            }).encode()

    def fake_urlopen(req, timeout):
        captured.update(json.loads(req.data.decode()))
        return FakeResponse()

    monkeypatch.setattr('classificator_app.llm.urlopen', fake_urlopen)
    ChatLLM(provider='api', model='test-model', api_key='test-key').generate_examples(
        [ClassificatorRow('A050', 'lamp broken', 'Procedures')],
        [],
        duplicates_per_code=1,
    )

    system = captured['messages'][0]['content']
    assert 'only the problem description' in system
    assert 'Do not include code' in system
    assert 'Do not include notes' in system
    assert '5-16 words' in system


def test_chat_llm_splits_example_generation_into_smaller_batches(monkeypatch):
    batches = []

    class FakeResponse:
        def __init__(self, codes):
            self.codes = codes
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            rows = [{"code": code, "description": f"generated {code}"} for code in self.codes]
            return json.dumps({
                "choices": [{"message": {"content": json.dumps(rows)}}]
            }).encode()

    def fake_urlopen(req, timeout):
        payload = json.loads(req.data.decode())
        user = json.loads(payload['messages'][1]['content'])
        codes = [row['code'] for row in user['codes']]
        batches.append(codes)
        assert len(codes) <= 40
        return FakeResponse(codes)

    monkeypatch.setattr('classificator_app.llm.urlopen', fake_urlopen)
    rows = ChatLLM(provider='api', model='test-model', api_key='test-key').generate_examples(
        [ClassificatorRow(f'C{i:03}', f'text {i}', '') for i in range(45)],
        [],
        duplicates_per_code=1,
    )

    assert len(rows) == 45
    assert len(batches) == 2


def test_chat_llm_splits_service_extraction_into_smaller_batches(monkeypatch):
    batches = []

    class FakeResponse:
        def __init__(self, rows):
            self.rows = rows
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            fragments = [
                {
                    "type": "equipment",
                    "value": f"DEMO-{row['code']}",
                    "examples_count": 1,
                    "sample_description": row['description'],
                }
                for row in self.rows
            ]
            return json.dumps({
                "choices": [{"message": {"content": json.dumps(fragments, ensure_ascii=False)}}]
            }).encode()

    def fake_urlopen(req, timeout):
        payload = json.loads(req.data.decode())
        user = json.loads(payload['messages'][1]['content'])
        expert_rows = user['expert_rows']
        batches.append(expert_rows)
        assert len(expert_rows) <= 20
        assert len(user['clean_examples']) == 2
        return FakeResponse(expert_rows)

    monkeypatch.setattr('classificator_app.llm.urlopen', fake_urlopen)
    progress = []
    rows = ChatLLM(provider='api', model='test-model', api_key='test-key').extract_service_data(
        [ClassificatorRow('D200', 'problem text', '')],
        [ExampleRow(f'C{i:03}', f'DEMO-{i}. problem text') for i in range(181)],
        [ExampleRow('D200', 'clean one'), ExampleRow('D200', 'clean two')],
        progress=progress.append,
    )

    assert len(batches) == 10
    assert len(rows) == 181
    assert 'service-data LLM batch 1/10: 20 expert rows' in '\n'.join(progress)


def test_chat_llm_uses_hard_timeout_for_stalled_generation_request(monkeypatch):
    class SlowResponse:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": '{"code":"TEST"}'}}]
            }).encode()

    def slow_urlopen(req, timeout):
        time.sleep(0.2)
        return SlowResponse()

    monkeypatch.setattr('classificator_app.llm.urlopen', slow_urlopen)
    llm = ChatLLM(provider='api', model='test-model', api_key='test-key', timeout=0.05, heartbeat_interval=0)

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        llm._chat_json('system', '{}')

    assert time.monotonic() - started < 0.15


def test_chat_llm_can_cancel_stalled_generation_request(monkeypatch):
    class SlowResponse:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return b'{}'

    def slow_urlopen(req, timeout):
        time.sleep(0.2)
        return SlowResponse()

    monkeypatch.setattr('classificator_app.llm.urlopen', slow_urlopen)
    llm = ChatLLM(provider='api', model='test-model', api_key='test-key', timeout=10, heartbeat_interval=0)

    started = time.monotonic()
    with pytest.raises(RuntimeError, match='cancelled'):
        llm._chat_json('system', '{}', cancelled=lambda: True)

    assert time.monotonic() - started < 0.15
