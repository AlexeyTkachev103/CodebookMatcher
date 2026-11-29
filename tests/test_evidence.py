from io import BytesIO
import json
from unittest.mock import Mock
from urllib.error import HTTPError

from openpyxl import Workbook, load_workbook
import pytest

from classificator_app import web
from classificator_app.evidence import AllCandidatesMatcher, EvidenceMatcher
from classificator_app.excel_io import ClassificatorRow, ExampleRow, TargetRow, read_classificator, read_prediction_rows
from classificator_app.jobs import Job
from classificator_app.llm import AIOutputLimitError, ChatLLM
from classificator_app.evaluation import evaluate_predictions
from classificator_app.text_match import Candidate


def rows(*pairs):
    return [ClassificatorRow(*pair) for pair in pairs]


def xlsx(*records):
    wb = Workbook()
    for record in records:
        wb.active.append(record)
    data = BytesIO()
    wb.save(data)
    data.seek(0)
    return data


def test_all_candidates_sends_complete_multisheet_book_for_each_report(monkeypatch):
    app = web.create_app()
    app.testing = True
    client = app.test_client()
    assert client.post('/settings/ai', data={'suggest_mode': 'all_candidates', 'provider': 'ollama'}).status_code == 302
    codes = [f'C{i:03}' for i in range(288)]
    wb = Workbook()
    for sheet, batch in ((wb.active, codes[:144]), (wb.create_sheet('More'), codes[144:])):
        sheet.append(['code', 'description', 'note'])
        for code in batch:
            sheet.append([code, f'Issue {code}', f'Note {code}'])
    sheet.append([codes[-1], 'Another definition', 'Other group'])
    sheet.append(['UNLABELED', None, None])
    data = BytesIO()
    wb.save(data)
    data.seek(0)
    send = Mock(side_effect=[{'code': codes[-1], 'reason': 'Chosen by model'},
                             {'code': 'not-in-book', 'reason': 'Invalid'}])
    monkeypatch.setattr(ChatLLM, '_chat_json', send)
    monkeypatch.setattr(web, '_make_embedder', lambda *_: pytest.fail('Unexpected embedding search'))
    response = client.post('/run', data={'suggest_mode': 'classic', 'provider': 'none', 'embedding_enabled': 'true',
        'classificator_file': (data, 'book.xlsx'), 'example_files': (BytesIO(b'not a workbook'), 'ignored.xlsx'),
        'target_file': (xlsx(['description'], ['Issue C000'], ['Other report']), 'query.xlsx')})
    assert response.status_code == 302
    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=5)
    job = web.JOBS.snapshot(job_id)
    assert job['status'] == 'done', job
    assert job['settings']['suggest_mode'] == 'all_candidates'
    assert job['settings']['provider'] == 'ollama'
    assert job['settings']['embedding_enabled'] == 'false'
    assert send.call_count == 2
    for call, text in zip(send.call_args_list, ['Issue C000', 'Other report']):
        payload = json.loads(call.args[1])
        assert payload['description'] == text
        assert [c['code'] for c in payload['candidates']] == codes + ['UNLABELED']
        assert payload['candidates'][-2]['definitions'] == [
            {'text': 'Issue C287', 'note': 'Note C287'}, {'text': 'Another definition', 'note': 'Other group'}]
    full = web.RESULT_DIR / job['result']['full_file']
    book = load_workbook(full, read_only=True)
    assert book.sheetnames == ['result', 'all_candidates']
    assert book['all_candidates'].max_row == 291  # one header, 289 codes, one extra definition
    assert [r[3] for r in list(book.active.values)[1:]] == ['ai', 'needs_review']
    book.close()
    details = read_prediction_rows(full)
    assert details[0]['candidate_codes'] == set(codes) | {'UNLABELED'}
    assert [r['suggested_code'] for r in details] == [codes[-1], '']
    assert [r['suggested_code'] for r in read_prediction_rows(web.RESULT_DIR / job['result']['code_file'])] == [codes[-1], '']


def test_all_candidates_batches_120_reports_with_one_full_codebook_per_request(monkeypatch):
    app = web.create_app()
    app.testing = True
    client = app.test_client()
    assert client.post('/settings/ai', data={
        'suggest_mode': 'all_candidates', 'report_batch_size': '50', 'provider': 'ollama',
    }).status_code == 302
    codes = [f'C{i:03}' for i in range(288)]
    descriptions = [f'Report {i}' for i in range(1, 121)]
    payloads = []

    def reply(system, user, **kwargs):
        payload = json.loads(user)
        payloads.append(payload)
        assert set(payload) == {'candidates', 'reports'}
        assert [row['code'] for row in payload['candidates']] == codes
        return {'results': [
            {'row_id': row['row_id'], 'code': codes[row['row_id'] - 1], 'reason': 'Example choice'}
            for row in reversed(payload['reports'])
        ]}

    monkeypatch.setattr(ChatLLM, '_chat_json', Mock(side_effect=reply))
    response = client.post('/run', data={
        'report_batch_size': '1',  # Only the saved setting is used.
        'classificator_file': (xlsx(['code', 'description'], *[(code, f'Issue {code}') for code in codes]), 'book.xlsx'),
        'target_file': (xlsx(['description'], *[(text,) for text in descriptions]), 'query.xlsx'),
    })
    assert response.status_code == 302
    job_id = response.headers['Location'].rsplit('/', 1)[-1]
    web.JOBS.wait(job_id, timeout=5)
    job = web.JOBS.snapshot(job_id)
    assert job['status'] == 'done', job
    assert job['settings']['report_batch_size'] == 50
    assert [len(payload['reports']) for payload in payloads] == [50, 50, 20]
    assert [row['row_id'] for payload in payloads for row in payload['reports']] == list(range(1, 121))
    details = read_prediction_rows(web.RESULT_DIR / job['result']['full_file'])
    assert [row['description'] for row in details] == descriptions
    assert [row['suggested_code'] for row in details] == codes[:120]


def test_batch_keeps_missing_duplicate_and_invalid_decisions_blank():
    matcher = AllCandidatesMatcher(rows(('A', 'Lamp failed'), ('B', 'Pump stalled')))
    reports = [{'row_id': i, 'description': 'Same text'} for i in range(1, 7)]
    ai = Mock()
    ai.judge_report_batch.return_value = {'results': [
        {'row_id': 6, 'code': 'B', 'reason': 'Valid'},
        {'row_id': 3, 'code': 'not-a-code', 'reason': 'Invalid code'},
        {'row_id': 2, 'code': 'A', 'reason': 'Duplicated'},
        {'row_id': 2, 'code': 'B', 'reason': 'Duplicated'},
        {'row_id': 4, 'code': None, 'reason': 'Not clear'},
        {'row_id': True, 'code': 'A', 'reason': 'Wrong ID type'},
        {'row_id': 50, 'code': 'A', 'reason': 'Unknown ID'},
        {'row_id': 5, 'code': 'A', 'reason': ''},
    ]}
    result = matcher.suggest_batch(reports, ai)
    assert [row['suggested_code'] for row in result] == ['', '', '', '', '', 'B']
    assert [row['status'] for row in result] == ['needs_review'] * 5 + ['ai']
    assert result[3]['reason'] == 'Not clear'
    ai.judge_report_batch.assert_called_once()
    ai.judge_candidates.assert_not_called()


@pytest.mark.parametrize('error', [
    lambda: HTTPError('', 413, 'Too large', {}, None),
    lambda: HTTPError('', 400, 'Bad request', {}, BytesIO(b'{"error":{"code":"context_length_exceeded"}}')),
    lambda: AIOutputLimitError('Output too long'),
])
def test_batch_splits_on_size_limits_without_dropping_codes(error):
    matcher = AllCandidatesMatcher(rows(('A', 'Lamp failed'), ('B', 'Pump stalled')))
    reports = [{'row_id': i, 'description': f'Report {i}'} for i in range(1, 6)]
    ai = Mock()

    def reply(batch, cards, **kwargs):
        assert cards == matcher.cards
        if len(batch) > 2:
            raise error()
        return {'results': [{'row_id': row['row_id'], 'code': 'A', 'reason': 'Example'} for row in batch]}

    ai.judge_report_batch.side_effect = reply
    ai.judge_candidates.return_value = {'code': 'B', 'reason': 'Example'}
    logs = []
    result = matcher.suggest_batch(reports, ai, progress=logs.append)
    assert [row['description'] for row in result] == [row['description'] for row in reports]
    assert [row['suggested_code'] for row in result] == ['A', 'A', 'B', 'A', 'A']
    assert [len(call.args[0]) for call in ai.judge_report_batch.call_args_list] == [5, 2, 3, 2]
    ai.judge_candidates.assert_called_once_with('Report 3', matcher.cards, cancelled=None)
    assert len(logs) == 2


def test_batch_does_not_retry_unrelated_provider_errors():
    matcher = AllCandidatesMatcher(rows(('A', 'Lamp failed')))
    ai = Mock()
    ai.judge_report_batch.side_effect = HTTPError('', 429, 'Rate limit', {}, None)
    result = matcher.suggest_batch([{'row_id': 1, 'description': 'First'}, {'row_id': 2, 'description': 'Second'}], ai)
    assert all(row['status'] == 'needs_review' and not row['suggested_code'] for row in result)
    ai.judge_report_batch.assert_called_once()
    ai.judge_candidates.assert_not_called()


def test_all_candidates_never_guesses_or_retries_with_partial_book():
    matcher = AllCandidatesMatcher(rows(('A', 'Lamp failed')))
    assert matcher.suggest('Lamp failed', None)['status'] == 'needs_review'
    ai = Mock()
    assert AllCandidatesMatcher([]).suggest('Lamp failed', ai)['suggested_code'] == ''
    ai.judge_candidates.assert_not_called()
    ai.judge_candidates.side_effect = HTTPError('', 413, 'Too large', {}, None)
    result = matcher.suggest('Lamp failed', ai)
    assert result['suggested_code'] == '' and 'input limit' in result['reason']
    ai.judge_candidates.assert_called_once()


def test_exact_matches_only_official_text_not_code_note_or_high_similarity():
    book = read_classificator(xlsx(['code', 'description', 'note'], ['X', '', 'fallback note'],
                                    ['A', 'No leak at 10 bar', 'inspection']), official_only=True)
    assert [r.code for r in book] == ['A']
    matcher = EvidenceMatcher(book)
    semantic = Mock(return_value=([], []))
    ai = Mock()
    assert matcher.suggest('  NO leak at 10  BAR ', ai, semantic)['status'] == 'exact'
    semantic.assert_not_called()
    ai.judge_candidates.assert_not_called()
    for query in ('leak at 10 bar', 'No leak at 1 bar', 'inspection', 'fallback note', 'A'):
        assert matcher.suggest(query)['suggested_code'] == ''


def test_colliding_exact_matches_present_both_codes_and_notes_to_ai():
    matcher = EvidenceMatcher(rows(('A', 'Missing label', 'equipment'), ('B', 'Missing label', 'floor')))
    judge = Mock()
    judge.judge_candidates.return_value = {'code': None, 'reason': 'What needs a label?'}
    semantic = Mock()
    out = matcher.suggest('Missing label', judge, semantic)
    assert out['status'] == 'needs_review' and not out['suggested_code']
    assert out['reason'] == 'What needs a label?'
    assert out['alternative_codes'] == 'A, B'
    semantic.assert_not_called()
    judge.judge_candidates.assert_called_once()


@pytest.mark.parametrize('extra', [3, 6])
def test_separate_quotas_and_evidence_even_when_sources_overlap(extra):
    matcher = EvidenceMatcher(rows(*[(str(i), f'valve number {i}') for i in range(40)]), extra)
    keywords = matcher._keywords('valve number')
    assert len(keywords) == 12
    others = [k for k in matcher.definitions if k not in keywords]
    def hit(code, text):
        return Candidate(code, 1, 'semantic', text, [])
    definitions = [hit(k, '') for k in others]
    examples = [hit('NOT_IN_BOOK', 'unknown'), hit(keywords[0], 'verified report'),
                *(hit(k, 'similar report') for k in reversed(others))]
    judge = Mock()
    judge.judge_candidates.return_value = {'code': others[-1], 'reason': 'Matches the reported issue'}
    out = matcher.suggest('valve number', judge, lambda _: (definitions, examples))
    assert out['status'] == 'ai' and out['suggested_code'] == others[-1]
    judge.judge_candidates.assert_called_once()
    cards = {c['code']: c for c in judge.judge_candidates.call_args.args[1]}
    assert len(cards) == 12 + 2 * extra and 'NOT_IN_BOOK' not in cards
    assert cards[keywords[0]]['sources'] == ['keyword', 'expert_example']
    assert cards[keywords[0]]['expert_example'] == 'verified report'
    assert cards[others[-1]]['sources'] == ['definition', 'expert_example']
    assert cards[others[-1]]['definitions'][0]['text'].startswith('valve number')


@pytest.mark.parametrize('response', [None, [], {}, {'code': 'BAD', 'reason': 'guess'}, {'code': 'A'}, TimeoutError()])
def test_invalid_or_failed_decision_never_finalizes_top_candidate(response):
    judge = Mock()
    if isinstance(response, Exception):
        judge.judge_candidates.side_effect = response
    else:
        judge.judge_candidates.return_value = response
    out = EvidenceMatcher(rows(('A', 'oil leak'))).suggest('oil leak on pump', judge)
    assert out['status'] == 'needs_review' and out['suggested_code'] == ''
    assert out['alternative_codes'] == 'A'
    judge.judge_candidates.assert_called_once()


def test_chat_adapter_makes_one_judgment_or_none_without_candidates(monkeypatch):
    judge = ChatLLM(provider='api')
    send = Mock(return_value={'code': None, 'reason': 'Not enough information'})
    monkeypatch.setattr(judge, '_chat_json', send)
    matcher = EvidenceMatcher(rows(('A', 'Oil leak')))
    assert matcher.suggest('zzzz', judge)['status'] == 'needs_review'
    send.assert_not_called()
    assert matcher.suggest('Oil on pipe', judge)['suggested_code'] == ''
    send.assert_called_once()
    instructions, payload = send.call_args.args
    assert 'use null' in instructions
    assert json.loads(payload)['candidates'][0]['definitions'][0]['text'] == 'Oil leak'


def test_pilot_quality_rejects_misaligned_descriptions():
    with pytest.raises(ValueError, match='same row order'):
        evaluate_predictions([{'code': 'A', 'description': 'original'}],
                             [{'candidate_codes': {'A'}, 'description': 'different', 'suggested_code': 'A'}])


def test_pilot_never_calls_hosted_embedding_endpoints(monkeypatch):
    settings = {'suggest_mode': 'pilot24', 'embedding_enabled': 'true', 'embedding_backend': 'openai'}
    factory = Mock()
    monkeypatch.setattr(web, '_make_embedder', factory)
    job = Job('id', 'suggest', settings)
    out = web._evidence_job_rows(job, [TargetRow('Oil on pipe')], rows(('A', 'Oil leak')), [], None, settings)
    assert out[0]['status'] == 'needs_review' and out[0]['alternative_codes'] == 'A'
    factory.assert_not_called()
    assert any('local FastEmbed only' in line for line in job.logs)


def test_failure_degrades_once_and_filters_unknown_examples(monkeypatch):
    settings = {'suggest_mode': 'pilot24', 'embedding_enabled': 'true', 'embedding_backend': 'fastembed'}
    search = Mock()
    search.find_evidence.side_effect = OSError()
    monkeypatch.setattr(web, '_make_embedder', lambda s: search)
    job = Job('id', 'suggest', settings)
    out = web._evidence_job_rows(job, [TargetRow('oil on pipe')] * 2, rows(('A', 'oil leak')),
                                 [ExampleRow('X', 'other book')], None, settings)
    assert [p['suggested_code'] for p in out] == ['', '']
    assert all(p['alternative_codes'] == 'A' for p in out)
    assert search.warmup.call_args.args[1] == []
    search.find_evidence.assert_called_once()
    search.close.assert_called_once()
    assert any('unavailable' in line and 'keywords only' in line for line in job.logs)


def test_pilot_excel_and_quality_preserve_blank_middle_and_all_review_rows(monkeypatch):
    app = web.create_app()
    app.testing = True
    client = app.test_client()
    assert client.post('/settings/ai', data={'suggest_mode': 'pilot18', 'report_batch_size': '50'}).status_code == 302
    monkeypatch.setattr(web, '_suggest_all_candidates', lambda *_: pytest.fail('Pilot should not use All candidates batching'))
    reports = ['Oil leak', 'Oil on pipe', 'Dust']
    def run(path, data):
        response = client.post(path, data=data)
        assert response.status_code == 302
        job_id = response.headers['Location'].rsplit('/', 1)[-1]
        web.JOBS.wait(job_id, timeout=5)
        snapshot = web.JOBS.snapshot(job_id)
        assert snapshot['status'] == 'done', snapshot
        return snapshot['result']
    files = run('/run', {'classificator_file': (xlsx(['code', 'description'], ['A', 'Oil leak'], ['B', 'Dust']), 'book.xlsx'),
                         'target_file': (xlsx(['description'], *[[s] for s in reports]), 'targets.xlsx')})
    book = load_workbook(web.RESULT_DIR / files['full_file'], read_only=True)
    assert book.sheetnames == ['result', 'candidate_evidence']
    assert [r[3] for r in list(book.active.values)[1:]] == ['exact', 'needs_review', 'exact']
    book.close()
    def compare(pred_file):
        return run('/test', {'expected_file': (xlsx(['code', 'description'], *zip(('A', 'A', 'B'), reports)), 'key.xlsx'),
                             'predicted_file': (pred_file, 'pred.xlsx')})
    with (web.RESULT_DIR / files['full_file']).open('rb') as f:
        score = compare(f)
    assert score['correct'] == 2 and score['blank_predictions'] == 1
    assert score['shortlist_hits'] == score['shortlist_total'] == 3
    with (web.RESULT_DIR / files['code_file']).open('rb') as f:
        score = compare(f)
    assert score['correct'] == 2 and score['wrong_rows'][0]['row'] == 2
    assert 'shortlist_hits' not in score
    score = compare(xlsx(['code', 'description'], *[('', s) for s in reports]))
    assert score['total'] == score['blank_predictions'] == 3 and score['correct'] == 0
