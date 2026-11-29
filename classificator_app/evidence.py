"""Opt-in web classifier. Retrieval evidence nominates codes; it cannot award one."""
from collections import defaultdict
from http.client import HTTPException
from urllib.error import HTTPError

from legacy import suggest_codes as lexical

from .llm import AIOutputLimitError


def _exact_key(text):
    return ' '.join(text.casefold().split())


def _judge(description, cards, llm, cancelled):
    """One independent chat decision. Never replace a failed decision with a guess."""
    if not cards:
        return 'needs_review', 'No candidates found', ''
    if llm is None:
        return 'needs_review', 'No AI selected; candidates are not final decisions', ''
    try:
        answer = llm.judge_candidates(description, cards, cancelled=cancelled)
    except HTTPError as exc:
        return 'needs_review', _http_failure_reason(exc.code), ''
    except Exception as exc:
        return 'needs_review', f'AI request failed ({type(exc).__name__})', ''
    return _decision(answer, {card['code'] for card in cards})


def _http_failure_reason(status):
    reason = f'AI provider rejected the request (HTTP {status})'
    if status in (400, 413, 422):
        reason += '; check the model input limit and request settings'
    return reason


def _http_input_limit(exc):
    if exc.code == 413:
        return True
    if exc.code not in (400, 422):
        return False
    detail = str(exc.reason)
    try:
        if exc.fp is not None:
            detail += ' ' + exc.read(16384).decode('utf-8', errors='replace')
    except (OSError, HTTPException, ValueError):
        pass
    return any(marker in detail.lower() for marker in (
        'context_length_exceeded', 'context_window_exceeded', 'request_too_large', 'input_too_long',
        'maximum context length', 'maximum context window', 'context window exceeded',
        'prompt is too long', 'input is too long', 'input length exceeds', 'payload too large',
    ))


def _decision(answer, allowed_codes):
    if isinstance(answer, dict):
        reason = answer.get('reason')
        code = answer.get('code')
        if isinstance(reason, str) and reason.strip():
            if code is None and 'code' in answer:
                return 'needs_review', reason.strip(), ''
            if isinstance(code, str) and code in allowed_codes:
                return 'ai', reason.strip(), code
    return 'needs_review', 'AI response lacked a valid candidate or review decision', ''


class AllCandidatesMatcher:
    """The whole codebook, in file order. No ranking, examples or exact-match shortcut."""
    def __init__(self, codebook):
        definitions = defaultdict(dict)
        for row in codebook:
            definitions[row.code][row.text, row.note] = None
        self.cards = [{'code': code, 'definitions': [{'text': text, 'note': note} for text, note in entries]}
                      for code, entries in definitions.items()]
        self.allowed_codes = set(definitions)

    def suggest(self, description, llm, *, cancelled=None):
        return self._result(description, *_judge(description, self.cards, llm, cancelled))

    @staticmethod
    def _result(description, status, reason, code):
        return {'description': description, 'suggested_code': code, 'confidence': '', 'status': status,
                'reason': reason, 'alternative_codes': ''}  # full candidate set exported once, not once per row

    def suggest_batch(self, reports, llm, *, cancelled=None, progress=None):
        if not reports or (cancelled and cancelled()):
            return []
        if len(reports) == 1 or not self.cards or llm is None:
            return [self.suggest(row['description'], llm, cancelled=cancelled) for row in reports]

        limited = False
        try:
            answer = llm.judge_report_batch(reports, self.cards, cancelled=cancelled)
        except HTTPError as exc:
            reason = _http_failure_reason(exc.code)
            try:
                limited = _http_input_limit(exc)
            finally:
                exc.close()
        except AIOutputLimitError as exc:
            reason, limited = str(exc), True
        except Exception as exc:
            reason = f'AI request failed ({type(exc).__name__})'
        else:
            return self._batch_results(reports, answer)

        if limited:
            if cancelled and cancelled():
                return []
            middle = len(reports) // 2
            if progress:
                progress(f'AI size limit: splitting {len(reports)} reports into {middle} and {len(reports) - middle}.')
            return (self.suggest_batch(reports[:middle], llm, cancelled=cancelled, progress=progress)
                    + self.suggest_batch(reports[middle:], llm, cancelled=cancelled, progress=progress))
        return [self._result(row['description'], 'needs_review', reason, '') for row in reports]

    def _batch_results(self, reports, answer):
        results = answer.get('results') if isinstance(answer, dict) else None
        by_id = {}
        allowed_ids = {row['row_id'] for row in reports}
        if isinstance(results, list):
            for result in results:
                row_id = result.get('row_id') if isinstance(result, dict) else None
                if type(row_id) is int and row_id in allowed_ids:
                    # Duplicate answers are ambiguous. Do not choose one arbitrarily.
                    by_id[row_id] = None if row_id in by_id else result
        return [self._result(row['description'], *_decision(by_id.get(row['row_id']), self.allowed_codes))
                for row in reports]


class EvidenceMatcher:
    def __init__(self, codebook, extra_per_source=6):
        self.extra = extra_per_source
        self.definitions = defaultdict(list)
        self.exact = defaultdict(dict)
        self.entries = []
        for i, row in enumerate(codebook):
            if not row.text.strip() or not row.code:
                continue
            definition = {'text': row.text, 'note': row.note}
            if definition not in self.definitions[row.code]:
                self.definitions[row.code].append(definition)
                self.entries.append(lexical.ClassificatorEntry(
                    i, row.code, row.text, row.note, lexical.extract_features(row.text)))
            self.exact[_exact_key(row.text)][row.code] = None
        self.idf = lexical.build_idf(self.entries)
        lexical.apply_weights(self.entries, self.idf)
        self.vocab = set(self.idf)

    def _keywords(self, description):
        hits = lexical.suggest_for_text(lexical.extract_features(description), self.entries,
                                        self.idf, self.vocab, len(self.entries), 0.14)
        return list(dict.fromkeys(hit.entry.code for hit in hits))[:12]

    def _card(self, code):
        return {'code': code, 'definitions': self.definitions[code], 'sources': []}

    def _retrieve(self, description, semantic_search):
        keywords = self._keywords(description)
        cards = {code: self._card(code) for code in keywords}
        for card in cards.values():
            card['sources'].append('keyword')
        if not semantic_search or not self.extra:
            return cards
        definitions, examples = semantic_search(description)
        branches = ((definitions, 'definition'), (examples, 'expert_example'))
        for hits, _ in branches:
            added = 0
            for hit in hits:
                if hit.code in self.definitions and hit.code not in cards:
                    cards[hit.code] = self._card(hit.code)
                    added += 1
                    if added == self.extra:
                        break
        # Attach evidence after admission: a later branch can nominate a code that
        # an earlier branch saw but did not have enough extra slots to include.
        for hits, source in branches:
            for hit in hits:
                if hit.code in cards:
                    cards[hit.code]['sources'].append(source)
                    if source == 'expert_example':
                        cards[hit.code]['expert_example'] = hit.text
        return cards

    def suggest(self, description, llm=None, semantic_search=None, *, cancelled=None):
        """semantic_search, when available, returns separately ranked definitions and examples."""
        exact = list(self.exact.get(_exact_key(description), ()))
        cards = {code: self._card(code) for code in exact}
        for card in cards.values():
            card['sources'].append('exact')

        def result(status, reason, code=''):
            return {'description': description, 'suggested_code': code, 'confidence': '',
                    'status': status, 'reason': reason, 'candidate_evidence': list(cards.values()),
                    'alternative_codes': ', '.join(c for c in cards if c != code)}

        if len(exact) == 1:
            return result('exact', 'Unique full codebook description match', exact[0])
        if len(exact) > 12 + self.extra * 2:
            return result('needs_review', 'Too many codes share this exact description; check the codebook')
        if not exact:
            cards = self._retrieve(description, semantic_search)
        return result(*_judge(description, list(cards.values()), llm, cancelled))
