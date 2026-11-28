from __future__ import annotations

import os

import pytest

pytest.importorskip("sqlite_vec")

from classificator_app.vector_store import PersistentEmbeddingSearch, VectorStore
from classificator_app.excel_io import ClassificatorRow, ExampleRow


class FakeEncoder:
    """Deterministic encoder for tests: maps known texts to vectors, unknown
    texts to an orthogonal 'far' vector so they fall below min_similarity."""

    def __init__(self, table: dict[str, list[float]], dim: int = 3):
        self.table = table
        self._dim = dim
        self.calls: list[list[str]] = []

    def embed(self, texts):
        texts = list(texts)
        self.calls.append(texts)
        return [self.table.get(t, [0.0, 0.0, 1.0]) for t in texts]

    @property
    def dim(self):
        return self._dim


def _search(tmp_path, table, **kw):
    enc = FakeEncoder(table)
    store = VectorStore(db_path=tmp_path / "vectors.db", dim=3)
    return PersistentEmbeddingSearch(encoder=enc, store=store, **kw), enc


def test_find_candidates_returns_class_and_example_sources(tmp_path):
    table = {
        "лампа освещение": [1.0, 0.0, 0.0],   # class text = "text note"
        "вентиляция короб": [0.0, 1.0, 0.0],
        "не горит лампочка": [1.0, 0.0, 0.0],  # example
        "лампа не работает": [1.0, 0.0, 0.0],  # query
    }
    search, enc = _search(tmp_path, table, min_similarity=0.35)
    cls = [
        ClassificatorRow("C020", "лампа", "освещение"),
        ClassificatorRow("D230", "вентиляция", "короб"),
    ]
    ex = [ExampleRow("C020", "не горит лампочка")]
    cands = search.find_embedding_candidates("лампа не работает", cls, ex)
    by = {(c.source, c.code): c.score for c in cands}
    assert ("embedding_class", "C020") in by
    assert ("embedding_example", "C020") in by
    assert by[("embedding_class", "C020")] == pytest.approx(1.0, abs=1e-4)
    # orthogonal vent code filtered out by min_similarity
    assert ("embedding_class", "D230") not in by


def test_evidence_queries_rank_distinct_codes_per_source_in_current_scope(tmp_path):
    common = [1., 0., 0.]
    examples = [ExampleRow('A', f'past {i}') for i in range(90)] + [ExampleRow('B', 'better evidence')]
    vectors = {e.description: common for e in examples}
    vectors.update({'query': common, 'second definition': common, 'old text': common,
                    'better evidence': [.9, .1, 0.]})
    search, enc = _search(tmp_path, vectors)
    try:
        search.warmup([ClassificatorRow('OLD', 'old text')], [ExampleRow('OLD', 'past 1')])
        search.warmup([ClassificatorRow('A', 'other'), ClassificatorRow('A', 'second definition'),
                       ClassificatorRow('B', 'unrelated')], examples, all_definitions=True)
        before = len(enc.calls)
        defs, ex = search.find_evidence('query')
        assert enc.calls[before:] == [['query']]
        assert [(h.code, h.text) for h in defs] == [('A', 'second definition')]
        assert [h.code for h in ex] == ['A', 'B']
        assert ex[1].text == 'better evidence'
    finally:
        search.close()


def test_min_similarity_filters_low_matches(tmp_path):
    table = {"лампа освещение": [1.0, 0.0, 0.0], "лампа не работает": [1.0, 0.0, 0.0]}
    search, _ = _search(tmp_path, table, min_similarity=0.99)
    cls = [ClassificatorRow("C020", "лампа", "освещение"), ClassificatorRow("D230", "нечто", "иное")]
    cands = search.find_embedding_candidates("лампа не работает", cls, None)
    assert [c.code for c in cands] == ["C020"]


def test_warmup_only_embeds_missing_texts(tmp_path):
    table = {"лампа освещение": [1.0, 0.0, 0.0]}
    search, enc = _search(tmp_path, table)
    cls = [ClassificatorRow("C020", "лампа", "освещение")]
    search.warmup(cls)
    first_calls = len(enc.calls)
    # second warmup: nothing new to embed
    search._warmed = False  # force re-entry
    search.warmup(cls)
    # no additional embed call for the already-indexed text
    assert len(enc.calls) == first_calls


def test_reused_cache_only_searches_current_codebook_and_examples(tmp_path):
    vectors = {'same text': [1.0, 0.0, 0.0], 'old example': [1.0, 0.0, 0.0], 'query': [1.0, 0.0, 0.0]}
    first, _ = _search(tmp_path, vectors)
    first.warmup([ClassificatorRow('OLD', 'same text')], [ExampleRow('OLD', 'old example')])
    first.close()

    second, _ = _search(tmp_path, vectors)
    hits = second.find_embedding_candidates('query', [ClassificatorRow('NEW', 'same text')])
    assert [(hit.code, hit.source) for hit in hits] == [('NEW', 'embedding_class')]
    second.close()


@pytest.mark.skipif(os.environ.get("RUN_FASTEMBED") != "1", reason="set RUN_FASTEMBED=1 to load the real model")
def test_real_fastembed_model(tmp_path):
    search = PersistentEmbeddingSearch(db_path=tmp_path / "vectors.db")
    cls = [
        ClassificatorRow("C020", "Перегорела лампа сигнального табло", "освещение"),
        ClassificatorRow("D230", "Забит мусором вентиляционный короб", "вентиляция"),
    ]
    cands = search.find_embedding_candidates("Лампа освещения не работает", cls, None)
    assert cands and cands[0].code == "C020"
