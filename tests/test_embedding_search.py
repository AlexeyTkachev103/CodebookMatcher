from __future__ import annotations
import json
from io import BytesIO
from unittest.mock import patch, MagicMock
import pytest
from classificator_app.embedding_search import EmbeddingSearch, _cosine
from classificator_app.excel_io import ClassificatorRow, ExampleRow


class TestCosine:
    def test_identical_vectors(self):
        v = [1.0, 2.0, 3.0]
        assert _cosine(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert _cosine(a, b) == pytest.approx(0.0)

    def test_zero_vector(self):
        assert _cosine([0, 0, 0], [1, 2, 3]) == 0.0

    def test_opposite_vectors(self):
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert _cosine(a, b) == pytest.approx(-1.0)


def _fake_response(vec):
    body = json.dumps({"embedding": vec}).encode()
    m = MagicMock()
    m.read.return_value = body
    m.__enter__ = MagicMock(return_value=m)
    m.__exit__ = MagicMock(return_value=False)
    return m


class TestEmbeddingSearch:
    def test_find_candidates_with_mock_embeddings(self):
        es = EmbeddingSearch(base_url='http://fake:11434', model='test-model', min_similarity=0.1)
        call_count = [0]

        def mock_urlopen(req, timeout=None):
            call_count[0] += 1
            if call_count[0] == 1:
                return _fake_response([1.0, 0.0, 0.5])
            else:
                return _fake_response([0.9, 0.1, 0.4])

        with patch('classificator_app.embedding_search.urlopen', side_effect=mock_urlopen):
            classificator = [
                ClassificatorRow('A001', 'Water leak in pipe', 'Plumbing'),
                ClassificatorRow('B002', 'Network cable broken', 'IT'),
            ]
            result = es.find_embedding_candidates('Water leaking from pipe', classificator)

        assert len(result) >= 1
        assert result[0].code == 'A001'
        assert result[0].source == 'embedding_class'
        assert result[0].score > 0

    def test_returns_empty_on_connection_failure(self):
        es = EmbeddingSearch(base_url='http://nonexistent:99999', model='test', timeout=2)
        classificator = [ClassificatorRow('A001', 'Test', '')]
        result = es.find_embedding_candidates('test description', classificator)
        assert result == []

    def test_caching_avoids_duplicate_calls(self):
        es = EmbeddingSearch(base_url='http://fake:11434', model='test')
        call_count = [0]

        def mock_urlopen(req, timeout=None):
            call_count[0] += 1
            return _fake_response([1.0, 0.0])

        with patch('classificator_app.embedding_search.urlopen', side_effect=mock_urlopen):
            es._embed('test text')
            es._embed('test text')
        assert call_count[0] == 1

    def test_min_similarity_filters_low_scores(self):
        es = EmbeddingSearch(base_url='http://fake:11434', model='test', min_similarity=0.99)
        call_count = [0]

        def mock_urlopen(req, timeout=None):
            call_count[0] += 1
            if call_count[0] == 1:
                return _fake_response([1.0, 0.0])
            else:
                return _fake_response([0.5, 0.5])

        with patch('classificator_app.embedding_search.urlopen', side_effect=mock_urlopen):
            classificator = [ClassificatorRow('A001', 'Some description', '')]
            result = es.find_embedding_candidates('query text', classificator)
        assert result == []

    def test_embedding_example_candidates(self):
        es = EmbeddingSearch(base_url='http://fake:11434', model='test', min_similarity=0.1)
        call_count = [0]

        def mock_urlopen(req, timeout=None):
            call_count[0] += 1
            if call_count[0] == 1:
                return _fake_response([1.0, 0.0, 0.0])
            elif call_count[0] == 2:
                return _fake_response([0.0, 1.0, 0.0])
            else:
                return _fake_response([0.95, 0.05, 0.0])

        with patch('classificator_app.embedding_search.urlopen', side_effect=mock_urlopen):
            classificator = [ClassificatorRow('A001', 'Water leak', 'Plumbing')]
            examples = [ExampleRow('A001', 'Pipe is leaking water')]
            result = es.find_embedding_candidates('Water leaking from pipe', classificator, examples)

        sources = [c.source for c in result]
        assert 'embedding_example' in sources or 'embedding_class' in sources

    def test_warmup_caches_all_texts(self):
        es = EmbeddingSearch(base_url='http://fake:11434', model='test')
        call_count = [0]

        def mock_urlopen(req, timeout=None):
            call_count[0] += 1
            return _fake_response([1.0, 0.0])

        with patch('classificator_app.embedding_search.urlopen', side_effect=mock_urlopen):
            classificator = [ClassificatorRow('A001', 'Test description', 'note')]
            es.warmup(classificator)
        assert call_count[0] == 1