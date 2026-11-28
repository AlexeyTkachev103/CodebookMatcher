from __future__ import annotations

import pytest

pytest.importorskip("sqlite_vec")

from classificator_app.vector_store import VectorStore, _content_hash


def _store(tmp_path):
    s = VectorStore(db_path=tmp_path / "vectors.db", dim=3)
    s.ensure_schema(3)
    return s


def _rows(*items):
    # items: (code, source, text, vec)
    return [(_content_hash(text, source), code, source, text, vec) for code, source, text, vec in items]


def test_upsert_and_knn_query_orders_by_similarity(tmp_path):
    s = _store(tmp_path)
    s.upsert(
        _rows(
            ("C020", "embedding_class", "лампа", [1.0, 0.0, 0.0]),
            ("D230", "embedding_class", "вентиляция", [0.0, 1.0, 0.0]),
            ("A050", "embedding_class", "персонал", [0.0, 0.0, 1.0]),
        ),
        model="m",
    )
    hits = s.query([1.0, 0.0, 0.0], model="m", k=3)
    assert hits[0][0] == "C020"
    assert hits[0][3] == pytest.approx(1.0, abs=1e-4)
    # orthogonal items have ~0 similarity
    assert hits[1][3] == pytest.approx(0.0, abs=1e-4)


def test_dedupe_skips_existing_content_hash(tmp_path):
    s = _store(tmp_path)
    rows = _rows(("C020", "embedding_class", "лампа", [1.0, 0.0, 0.0]))
    assert s.upsert(rows, model="m") == 1
    assert s.upsert(rows, model="m") == 0  # same hash -> skipped
    assert s.has(_content_hash("лампа", "embedding_class"), "m") is True
    assert s.has(_content_hash("нет", "embedding_class"), "m") is False


def test_model_filter_isolates_vectors(tmp_path):
    s = _store(tmp_path)
    s.upsert(_rows(("C020", "embedding_class", "лампа", [1.0, 0.0, 0.0])), model="m1")
    s.upsert(_rows(("D230", "embedding_class", "лампа2", [1.0, 0.0, 0.0])), model="m2")
    hits_m1 = s.query([1.0, 0.0, 0.0], model="m1", k=5)
    assert {h[0] for h in hits_m1} == {"C020"}


def test_persistence_across_instances(tmp_path):
    db = tmp_path / "vectors.db"
    s1 = VectorStore(db_path=db, dim=3)
    s1.ensure_schema(3)
    s1.upsert(_rows(("C020", "embedding_class", "лампа", [1.0, 0.0, 0.0])), model="m")
    s1.close()

    s2 = VectorStore(db_path=db, dim=3)
    # no re-index needed: the vector is already there
    assert s2.has(_content_hash("лампа", "embedding_class"), "m") is True
    hits = s2.query([1.0, 0.0, 0.0], model="m", k=1)
    assert hits[0][0] == "C020"
