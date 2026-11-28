"""Local, persistent vector retrieval for classification candidates.

Drop-in replacement for the Ollama-backed ``EmbeddingSearch`` that needs no
external service: embeddings are produced locally with fastembed (ONNX, CPU)
and stored once in a sqlite-vec vector database (``data/vectors.db``), so the
classifier corpus is embedded a single time and reused across jobs.

Heavy deps (fastembed, sqlite-vec, numpy) are imported lazily so the app still
boots without them; ``find_embedding_candidates`` degrades to ``[]`` on any
failure, exactly like the pipeline already expects (see ``pipeline.py:29-33``).
"""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

from .text_match import Candidate
from .excel_io import ClassificatorRow, ExampleRow
from .config import get_data_dir

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _content_hash(text: str, source: str, code: str = '') -> str:
    return hashlib.sha256(f"{source}\x00{code}\x00{text}".encode("utf-8")).hexdigest()


class FastEmbedEncoder:
    """Lazy wrapper around a fastembed multilingual model."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None
        self._dim: int | None = None

    def _ensure(self) -> None:
        if self._model is None:
            from fastembed import TextEmbedding  # lazy: heavy optional dep

            self._model = TextEmbedding(self.model_name)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        texts = list(texts)
        if not texts:
            return []
        self._ensure()
        vecs = [list(map(float, v)) for v in self._model.embed(texts)]
        if vecs and self._dim is None:
            self._dim = len(vecs[0])
        return vecs

    @property
    def dim(self) -> int:
        if self._dim is None:
            self.embed(["_probe_"])
        assert self._dim is not None
        return self._dim


class VectorStore:
    """Persistent sqlite-vec store of corpus embeddings.

    One ``vec0`` virtual table holds every code/example vector keyed by content
    hash + model, so re-runs reuse embeddings instead of recomputing them.
    """

    def __init__(self, db_path: str | Path | None = None, dim: int | None = None):
        self.db_path = Path(db_path) if db_path else (get_data_dir() / "vectors.db")
        self._dim = dim
        self._db: sqlite3.Connection | None = None
        self._scoped = False

    # -- connection / schema ------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        if self._db is None:
            import sqlite_vec  # lazy: optional dep

            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(str(self.db_path))
            db.enable_load_extension(True)
            sqlite_vec.load(db)
            db.enable_load_extension(False)
            self._db = db
        return self._db

    def ensure_schema(self, dim: int) -> None:
        self._dim = dim
        db = self._connect()
        db.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_items USING vec0(
                embedding float[{dim}] distance_metric=cosine,
                content_hash TEXT,
                model TEXT,
                code TEXT,
                source TEXT,
                txt TEXT
            )
            """
        )
        db.commit()

    # -- writes -------------------------------------------------------------
    def has(self, content_hash: str, model: str) -> bool:
        db = self._connect()
        cur = db.execute(
            "SELECT 1 FROM vec_items WHERE content_hash = ? AND model = ? LIMIT 1",
            (content_hash, model),
        )
        return cur.fetchone() is not None

    def upsert(self, rows: Iterable[tuple[str, str, str, str, list[float]]], model: str) -> int:
        """rows: (content_hash, code, source, text, vector). Skips existing hashes."""
        import sqlite_vec

        db = self._connect()
        inserted = 0
        for content_hash, code, source, text, vec in rows:
            if self.has(content_hash, model):
                continue
            db.execute(
                "INSERT INTO vec_items(embedding, content_hash, model, code, source, txt)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (sqlite_vec.serialize_float32(vec), content_hash, model, code, source, text),
            )
            inserted += 1
        db.commit()
        return inserted

    # -- reads --------------------------------------------------------------
    def scope_to(self, hashes: Iterable[str]) -> None:
        """Filter nearest neighbors to this job's codebook and examples."""
        db = self._connect()
        with db:
            db.execute('CREATE TEMP TABLE IF NOT EXISTS active_vectors (hash TEXT PRIMARY KEY)')
            db.execute('DELETE FROM active_vectors')
            db.executemany('INSERT OR IGNORE INTO active_vectors VALUES (?)', ((h,) for h in hashes))
        self._scoped = True

    def query(self, vec: list[float], model: str, k: int = 50) -> list[tuple[str, str, str, float]]:
        """Return (code, source, text, similarity) for the k nearest items of this model."""
        import sqlite_vec

        db = self._connect()
        scope = 'AND content_hash IN (SELECT hash FROM active_vectors)' if self._scoped else ''
        cur = db.execute(
            f"""
            SELECT code, source, txt, distance
            FROM vec_items
            WHERE embedding MATCH ? AND k = ? AND model = ? {scope}
            ORDER BY distance
            """,
            (sqlite_vec.serialize_float32(vec), k, model),
        )
        # cosine distance -> similarity
        return [(code, source, txt, 1.0 - float(dist)) for code, source, txt, dist in cur.fetchall()]

    def ranked_codes(self, vec, model, source, min_similarity, limit):
        """Rank distinct codes within one job and source, not nearest individual rows.

        GROUP BY before LIMIT keeps a frequent example label from taking every slot.
        SQLite's single MAX aggregate takes txt from a row achieving that maximum.
        """
        import sqlite_vec

        rows = self._connect().execute('''
            SELECT code, txt, MAX(1.0 - vec_distance_cosine(embedding, ?)) AS similarity
            FROM vec_items WHERE model = ? AND source = ?
            AND content_hash IN (SELECT hash FROM active_vectors)
            GROUP BY code HAVING similarity >= ? ORDER BY similarity DESC, code LIMIT ?
        ''', (sqlite_vec.serialize_float32(vec), model, source, min_similarity, limit))
        return [Candidate(code, round(score, 4), source, text, []) for code, text, score in rows]

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None
            self._scoped = False


class PersistentEmbeddingSearch:
    """Local + persistent embedder with the interface ``pipeline.py`` expects.

    Mirrors ``embedding_search.EmbeddingSearch``: ``find_embedding_candidates``
    and ``warmup``, same ``min_similarity`` / ``top_n`` semantics and the same
    ``embedding_class`` / ``embedding_example`` candidate sources.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        db_path: str | Path | None = None,
        min_similarity: float = 0.35,
        encoder: FastEmbedEncoder | None = None,
        store: VectorStore | None = None,
    ):
        self.model = model
        self.min_similarity = min_similarity
        self.encoder = encoder or FastEmbedEncoder(model)
        if db_path is None and model != DEFAULT_MODEL:
            model_id = hashlib.sha256(model.encode('utf-8')).hexdigest()[:16]
            db_path = get_data_dir() / f'vectors-{model_id}.db'
        self.store = store or VectorStore(db_path)
        self._warmed = False

    # -- indexing -----------------------------------------------------------
    @staticmethod
    def _class_text(row: ClassificatorRow) -> str:
        return f"{row.text} {row.note}".strip() or row.code

    def _index(self, items: list[tuple[str, str, str]], progress=None, cancelled=None) -> None:
        """items: (code, source, text). Embeds + upserts only what's missing."""
        pending = [
            (code, source, text)
            for code, source, text in items
            if not self.store.has(_content_hash(text, source, code), self.model)
        ]
        total = len(pending)
        if progress and total:
            progress(f"warming up embeddings: {total} texts")
        batch = 64
        for i in range(0, total, batch):
            if cancelled and cancelled():
                raise RuntimeError("Embedding warmup cancelled")
            chunk = pending[i : i + batch]
            vecs = self.encoder.embed([t for _, _, t in chunk])
            self.store.ensure_schema(self.encoder.dim)
            rows = [
                (_content_hash(text, source, code), code, source, text, vec)
                for (code, source, text), vec in zip(chunk, vecs)
            ]
            self.store.upsert(rows, self.model)
            if progress and total:
                progress(f"embedding warmup {min(i + batch, total)}/{total}")

    def warmup(self, classificator, examples=None, progress=None, cancelled=None, *, strict: bool = False, all_definitions: bool = False) -> None:
        items: list[tuple[str, str, str]] = []
        seen: set[str] = set()
        for row in classificator:
            if row.code in seen and not all_definitions:
                continue
            seen.add(row.code)
            items.append((row.code, "embedding_class", self._class_text(row)))
        if examples:
            for ex in examples:
                items.append((ex.code, "embedding_example", ex.description))
        # ensure schema exists even if nothing pending (needed for query)
        self.store.ensure_schema(self.encoder.dim)
        self._index(items, progress=progress, cancelled=cancelled)
        self.store.scope_to(_content_hash(text, source, code) for code, source, text in items)
        self._warmed = True

    def close(self) -> None:
        self.store.close()
        self._warmed = False

    # -- retrieval ----------------------------------------------------------
    def find_evidence(self, description):
        """One local query embedding; two independent source rankings."""
        if not self._warmed:
            raise RuntimeError('Warm up the active codebook before searching')
        vector, = self.encoder.embed([description])
        return (self.store.ranked_codes(vector, self.model, 'embedding_class', self.min_similarity, 15),
                self.store.ranked_codes(vector, self.model, 'embedding_example', self.min_similarity, 24))

    def find_embedding_candidates(
        self,
        description: str,
        classificator: list[ClassificatorRow],
        examples: list[ExampleRow] | None = None,
        top_n: int = 15,
        *,
        strict: bool = False,
    ) -> list[Candidate]:
        try:
            if not self._warmed:
                self.warmup(classificator, examples)
            q_vec = self.encoder.embed([description])
            if not q_vec or not q_vec[0]:
                raise ValueError('FastEmbed returned an empty embedding')
            k = max(top_n * 4, 60)
            hits = self.store.query(q_vec[0], self.model, k=k)
        except Exception:
            if strict:
                raise
            return []

        # best per (source, code) above threshold, like EmbeddingSearch
        best: dict[tuple[str, str], Candidate] = {}
        for code, source, txt, sim in hits:
            if sim < self.min_similarity:
                continue
            key = (source, code)
            score = round(sim, 4)
            if key not in best or score > best[key].score:
                best[key] = Candidate(code, score, source, txt, [])
        out = sorted(best.values(), key=lambda c: c.score, reverse=True)
        return out[:top_n]
