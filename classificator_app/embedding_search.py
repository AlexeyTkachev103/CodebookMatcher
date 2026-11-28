from __future__ import annotations
import json
from math import isfinite
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from urllib.error import URLError
from .text_match import Candidate
from .excel_io import ClassificatorRow, ExampleRow

class EmbeddingResponseError(ValueError):
    """An endpoint returned no usable numeric vector."""


class EmbeddingConfigurationError(ValueError):
    """A setting needs to change before making an embedding request."""


def validate_base_url(base_url: str) -> None:
    try:
        parts = urlsplit(base_url)
        valid = (parts.scheme in {'http', 'https'} and parts.hostname and parts.username is None
                 and parts.password is None and not parts.query and not parts.fragment)
    except ValueError:
        valid = False
    if not valid:
        raise EmbeddingConfigurationError('Enter a valid embedding base URL without credentials, query, or fragment.')
    if parts.path.rstrip('/').endswith(('/embeddings', '/embed')):
        raise EmbeddingConfigurationError('Use the base URL without the final /embeddings or /embed path.')

def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)

class EmbeddingSearch:
    def __init__(self, base_url: str = 'http://127.0.0.1:11434', model: str = 'nomic-embed-text', timeout: int = 30, min_similarity: float = 0.35):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.timeout = timeout
        self.min_similarity = min_similarity
        self._cache: dict[str, list[float]] = {}
        self._dimension: int | None = None

    def _embed(self, text: str) -> list[float]:
        key = text.strip().lower()
        if key in self._cache:
            return self._cache[key]
        vector = self._fetch_vector(text)
        if not isinstance(vector, list) or not vector or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) for value in vector
        ) or not any(vector):
            raise EmbeddingResponseError('The embedding service returned an empty or invalid vector.')
        if self._dimension is not None and len(vector) != self._dimension:
            raise EmbeddingResponseError('The embedding service returned vectors of different sizes.')
        self._dimension = len(vector)
        self._cache[key] = vector
        return vector

    def _fetch_vector(self, text: str) -> list[float]:
        payload = json.dumps({"model": self.model, "prompt": text}).encode()
        req = Request(
            f'{self.base_url}/api/embeddings',
            data=payload,
            headers={"Content-Type": "application/json"},
            method='POST',
        )
        with urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode())
        return data.get('embedding', [])

    def _embed_batch(self, texts: list[str], *, strict: bool = False) -> list[list[float]]:
        results: list[list[float]] = []
        for text in texts:
            try:
                vec = self._embed(text)
                if strict and not vec:
                    raise EmbeddingResponseError('The embedding service returned an empty or invalid vector.')
            except Exception:
                if strict:
                    raise
                vec = []
            results.append(vec)
        return results

    def find_embedding_candidates(
        self,
        description: str,
        classificator: list[ClassificatorRow],
        examples: list[ExampleRow] | None = None,
        top_n: int = 15,
        *,
        strict: bool = False,
    ) -> list[Candidate]:
        q_vec, = self._embed_batch([description], strict=strict)
        if not q_vec:
            return []

        candidates: list[Candidate] = []

        codes_seen: set[str] = set()
        texts: list[str] = []
        code_map: list[ClassificatorRow] = []
        for row in classificator:
            text = f'{row.text} {row.note}'.strip() or row.code
            if row.code not in codes_seen:
                codes_seen.add(row.code)
                texts.append(text)
                code_map.append(row)

        cls_vecs = self._embed_batch(texts, strict=strict)
        for row, vec in zip(code_map, cls_vecs):
            if not vec:
                continue
            score = round(_cosine(q_vec, vec), 4)
            if score >= self.min_similarity:
                candidates.append(Candidate(row.code, score, 'embedding_class', row.text, []))

        if examples:
            ex_texts: list[str] = []
            ex_codes: list[str] = []
            for ex in examples:
                ex_texts.append(ex.description)
                ex_codes.append(ex.code)
            ex_vecs = self._embed_batch(ex_texts, strict=strict)
            ex_best: dict[str, Candidate] = {}
            for code, desc, vec in zip(ex_codes, ex_texts, ex_vecs):
                if not vec:
                    continue
                score = round(_cosine(q_vec, vec), 4)
                if score < self.min_similarity:
                    continue
                cand = Candidate(code, score, 'embedding_example', desc, [])
                if code not in ex_best or score > ex_best[code].score:
                    ex_best[code] = cand
            candidates.extend(ex_best.values())

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:top_n]

    def warmup(self, classificator: list[ClassificatorRow], examples: list[ExampleRow] | None = None, progress=None, cancelled=None, *, strict: bool = False) -> None:
        texts: list[str] = []
        for row in classificator:
            text = f'{row.text} {row.note}'.strip() or row.code
            if text.strip().lower() not in self._cache:
                texts.append(text)
        if examples:
            for ex in examples:
                if ex.description.strip().lower() not in self._cache:
                    texts.append(ex.description)

        total = len(texts)
        if progress and total:
            progress(f'warming up embeddings: {total} texts')
        batch_size = 50
        for i in range(0, total, batch_size):
            if cancelled and cancelled():
                raise RuntimeError('Embedding warmup cancelled')
            batch = texts[i:i + batch_size]
            self._embed_batch(batch, strict=strict)
            if progress and total:
                progress(f'embedding warmup {min(i + batch_size, total)}/{total}')


class CompatibleEmbeddingSearch(EmbeddingSearch):
    """Embedding retrieval via an OpenAI-compatible `/embeddings` endpoint."""

    def __init__(self, api_key='', **kwargs):
        super().__init__(**kwargs)
        self.api_key = api_key

    def _fetch_vector(self, text: str) -> list[float]:
        validate_base_url(self.base_url)
        request = Request(self.base_url + '/embeddings',
                          data=json.dumps({'model': self.model, 'input': text}).encode(),
                          headers={'Content-Type': 'application/json'}, method='POST')
        if self.api_key:
            request.add_unredirected_header('Authorization', 'Bearer ' + self.api_key)
        with urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode())
        items = data.get('data') if isinstance(data, dict) else None
        if not isinstance(items, list) or not items or not isinstance(items[0], dict):
            raise EmbeddingResponseError('The endpoint did not return an embedding. Check that it supports /embeddings.')
        return items[0].get('embedding', [])