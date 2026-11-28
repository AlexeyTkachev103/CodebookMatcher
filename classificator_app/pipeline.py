from __future__ import annotations
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from .excel_io import ClassificatorRow, ExampleRow, TargetRow, write_predictions
from .text_match import find_word_candidates, Candidate, normalize_text
from .examples import find_example_candidates

def _dedupe_by_code(cands, example_boost=1.25):
    by={}
    for c in cands:
        boost = example_boost if c.source in ('example', 'embedding_example') else 1.0
        score = min(1.0, c.score * boost)
        d = {"code": c.code, "score": round(score, 4), "source": c.source, "text": c.text, "matched_words": c.matched_words or []}
        if c.code not in by or score > by[c.code]['score']:
            by[c.code] = d
    return sorted(by.values(), key=lambda x: x['score'], reverse=True)

def merge_candidates(word, examples, embedding=None, limit=12, embedding_budget=6, example_boost=1.25):
    """Lexical candidates (word + example) fill up to ``limit`` slots first; the
    semantic (embedding) candidates then only *add* codes that lexical matching
    missed, up to ``embedding_budget`` extra slots. Embeddings therefore supplement
    the candidate set — they never evict a lexical candidate — so the reference code
    stays reachable when lexical recall is weak."""
    lexical = _dedupe_by_code(list(examples) + list(word), example_boost)
    chosen = lexical[:limit]
    if embedding:
        seen = {c['code'] for c in chosen}
        extra = [c for c in _dedupe_by_code(list(embedding), example_boost) if c['code'] not in seen][:embedding_budget]
        chosen = chosen + extra
    return sorted(chosen, key=lambda x: x['score'], reverse=True)

def classify_rows(targets: list[TargetRow], classificator: list[ClassificatorRow], examples: list[ExampleRow], llm=None, embedder=None, auto_threshold: float=0.72, max_candidates: int=12, embedding_budget: int=6, example_boost: float=1.25, embedding_error=None) -> list[dict[str, Any]]:
    out=[]
    for t in targets:
        description = t.description
        word = find_word_candidates(description, classificator)
        ex = find_example_candidates(description, examples)
        emb = []
        if embedder and embedding_budget > 0:
            try:
                if embedding_error is None:
                    emb = embedder.find_embedding_candidates(description, classificator, examples)
                else:
                    emb = embedder.find_embedding_candidates(description, classificator, examples, strict=True)
            except Exception as exc:
                if embedding_error is not None:
                    embedding_error(exc)
                    embedder = None
        candidates = merge_candidates(word, ex, emb, limit=max_candidates, embedding_budget=embedding_budget, example_boost=example_boost)
        if not candidates:
            best = _best_available_candidate(t.description, classificator, examples)
            if best:
                out.append(_row(t.description, best, 'best_guess', [best], "Best available code; review recommended")); continue
            out.append({"description": t.description, "suggested_code": "", "confidence": "low", "status": "needs_review", "reason": "No candidates found", "alternative_codes": ""}); continue
        best = candidates[0]
        if best['score'] >= auto_threshold:
            status = 'auto_example' if best['source'] in ('example', 'embedding_example') else 'auto_word'
            out.append(_row(t.description, best, status, candidates, f"Strong {best['source']} match")); continue
        if llm:
            try:
                ans = llm.choose_code(t.description, candidates)
                code = str(ans.get('code', '')).strip()
                allowed = {c['code'] for c in candidates}
                if code in allowed:
                    conf = float(ans.get('confidence', 0) or 0)
                    out.append({"description": t.description, "suggested_code": code, "confidence": _label(conf), "status": "llm", "reason": str(ans.get('reason', 'LLM choice')), "alternative_codes": _alts(candidates, code)})
                    continue
            except Exception:
                pass
            status = 'fallback'
        else:
            status = 'needs_review'
        out.append(_row(t.description, best, status, candidates, "Best candidate; review recommended"))
    return out

def _row(desc, best, status, cands, reason):
    return {"description": desc, "suggested_code": best['code'], "confidence": _label(best['score']), "status": status, "reason": reason, "alternative_codes": _alts(cands, best['code'])}


def _best_available_candidate(description, classificator, examples):
    query = normalize_text(description)
    best = None
    for row in classificator:
        text = normalize_text(f"{row.text} {row.note}")
        score = SequenceMatcher(None, query, text).ratio() if query and text else 0.01
        cand = Candidate(row.code, max(score, 0.01), "classificator", row.text, [])
        if best is None or cand.score > best.score:
            best = cand
    for ex in examples:
        text = normalize_text(ex.description)
        score = SequenceMatcher(None, query, text).ratio() if query and text else 0.01
        cand = Candidate(ex.code, max(score, 0.01), "example", ex.description, [])
        if best is None or cand.score > best.score:
            best = cand
    return {"code": best.code, "score": round(best.score, 4), "source": best.source, "text": best.text, "matched_words": []} if best else None


def _label(score):
    return 'high' if score >= 0.75 else 'medium' if score >= 0.45 else 'low'

def _alts(cands, selected):
    return ", ".join(c['code'] for c in cands if c['code'] != selected)[:250]