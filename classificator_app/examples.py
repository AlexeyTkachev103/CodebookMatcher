from __future__ import annotations
from .excel_io import ExampleRow
from .text_match import Candidate, tokens, _stem

def _sim(a: str, b: str) -> float:
    ta=set(_stem(t) for t in tokens(a)); tb=set(_stem(t) for t in tokens(b))
    if not ta or not tb: return 0.0
    return len(ta & tb)/len(ta | tb)

def find_example_candidates(description: str, examples: list[ExampleRow], top_n: int=8) -> list[Candidate]:
    by_code={}
    for ex in examples:
        score=1.0 if ex.description.strip().lower()==description.strip().lower() else _sim(description, ex.description)
        if score < 0.18: continue
        cand=Candidate(ex.code, round(score,4), "example", ex.description, [])
        if ex.code not in by_code or cand.score > by_code[ex.code].score:
            by_code[ex.code]=cand
    return sorted(by_code.values(), key=lambda c:c.score, reverse=True)[:top_n]
