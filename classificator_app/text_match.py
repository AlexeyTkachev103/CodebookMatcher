from __future__ import annotations
import re, math
from dataclasses import dataclass
from collections import defaultdict
from .excel_io import ClassificatorRow

TOKEN_RE=re.compile(r"[A-Za-zА-Яа-я0-9]+", re.I)
STOP={"и","в","во","на","по","с","со","к","у","от","для","the","and","of","in","to","a","an","is","are","помещение","помещении","здание","объект","замечание"}

@dataclass
class Candidate:
    code: str
    score: float
    source: str
    text: str = ""
    matched_words: list[str] | None = None


def normalize_text(text: str) -> str:
    return " ".join(t.lower() for t in TOKEN_RE.findall(text or ""))

def tokens(text: str) -> list[str]:
    return [t for t in normalize_text(text).split() if len(t)>1 and t not in STOP]

def _stem(t: str) -> str:
    for suf in ("иями","ями","ами","ости","ость","ого","ему","ому","ыми","ими","ый","ой","ая","ое","ые","ий","ых","их","ing","ed","s","а","е","и","о","у","ы","я","ь"):
        if len(t) > len(suf)+3 and t.endswith(suf): return t[:-len(suf)]
    return t

def find_word_candidates(description: str, rows: list[ClassificatorRow], top_n: int=12) -> list[Candidate]:
    q=set(_stem(t) for t in tokens(description))
    if not q: return []
    by_code={}
    for row in rows:
        rt=set(_stem(t) for t in tokens(row.text + " " + row.note))
        if not rt: continue
        inter=q & rt
        if not inter: continue
        score=(len(inter)/len(q))*0.7 + (len(inter)/len(rt))*0.3
        cand=Candidate(row.code, round(score,4), "word", row.text, sorted(inter))
        if row.code not in by_code or cand.score > by_code[row.code].score:
            by_code[row.code]=cand
    return sorted(by_code.values(), key=lambda c:c.score, reverse=True)[:top_n]
