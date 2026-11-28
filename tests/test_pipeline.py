from classificator_app.excel_io import ClassificatorRow, ExampleRow, TargetRow
from classificator_app.pipeline import classify_rows, merge_candidates
from classificator_app.llm import FakeLLM
from classificator_app.text_match import Candidate


class FakeEmbedder:
    """Returns preset embedding candidates regardless of input."""

    def __init__(self, candidates):
        self._candidates = candidates

    def find_embedding_candidates(self, description, classificator, examples=None, top_n=15):
        return list(self._candidates)


def test_pipeline_auto_picks_exact_example_match():
    result = classify_rows([TargetRow("broken lamp")], [ClassificatorRow("A050", "lamp lighting broken", "")], [ExampleRow("A050", "broken lamp")], llm=None)[0]
    assert result["suggested_code"] == "A050"
    assert result["status"] == "auto_example"


def test_pipeline_uses_llm_for_ambiguous_rows_with_candidates():
    llm = FakeLLM({"code":"B100","confidence":0.77,"reason":"pipe leak is best"})
    rows = [ClassificatorRow("A050", "lamp issue", ""), ClassificatorRow("B100", "pipe water leak", "")]
    result = classify_rows([TargetRow("water leak near lamp")], rows, [], llm=llm, auto_threshold=0.99)[0]
    assert result["suggested_code"] == "B100"
    assert result["status"] == "llm"
    assert llm.calls[0]["candidates"]


def test_pipeline_rejects_llm_code_outside_candidates():
    llm = FakeLLM({"code":"Z999","confidence":0.99,"reason":"bad"})
    rows = [ClassificatorRow("A050", "lamp", "")]
    result = classify_rows([TargetRow("lamp")], rows, [], llm=llm, auto_threshold=1.01)[0]
    assert result["suggested_code"] == "A050"
    assert result["status"] in {"fallback", "needs_review"}


def test_pipeline_returns_best_guess_when_no_words_match():
    rows = [ClassificatorRow("A050", "lamp issue", ""), ClassificatorRow("B100", "pipe water leak", "")]

    result = classify_rows([TargetRow("unrelated elevator noise")], rows, [], llm=None)[0]

    assert result["suggested_code"]
    assert result["status"] == "best_guess"
    assert result["reason"] == "Best available code; review recommended"


def test_embedder_promotes_code_lexical_matchers_miss():
    # Lexical matchers find nothing for this description; the embedder supplies
    # the semantically-correct code so the LLM can choose it.
    rows = [ClassificatorRow("C060", "регулятор давления параметры", "")]
    emb = FakeEmbedder([Candidate("C060", 0.81, "embedding_class", "регулятор давления", [])])
    llm = FakeLLM({"code": "C060", "confidence": 0.8, "reason": "pressure regulator"})
    result = classify_rows(
        [TargetRow("прибор отклоняется от уставки")],
        rows,
        [],
        llm=llm,
        embedder=emb,
        auto_threshold=0.99,
    )[0]
    assert result["suggested_code"] == "C060"
    assert result["status"] == "llm"
    assert "C060" in {c["code"] for c in llm.calls[0]["candidates"]}


def test_embedding_example_candidate_auto_accepts_above_threshold():
    # A strong embedding_example candidate (boosted 1.25x) auto-accepts with no LLM.
    rows = [ClassificatorRow("C060", "нечто иное", "")]
    emb = FakeEmbedder([Candidate("C060", 0.8, "embedding_example", "похоже", [])])
    result = classify_rows(
        [TargetRow("совершенно другой текст")],
        rows,
        [],
        llm=None,
        embedder=emb,
        auto_threshold=0.9,
    )[0]
    assert result["suggested_code"] == "C060"
    assert result["status"] == "auto_example"  # 0.8 * 1.25 = 1.0 >= 0.9


def test_merge_candidates_respects_limit():
    word = [Candidate(f"C{i}", 0.6 - i * 0.01, "word", "", []) for i in range(10)]
    merged = merge_candidates(word, [], None, limit=3)
    assert len(merged) == 3


def test_merge_candidates_example_boost_configurable():
    ex = [Candidate("C1", 0.5, "example", "", [])]
    assert merge_candidates([], ex, None, example_boost=2.0)[0]["score"] == 1.0  # 0.5*2.0 capped
    assert merge_candidates([], ex, None, example_boost=1.0)[0]["score"] == 0.5


def test_classify_rows_threshold_controls_auto_accept():
    rows = [ClassificatorRow("A050", "lamp lighting broken", "")]
    ex = [ExampleRow("A050", "broken lamp")]
    # exact example match scores 1.0 -> auto with default threshold
    auto = classify_rows([TargetRow("broken lamp")], rows, ex, llm=None, auto_threshold=0.72)[0]
    assert auto["status"] == "auto_example"
    # threshold above 1.0 forces review instead of auto
    review = classify_rows([TargetRow("broken lamp")], rows, ex, llm=None, auto_threshold=1.01)[0]
    assert review["status"] == "needs_review"


def test_tuning_helper_parses_clamps_and_defaults():
    from classificator_app.web import _tuning
    t = _tuning({"confidence_threshold": "0,8", "example_boost": "1.5", "max_candidates": "5", "embedding_max_candidates": "4"})
    assert t == {"auto_threshold": 0.8, "example_boost": 1.5, "max_candidates": 5, "embedding_budget": 4}
    assert _tuning({"confidence_threshold": "abc"})["auto_threshold"] == 0.72  # bad -> default
    assert _tuning({"confidence_threshold": "5"})["auto_threshold"] == 1.0     # clamped
    assert _tuning({"example_boost": "0.2"})["example_boost"] == 1.0           # boost floor
