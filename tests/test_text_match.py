from classificator_app.excel_io import ClassificatorRow
from classificator_app.text_match import find_word_candidates, normalize_text


def test_normalize_text_handles_russian_and_punctuation():
    assert "лампа" in normalize_text("Перегорела ЛАМПА!")


def test_word_candidates_rank_keyword_match_first():
    rows = [ClassificatorRow("A050", "damaged lamp and lighting", ""), ClassificatorRow("B100", "water pipe leak", "")]
    c = find_word_candidates("lamp damaged water", rows, top_n=2)
    assert c[0].code == "A050"
    assert c[0].score > c[1].score
    assert "lamp" in c[0].matched_words


def test_word_candidates_empty_description_returns_empty():
    assert find_word_candidates("", [ClassificatorRow("A", "text", "")]) == []
