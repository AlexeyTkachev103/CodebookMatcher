from classificator_app.excel_io import ClassificatorRow, ExampleRow
from classificator_app.generator import generate_examples, clean_generated_description

class FakeGen:
    def __init__(self): self.called = False
    def generate_examples(self, classificator, examples, duplicates_per_code):
        self.called = True
        return [{"code":"A050", "description":"AI generated problem"}]

def test_generate_examples_uses_llm_when_available():
    llm = FakeGen()
    rows = generate_examples([ClassificatorRow("A050", "lamp", "")], [], duplicates_per_code=1, llm=llm)
    assert llm.called
    assert rows[0]["description"] == "AI generated problem."

def test_generate_examples_falls_back_to_template():
    rows = generate_examples([ClassificatorRow("A050", "lamp", "")], [ExampleRow("A050", "old lamp")], duplicates_per_code=1, llm=None)
    assert rows[0]["code"] == "A050"

def test_template_generation_duplicates_each_code_with_different_descriptions():
    rows = generate_examples([
        ClassificatorRow("A050", "lamp", ""),
        ClassificatorRow("A060", "door", ""),
    ], [], duplicates_per_code=2, llm=None)

    assert [row["code"] for row in rows] == ["A050", "A050", "A060", "A060"]
    assert rows[0]["description"]
    assert rows[1]["description"]
    assert rows[0]["description"] != rows[1]["description"]


def test_template_generation_keeps_duplicates_different_for_long_code_text():
    long_text = "very long inspection category text " * 30

    rows = generate_examples([ClassificatorRow("A050", long_text, "")], [], duplicates_per_code=2, llm=None)

    assert [row["code"] for row in rows] == ["A050", "A050"]
    assert rows[0]["description"] != rows[1]["description"]


def test_template_generation_does_not_write_service_comments():
    rows = generate_examples([
        ClassificatorRow("T010", "у макета смята стрелка", "Детали макета"),
        ClassificatorRow("T020", "муляж потерял флажок", "Детали стенда"),
    ], [ExampleRow("T010", "Зд.ДЕМО")], duplicates_per_code=2, llm=None)
    text = "\n".join(row["description"] for row in rows)

    assert "Вариант" not in text
    assert "Repeated during inspection" not in text
    assert "Found after additional check" not in text
    assert "по категории" not in text
    assert "T010" not in text
    assert "T020" not in text
    assert "Примечание" not in text
    assert "Детали макета" not in text
    assert "По стилю примера" not in text
    assert "Зд.ДЕМО" not in text


def test_llm_generation_descriptions_are_cleaned_before_export():
    class BadGen:
        def generate_examples(self, classificator, examples, duplicates_per_code):
            return [
                {"code": "T010", "description": "Обнаружена проблема по категории T010: смята стрелка макета. Примечание: Детали макета. По стилю примера: Зд.ДЕМО"},
            ]

    rows = generate_examples([
        ClassificatorRow("T010", "смята стрелка макета", "Детали макета"),
    ], [ExampleRow("T010", "Зд.ДЕМО")], duplicates_per_code=1, llm=BadGen())

    assert rows == [{"code": "T010", "description": "Смята стрелка макета."}]


def test_clean_generated_description_strips_category_codes_notes_and_style():
    assert clean_generated_description(
        "Зафиксировано отклонение по категории T020: выцвел флажок. Примечание: Детали стенда. По стилю примера: Зд.ДЕМО",
        code="T020",
        note="Детали стенда",
        style_hint="Зд.ДЕМО",
    ) == "Выцвел флажок."

def test_clean_generated_description_keeps_text_short():
    cleaned = clean_generated_description(
        "У игрушечного маяка на выставочном стенде перестала вращаться картонная стрелка после того как на стол поставили вторую модель рядом с первой",
        code="A050",
    )

    assert len(cleaned.rstrip('.').split()) <= 16


def test_template_variation_stays_short_including_opening():
    rows = generate_examples([
        ClassificatorRow("A050", "У макета воздушного шара отклеилась синяя бумажная корзина и теперь она лежит на верхней полке возле зелёного кубика", "")
    ], [], duplicates_per_code=2, llm=None)

    assert all(len(row["description"].rstrip('.').split()) <= 16 for row in rows)



def test_generate_examples_can_add_extracted_service_data():
    from classificator_app.service_data import ServiceFragment

    rows = generate_examples(
        [ClassificatorRow("T010", "Погнута стрелка макета", "")],
        [],
        duplicates_per_code=1,
        llm=None,
        service_data=[ServiceFragment("location", "Зд.ДЕМО. ЩУ-ДЕМО", 1, "Зд.ДЕМО. ЩУ-ДЕМО. Погнута стрелка макета.")],
    )

    assert rows == [{"code": "T010", "description": "Зд.ДЕМО. ЩУ-ДЕМО. Погнута стрелка макета."}]



def test_llm_generation_receives_all_codes_and_duplicates_per_code():
    class RecordingGen:
        def __init__(self):
            self.calls = []
        def generate_examples(self, classificator, examples, duplicates_per_code):
            self.calls.append({
                "codes": [row.code for row in classificator],
                "duplicates_per_code": duplicates_per_code,
            })
            return [
                {"code": "A050", "description": "first lamp issue"},
                {"code": "A050", "description": "second lamp issue"},
                {"code": "A060", "description": "first door issue"},
                {"code": "A060", "description": "second door issue"},
            ]

    llm = RecordingGen()
    rows = generate_examples([
        ClassificatorRow("A050", "lamp", ""),
        ClassificatorRow("A060", "door", ""),
    ], [], duplicates_per_code=2, llm=llm)

    assert llm.calls == [{"codes": ["A050", "A060"], "duplicates_per_code": 2}]
    assert len(rows) == 4
