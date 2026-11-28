from classificator_app.evaluation import evaluate_predictions


def test_evaluation_counts_accuracy_and_wrong_rows():
    report = evaluate_predictions([{"code":"A", "description":"one"}, {"code":"B", "description":"two"}], [{"suggested_code":"A"}, {"suggested_code":"C"}])
    assert report["accuracy"] == 0.5
    assert len(report["wrong_rows"]) == 1
    assert report["wrong_rows"][0]["expected_code"] == "B"
