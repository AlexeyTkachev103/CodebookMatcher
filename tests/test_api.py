"""Tests for the REST API (/api/v1/*)."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook
from flask import Flask

from classificator_app.web import create_app

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

TEST_TOKEN = "test-token-12345"
TEST_CLASSIFICATOR_ROWS = [
    ("A001", "Water leak", "Plumbing"),
    ("A002", "Crack in wall", "Structural"),
    ("A003", "Broken window", "Finishing"),
]
TEST_DESCRIPTIONS = [
    "Water leaking from pipe under sink",
    "Large crack visible on exterior wall",
    "Window glass broken on second floor",
]
TEST_EXAMPLE_ROWS = [
    ("A001", "Water leaking from pipe under sink in bathroom"),
    ("A002", "Crack on the load-bearing wall in corridor"),
]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("API_TOKEN", TEST_TOKEN)
    monkeypatch.setenv("AUTH_PASSWORD_HASH", "")
    monkeypatch.setenv("APP_SECRET_KEY", "test-secret")
    monkeypatch.setenv("CLASSIFICATOR_DATA_DIR", str(tmp_path))
    app = create_app()
    return app


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def auth_headers():
    return {"Authorization": f"Bearer {TEST_TOKEN}"}


@pytest.fixture
def classificator_file(tmp_path):
    p = tmp_path / "uploads" / "classificator.xlsx"
    p.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.append(["code", "description", "note"])
    for row in TEST_CLASSIFICATOR_ROWS:
        ws.append(list(row))
    wb.save(p)
    return p


@pytest.fixture
def target_file(tmp_path):
    p = tmp_path / "uploads" / "target.xlsx"
    p.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.append(["description"])
    for desc in TEST_DESCRIPTIONS:
        ws.append([desc])
    wb.save(p)
    return p


@pytest.fixture
def example_file(tmp_path):
    p = tmp_path / "uploads" / "examples.xlsx"
    p.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.append(["code", "description"])
    for row in TEST_EXAMPLE_ROWS:
        ws.append(list(row))
    wb.save(p)
    return p


def _make_form_file(path):
    """Return a file-like object suitable for multipart upload."""
    return (Path(path).name, open(path, "rb"),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ---------------------------------------------------------------------------
# auth tests
# ---------------------------------------------------------------------------

class TestAPIAuth:
    def test_no_token_returns_401(self, client):
        r = client.post("/api/v1/classify", json={"descriptions": ["test"]})
        assert r.status_code == 401

    def test_wrong_token_returns_401(self, client):
        r = client.post("/api/v1/classify",
                        json={"descriptions": ["test"]},
                        headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401

    def test_health_no_auth(self, client):
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.get_json()["status"] == "ok"

    def test_info_with_auth(self, client, auth_headers):
        r = client.get("/api/v1/", headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert "endpoints" in data
        assert len(data["endpoints"]) >= 7

    def test_info_without_auth_401(self, client):
        r = client.get("/api/v1/")
        assert r.status_code == 401


# ---------------------------------------------------------------------------
# classify tests
# ---------------------------------------------------------------------------

class TestAPIClassify:
    def test_classify_with_descriptions_json(self, client, auth_headers, classificator_file, example_file):
        """Classify using inline descriptions + file paths in JSON."""
        r = client.post("/api/v1/classify", json={
            "descriptions": TEST_DESCRIPTIONS,
            "classificator_file": str(classificator_file),
            "examples_files": [str(example_file)],
        }, headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert data["status"] == "done"
        assert len(data["predictions"]) == 3
        for pred in data["predictions"]:
            assert "suggested_code" in pred
            assert "confidence" in pred
            assert "status" in pred
        assert "full_file" in data["downloads"]
        assert "code_file" in data["downloads"]

    def test_classify_with_multipart_upload(self, client, auth_headers, classificator_file, target_file, example_file):
        """Classify using multipart form data (file uploads)."""
        with open(classificator_file, "rb") as cf, open(target_file, "rb") as tf, open(example_file, "rb") as ef:
            r = client.post("/api/v1/classify", data={
                "classificator_file": (cf, "classificator.xlsx"),
                "target_file": (tf, "target.xlsx"),
                "examples_files": [(ef, "examples.xlsx")],
            }, content_type="multipart/form-data", headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert len(data["predictions"]) == 3

    def test_classify_no_classificator_returns_400(self, client, auth_headers):
        r = client.post("/api/v1/classify", json={
            "descriptions": ["test"],
        }, headers=auth_headers)
        assert r.status_code == 400
        assert "classificator" in r.get_json()["error"].lower()

    def test_classify_no_descriptions_returns_400(self, client, auth_headers, classificator_file):
        r = client.post("/api/v1/classify", json={
            "classificator_file": str(classificator_file),
        }, headers=auth_headers)
        assert r.status_code == 400
        assert "descriptions" in r.get_json()["error"].lower()

    def test_classify_async_returns_job_id(self, client, auth_headers, classificator_file, target_file, example_file):
        r = client.post("/api/v1/classify", json={
            "descriptions": TEST_DESCRIPTIONS,
            "classificator_file": str(classificator_file),
            "examples_files": [str(example_file)],
            "async": "true",
        }, headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert data["status"] == "running"
        assert "job_id" in data
        assert "poll_url" in data

    def test_classify_predictions_have_codes(self, client, auth_headers, classificator_file, example_file):
        """With matching examples, at least one prediction should have a non-empty code."""
        r = client.post("/api/v1/classify", json={
            "descriptions": ["Water leaking from pipe under sink"],
            "classificator_file": str(classificator_file),
            "examples_files": [str(example_file)],
        }, headers=auth_headers)
        assert r.status_code == 200
        preds = r.get_json()["predictions"]
        assert any(p["suggested_code"] for p in preds), "At least one prediction should have a code"


# ---------------------------------------------------------------------------
# generate tests
# ---------------------------------------------------------------------------

class TestAPIGenerate:
    def test_generate_json(self, client, auth_headers, classificator_file, example_file):
        r = client.post("/api/v1/generate", json={
            "classificator_file": str(classificator_file),
            "examples_files": [str(example_file)],
            "duplicates_per_code": 2,
        }, headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert data["status"] == "done"
        rows = data["rows"]
        assert len(rows) == 6  # 3 codes × 2 duplicates
        for row in rows:
            assert "code" in row
            assert "description" in row
            assert row["code"] in {c[0] for c in TEST_CLASSIFICATOR_ROWS}
        assert "with_codes_file" in data["downloads"]
        assert "without_codes_file" in data["downloads"]

    def test_generate_multipart(self, client, auth_headers, classificator_file, example_file):
        with open(classificator_file, "rb") as cf, open(example_file, "rb") as ef:
            r = client.post("/api/v1/generate", data={
                "classificator_file": (cf, "classificator.xlsx"),
                "examples_files": [(ef, "examples.xlsx")],
                "duplicates_per_code": "1",
            }, content_type="multipart/form-data", headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert len(data["rows"]) == 3  # 3 codes × 1

    def test_generate_no_classificator_400(self, client, auth_headers):
        r = client.post("/api/v1/generate", json={
            "duplicates_per_code": 1,
        }, headers=auth_headers)
        assert r.status_code == 400

    def test_generate_async_returns_job_id(self, client, auth_headers, classificator_file, example_file):
        r = client.post("/api/v1/generate", json={
            "classificator_file": str(classificator_file),
            "examples_files": [str(example_file)],
            "duplicates_per_code": 1,
            "async": "true",
        }, headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert data["status"] == "running"
        assert "job_id" in data


# ---------------------------------------------------------------------------
# jobs tests
# ---------------------------------------------------------------------------

class TestAPIJobs:
    def test_list_jobs_empty(self, client, auth_headers):
        r = client.get("/api/v1/jobs", headers=auth_headers)
        assert r.status_code == 200
        assert "jobs" in r.get_json()

    def test_get_missing_job(self, client, auth_headers):
        r = client.get("/api/v1/jobs/nonexistent", headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert data["status"] == "missing"

    def test_cancel_missing_job(self, client, auth_headers):
        r = client.post("/api/v1/jobs/nonexistent/cancel", headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert data["status"] == "missing"

    def test_async_classify_job_lifecycle(self, client, auth_headers, classificator_file, example_file):
        """Start async classify, poll status, get result."""
        # start
        r = client.post("/api/v1/classify", json={
            "descriptions": TEST_DESCRIPTIONS,
            "classificator_file": str(classificator_file),
            "examples_files": [str(example_file)],
            "async": "true",
        }, headers=auth_headers)
        job_id = r.get_json()["job_id"]

        # poll until done (with timeout)
        import time
        for _ in range(50):
            r = client.get(f"/api/v1/jobs/{job_id}", headers=auth_headers)
            data = r.get_json()
            if data["status"] in ("done", "error"):
                break
            time.sleep(0.1)

        assert data["status"] == "done"
        assert "predictions" in data["result"]
        assert len(data["result"]["predictions"]) == 3

    def test_download_not_found(self, client, auth_headers):
        r = client.get("/api/v1/jobs/abc/download/nonexistent.xlsx", headers=auth_headers)
        assert r.status_code == 404

    def test_download_after_classify(self, client, auth_headers, classificator_file, example_file):
        """After synchronous classify, the result file should be downloadable."""
        r = client.post("/api/v1/classify", json={
            "descriptions": ["Water leak"],
            "classificator_file": str(classificator_file),
            "examples_files": [str(example_file)],
        }, headers=auth_headers)
        filename = r.get_json()["downloads"]["full_file"]

        r = client.get(f"/api/v1/jobs/any/download/{filename}", headers=auth_headers)
        assert r.status_code == 200


# ---------------------------------------------------------------------------
# settings tests
# ---------------------------------------------------------------------------

class TestAPISettings:
    def test_get_settings(self, client, auth_headers):
        r = client.get("/api/v1/settings", headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert "provider" in data
        assert "api_model" in data

    def test_update_settings_json(self, client, auth_headers):
        r = client.post("/api/v1/settings", json={
            "provider": "ollama",
            "ollama_base_url": "http://localhost:11434",
            "ollama_model": "test-model",
        }, headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert data["provider"] == "ollama"
        assert data["ollama_model"] == "test-model"

    def test_api_settings_do_not_expose_or_change_web_classification_preferences(self, client, auth_headers):
        from classificator_app.ai_settings import load_classification_settings

        with client.session_transaction() as session:
            session['authenticated'] = True
        saved = client.post('/settings/ai', data={'suggest_mode': 'pilot18', 'report_batch_size': '50'})
        assert saved.status_code == 302 and saved.headers['Location'] == '/?page=settings'
        original = client.get('/api/v1/settings', headers=auth_headers)
        updated = client.post('/api/v1/settings', json={'suggest_mode': 'all_candidates', 'report_batch_size': 5},
                              headers=auth_headers)
        assert original.status_code == updated.status_code == 200
        for response in (original, updated):
            assert {'suggest_mode', 'report_batch_size'}.isdisjoint(response.get_json())
        assert load_classification_settings() == {'suggest_mode': 'pilot18', 'report_batch_size': 50}

    def test_update_settings_form(self, client, auth_headers):
        r = client.post("/api/v1/settings", data={
            "provider": "none",
        }, headers=auth_headers)
        assert r.status_code == 200
        assert r.get_json()["provider"] == "none"


# ---------------------------------------------------------------------------
# references tests
# ---------------------------------------------------------------------------

class TestAPIReferences:
    def test_get_references(self, client, auth_headers):
        r = client.get("/api/v1/references", headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert "classificator_path" in data
        assert "training_paths" in data

    def test_set_references_json(self, client, auth_headers, classificator_file, example_file):
        r = client.post("/api/v1/references", json={
            "classificator_path": str(classificator_file),
            "training_paths": [str(example_file)],
        }, headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert data["classificator_path"] == str(classificator_file)
        assert str(example_file) in data["training_paths"]

    def test_set_invalid_reference_path(self, client, auth_headers):
        r = client.post("/api/v1/references", json={
            "classificator_path": "/nonexistent/path.xlsx",
        }, headers=auth_headers)
        assert r.status_code == 200
        data = r.get_json()
        assert data["classificator_path"] == ""

    def test_classify_uses_saved_references(self, client, auth_headers, classificator_file, example_file):
        """After setting references, classify should work without specifying file paths."""
        client.post("/api/v1/references", json={
            "classificator_path": str(classificator_file),
            "training_paths": [str(example_file)],
        }, headers=auth_headers)

        r = client.post("/api/v1/classify", json={
            "descriptions": ["Water leak"],
        }, headers=auth_headers)
        assert r.status_code == 200
        assert len(r.get_json()["predictions"]) == 1


# ---------------------------------------------------------------------------
# security tests
# ---------------------------------------------------------------------------

class TestAPISecurity:
    def test_path_traversal_rejected(self, client, auth_headers):
        """Paths outside project root should be rejected."""
        r = client.post("/api/v1/classify", json={
            "descriptions": ["test"],
            "classificator_file": "/etc/passwd",
        }, headers=auth_headers)
        assert r.status_code == 400