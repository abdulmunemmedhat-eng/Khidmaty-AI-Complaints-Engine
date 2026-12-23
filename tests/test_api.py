"""API smoke tests. They run the real service object against the saved artifacts."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("ALLOW_UNAUTHENTICATED", "1")

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import app as service  # noqa: E402

client = TestClient(service.app)


def test_health_runs_a_real_inference():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True
    assert body["probe_category"] is not None


def test_predict_returns_the_contract():
    response = client.post("/predict", json={"text": "فيه ماسورة مياه مكسورة في الشارع"})
    assert response.status_code == 200
    body = response.json()
    for key in ("predicted_category", "predicted_priority", "department",
                "category_confidence", "category_confidence_band", "needs_manual_review",
                "is_out_of_scope", "emergency"):
        assert key in body


def test_emergency_overrides_the_model():
    body = client.post("/predict", json={"text": "فيه تسريب غاز من اسطوانة البوتاجاز داخل الشقة"}).json()
    assert body["emergency"]["fired"] is True
    assert body["predicted_priority"] == "High"
    assert body["department"] == "الحماية المدنية"


def test_lighting_is_not_fire():
    body = client.post("/predict", json={"text": "الإنارة مش شغالة في شارعنا من أسبوع"}).json()
    assert body["emergency"]["fired"] is False


def test_legacy_location_fields_are_ignored():
    response = client.post("/predict", json={
        "text": "فيه بلاعة مفتوحة قدام البيت",
        "district": "مدينة نصر",
        "location_text": "شارع عباس العقاد",
        "gps": {"lat": 30.05, "lon": 31.34},
    })
    assert response.status_code == 200


def test_text_without_letters_is_rejected():
    assert client.post("/predict", json={"text": "12345"}).status_code == 422


def test_check_duplicate_endpoint():
    payload = {
        "new_complaint": {"id": "B", "category": "Water Leakage",
                          "text": "ماسورة مياه مكسورة في شارع الجيش",
                          "timestamp": "2026-12-08T12:00:00+02:00", "reporter_id": "r2"},
        "open_complaints": [{"id": "A", "category": "Water Leakage",
                             "text": "فيه ماسورة مية مكسورة في شارع الجيش من امبارح",
                             "timestamp": "2026-12-08T09:00:00+02:00", "reporter_id": "r1",
                             "status": "Open"}],
    }
    body = client.post("/check-duplicate/", json=payload).json()
    assert body["is_duplicate"] is True
    assert body["location_match_method"] is None


def test_auth_is_enforced_when_a_token_is_configured(monkeypatch):
    monkeypatch.setattr(service.cfg, "ALLOW_UNAUTHENTICATED", False)
    monkeypatch.setattr(service.cfg, "SERVICE_TOKEN", "secret-token")
    assert client.post("/predict", json={"text": "فيه ماسورة مياه مكسورة"}).status_code == 401
    ok = client.post("/predict", json={"text": "فيه ماسورة مياه مكسورة"},
                     headers={"X-Service-Token": "secret-token"})
    assert ok.status_code == 200


def test_auth_fails_closed_without_a_configured_token(monkeypatch):
    monkeypatch.setattr(service.cfg, "ALLOW_UNAUTHENTICATED", False)
    monkeypatch.setattr(service.cfg, "SERVICE_TOKEN", "")
    assert client.post("/predict", json={"text": "فيه ماسورة مياه مكسورة"}).status_code == 503


# ------------------------------------------------------------ v10 additions
def test_root_endpoint_answers():
    body = client.get("/").json()
    assert body["status"] == "ok"
    assert body["service"] == "Khidmaty AI"
    assert "/predict" in body["endpoints"]


def test_predict_accepts_complaint_text():
    payload = {"complaint_text": "فيه ماسورة مياه مكسورة في الشارع"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["predicted_category"] is not None


def test_predict_gives_the_same_answer_for_both_field_names():
    text = "الزبالة متراكمة عند باب المدرسة من اسبوع"
    a = client.post("/predict", json={"text": text}).json()
    b = client.post("/predict", json={"complaint_text": text}).json()
    assert a["predicted_category"] == b["predicted_category"]
    assert a["predicted_priority"] == b["predicted_priority"]


def test_predict_prefers_text_when_both_are_sent():
    body = client.post("/predict", json={
        "text": "فيه ماسورة مياه مكسورة في الشارع",
        "complaint_text": "الزبالة متراكمة عند باب المدرسة",
    }).json()
    assert body["predicted_category"] == "Water Leakage"


def test_predict_rejects_a_payload_with_no_text():
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"text": "", "complaint_text": ""}).status_code == 422


def test_analyze_text_endpoint():
    payload = {
        "text": "ماسورة مياه مكسورة في شارع الجيش",
        "reporter_id": "r9",
        "open_complaints": [{
            "id": "A", "category": "Water Leakage", "status": "Open",
            "text": "فيه ماسورة مية مكسورة في شارع الجيش من امبارح",
            "timestamp": "2026-12-08T09:00:00+02:00", "reporter_id": "r1",
        }],
    }
    body = client.post("/analyze-text/", json=payload).json()
    assert body["status"] == "success"
    assert body["nlp_result"]["predicted_category"] == "Water Leakage"
    assert body["duplicate_decision"]["is_duplicate"] is True


def test_check_duplicate_never_merges_two_districts():
    payload = {
        "new_complaint": {"id": "B", "category": "Water Leakage", "district": "المعادي",
                          "text": "ماسورة مياه مكسورة في شارع الجيش",
                          "timestamp": "2026-12-08T12:00:00+02:00", "reporter_id": "r2"},
        "open_complaints": [{"id": "A", "category": "Water Leakage", "district": "مدينة نصر",
                             "text": "فيه ماسورة مية مكسورة في شارع الجيش من امبارح",
                             "timestamp": "2026-12-08T09:00:00+02:00", "reporter_id": "r1",
                             "status": "Open"}],
    }
    body = client.post("/check-duplicate/", json=payload).json()
    assert body["is_duplicate"] is False
    assert body["district_blocked"] == 1


def test_check_duplicate_without_districts_behaves_as_before():
    payload = {
        "new_complaint": {"id": "B", "category": "Water Leakage",
                          "text": "ماسورة مياه مكسورة في شارع الجيش",
                          "timestamp": "2026-12-08T12:00:00+02:00", "reporter_id": "r2"},
        "open_complaints": [{"id": "A", "category": "Water Leakage",
                             "text": "فيه ماسورة مية مكسورة في شارع الجيش من امبارح",
                             "timestamp": "2026-12-08T09:00:00+02:00", "reporter_id": "r1",
                             "status": "Open"}],
    }
    body = client.post("/check-duplicate/", json=payload).json()
    assert body["is_duplicate"] is True
    assert body["district_blocked"] == 0


# ------------------------------------------------------------ v10.1 additions
def test_analyze_text_accepts_complaint_text():
    body = client.post("/analyze-text/",
                       json={"complaint_text": "فيه ماسورة مياه مكسورة في الشارع"}).json()
    assert body["status"] == "success"
    assert body["nlp_result"]["predicted_category"] == "Water Leakage"


def test_analyze_text_prefers_text_when_both_are_sent():
    body = client.post("/analyze-text/", json={
        "text": "فيه ماسورة مياه مكسورة في الشارع",
        "complaint_text": "الزبالة متراكمة عند باب المدرسة",
    }).json()
    assert body["nlp_result"]["predicted_category"] == "Water Leakage"


def test_analyze_text_rejects_a_text_without_letters():
    assert client.post("/analyze-text/", json={"text": "12345"}).status_code == 422
    assert client.post("/analyze-text/", json={"text": "   "}).status_code == 422
    assert client.post("/analyze-text/", json={}).status_code == 422


def test_analyze_text_applies_the_district_guard():
    payload = {
        "text": "ماسورة مياه مكسورة في شارع الجيش",
        "district": "المعادي",
        "open_complaints": [{"id": "A", "category": "Water Leakage", "district": "مدينة نصر",
                             "status": "Open", "reporter_id": "r1",
                             "text": "فيه ماسورة مية مكسورة في شارع الجيش من امبارح",
                             "timestamp": "2026-12-08T09:00:00+02:00"}],
    }
    body = client.post("/analyze-text/", json=payload).json()
    assert body["duplicate_decision"]["is_duplicate"] is False
    assert body["duplicate_decision"]["district_blocked"] == 1


def test_analyze_text_merges_in_the_same_district():
    payload = {
        "text": "ماسورة مياه مكسورة في شارع الجيش",
        "district": "مدينة نصر",
        "open_complaints": [{"id": "A", "category": "Water Leakage", "district": "مدينة نصر",
                             "status": "Open", "reporter_id": "r1",
                             "text": "فيه ماسورة مية مكسورة في شارع الجيش من امبارح",
                             "timestamp": "2026-12-08T09:00:00+02:00"}],
    }
    body = client.post("/analyze-text/", json=payload).json()
    assert body["duplicate_decision"]["is_duplicate"] is True
    assert body["duplicate_decision"]["district_blocked"] == 0


def test_analyze_text_without_a_district_behaves_as_before():
    payload = {
        "text": "ماسورة مياه مكسورة في شارع الجيش",
        "open_complaints": [{"id": "A", "category": "Water Leakage", "status": "Open",
                             "reporter_id": "r1",
                             "text": "فيه ماسورة مية مكسورة في شارع الجيش من امبارح",
                             "timestamp": "2026-12-08T09:00:00+02:00"}],
    }
    body = client.post("/analyze-text/", json=payload).json()
    assert body["duplicate_decision"]["is_duplicate"] is True
    assert body["duplicate_decision"]["district_blocked"] == 0


def _two_districts_payload():
    return {
        "new_complaint": {"id": "B", "category": "Water Leakage", "district": "المعادي",
                          "text": "ماسورة مياه مكسورة في شارع الجيش",
                          "timestamp": "2026-12-08T12:00:00+02:00", "reporter_id": "r2"},
        "open_complaints": [{"id": "A", "category": "Water Leakage", "district": "مدينة نصر",
                             "status": "Open", "reporter_id": "r1",
                             "text": "فيه ماسورة مية مكسورة في شارع الجيش من امبارح",
                             "timestamp": "2026-12-08T09:00:00+02:00"}],
    }


def test_the_district_guard_can_be_switched_off_from_config(monkeypatch):
    on = client.post("/check-duplicate/", json=_two_districts_payload()).json()
    assert on["is_duplicate"] is False
    assert on["district_guard"] is True

    monkeypatch.setattr(service.cfg, "DISTRICT_GUARD_ENABLED", False)
    off = client.post("/check-duplicate/", json=_two_districts_payload()).json()
    assert off["is_duplicate"] is True
    assert off["district_blocked"] == 0
    assert off["district_guard"] is False


def test_an_open_complaint_without_a_timestamp_can_match():
    payload = {
        "new_complaint": {"id": "B", "category": "Water Leakage",
                          "text": "ماسورة مياه مكسورة في شارع الجيش",
                          "timestamp": "2026-12-08T12:00:00+02:00", "reporter_id": "r2"},
        "open_complaints": [{"id": "A", "category": "Water Leakage", "status": "Open",
                             "reporter_id": "r1",
                             "text": "فيه ماسورة مية مكسورة في شارع الجيش من امبارح"}],
    }
    body = client.post("/check-duplicate/", json=payload).json()
    assert body["is_duplicate"] is True
    assert body["parent_has_no_time"] is True
    assert body["hours_since_parent"] == 0.0
    assert body["skipped_no_time"] == 1
    assert body["no_time_compared"] == 1
