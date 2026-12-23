"""Contract tests for the v10 changes.

Each test here fails on the v9 build and passes on v10. They need no network.
"""
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("ALLOW_UNAUTHENTICATED", "1")

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import sklearn  # noqa: E402

import app as service  # noqa: E402
import config as cfg  # noqa: E402
from khidmaty.env_check import (EnvironmentMismatchError, check_environment,  # noqa: E402
                                recorded_versions)

META = json.loads((ROOT / "artifacts" / "meta.json").read_text(encoding="utf-8"))
client = TestClient(service.app)

# Packages that only a test run or a training run needs. None of them may be in
# the serving pins: they are what made the v9 file 48 lines long.
NOT_FOR_SERVING = {"pytest", "pluggy", "iniconfig", "pandas", "openpyxl",
                   "et-xmlfile", "python-dateutil", "pytz", "tomli", "pygments"}


def pinned() -> dict:
    pins = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, version = line.partition("==")
        pins[name.strip().lower()] = version.strip()
    return pins


# ------------------------------------------------ 1. environment and pins
def test_requirements_pin_matches_the_environment_that_built_the_artifacts():
    pins = pinned()
    assert pins["scikit-learn"] == sklearn.__version__
    assert pins["scikit-learn"] == META["environment"]["scikit-learn"]
    for name, version in pins.items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
        assert installed == version, f"{name}: pinned {version}, installed {installed}"


def test_requirements_is_the_serving_set_only():
    pins = pinned()
    assert not (set(pins) & NOT_FOR_SERVING), set(pins) & NOT_FOR_SERVING
    for needed in ("fastapi", "uvicorn", "pydantic", "scikit-learn", "numpy",
                   "scipy", "joblib", "rapidfuzz", "python-multipart", "requests"):
        assert needed in pins, needed
    assert len(pins) < 40, len(pins)


def test_artifacts_were_trained_on_python_312():
    # The build is pinned to the App Service interpreter. Running the tests on
    # another interpreter is fine: check_environment reports it as a warning.
    assert META["environment"]["python"].startswith("3.12")


def test_environment_check_passes_on_the_shipped_artifacts():
    report = check_environment(ROOT / "artifacts")
    assert report["ok"] is True
    assert report["installed"]["scikit-learn"] == sklearn.__version__
    assert report["recorded"]["scikit-learn"] == sklearn.__version__


def test_environment_check_refuses_a_sklearn_mismatch(tmp_path):
    meta = dict(META)
    meta["environment"] = {**META["environment"], "scikit-learn": "1.5.2"}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(EnvironmentMismatchError) as excinfo:
        check_environment(tmp_path)
    message = str(excinfo.value)
    assert "1.5.2" in message
    assert sklearn.__version__ in message
    assert "requirements.txt" in message


def test_environment_check_warns_on_a_python_minor_mismatch(tmp_path):
    meta = dict(META)
    meta["environment"] = {**META["environment"], "python": "3.10.12"}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    report = check_environment(tmp_path)
    assert report["ok"] is True  # a warning, not a refusal
    assert any("python" in w for w in report.get("warnings", []))


def test_artifacts_record_the_version_that_pickled_them():
    for name in ("category_model.joblib", "priority_model.joblib", "oos_gate.joblib"):
        import joblib
        bundle = joblib.load(ROOT / "artifacts" / name)
        assert bundle["environment"]["scikit-learn"] == sklearn.__version__


def test_health_reports_both_versions():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["sklearn_running"] == body["sklearn_artifacts"] == sklearn.__version__
    assert body["python_running"].startswith("3.12")


# ------------------------------------------------- 2. oos threshold source
def test_oos_threshold_comes_from_meta_json():
    assert service.engine.oos_threshold == META["oos_threshold"]
    assert "meta.json" in service.engine.oos_threshold_source


def test_config_value_does_not_override_meta_json():
    from khidmaty.inference import KhidmatyEngine

    engine = KhidmatyEngine(cfg.ARTIFACTS_DIR, cfg.DEPARTMENT_BY_CATEGORY,
                            oos_threshold=0.99)
    assert engine.oos_threshold == META["oos_threshold"]
    assert "meta.json" in engine.oos_threshold_source


def test_config_value_is_used_only_when_meta_has_no_threshold(tmp_path):
    from khidmaty.inference import KhidmatyEngine

    (tmp_path / "meta.json").write_text(json.dumps({"version": "10.0.0"}), encoding="utf-8")
    engine = KhidmatyEngine(tmp_path, cfg.DEPARTMENT_BY_CATEGORY,
                            oos_threshold=cfg.OOS_REVIEW_THRESHOLD_FALLBACK)
    assert engine.oos_threshold == cfg.OOS_REVIEW_THRESHOLD_FALLBACK
    assert "fallback" in engine.oos_threshold_source


def test_predict_reports_the_threshold_it_used():
    body = client.post("/predict", json={"text": "فيه ماسورة مياه مكسورة في الشارع"}).json()
    assert body["thresholds"]["out_of_scope"] == META["oos_threshold"]
    assert "meta.json" in body["thresholds"]["out_of_scope_source"]


# ------------------------------------------------ 3. review rules are wired
def test_low_confidence_sends_to_review():
    engine = service.engine
    original = engine.review_threshold
    engine.review_threshold = 1.01
    try:
        result = engine.analyze("فيه ماسورة مياه مكسورة في الشارع")
    finally:
        engine.review_threshold = original
    assert result["needs_manual_review"] is True
    assert any("عتبة المراجعة" in reason for reason in result["review_reasons"])


def test_request_intent_lowers_the_out_of_scope_bar():
    engine = service.engine
    oos, intent = engine.oos_threshold, engine.oos_request_threshold
    engine.oos_threshold, engine.oos_request_threshold = 1.0, 0.0
    try:
        result = engine.analyze("محتاج اعرف مواعيد عربية النظافة في شارعنا")
    finally:
        engine.oos_threshold, engine.oos_request_threshold = oos, intent
    assert result["request_intent"] is True
    assert any("طلب" in reason or "استفسار" in reason for reason in result["review_reasons"])


def test_the_request_intent_threshold_stays_at_035():
    assert cfg.OOS_REQUEST_INTENT_THRESHOLD == 0.35


def test_review_rate_is_measured_and_reported():
    review = META["review"]
    assert 0.0 <= review["valid_review_rate"] <= 1.0
    assert review["oos_threshold_used"] == META["oos_threshold"]
    assert review["valid_review_reasons"]


# ------------------------------------------------------ 4. open by default
def test_service_is_open_by_default():
    assert cfg.ALLOW_UNAUTHENTICATED is True
    assert client.post("/predict", json={"text": "فيه ماسورة مياه مكسورة"}).status_code == 200


def test_docs_are_on_by_default():
    assert cfg.ENABLE_API_DOCS is True
    assert service.app.docs_url == "/docs"
    assert service.app.openapi_url == "/openapi.json"
    assert client.get("/openapi.json").status_code == 200


def test_docs_can_be_turned_off():
    code = "import app; print(app.app.docs_url, app.app.openapi_url)"
    env = {**os.environ, "KHIDMATY_ENABLE_DOCS": "0", "ALLOW_UNAUTHENTICATED": "1"}
    result = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    assert "None None" in result.stdout


def test_the_old_docs_variable_is_still_read():
    code = "import config; print(config.ENABLE_API_DOCS)"
    env = {**os.environ, "ENABLE_API_DOCS": "0"}
    env.pop("KHIDMATY_ENABLE_DOCS", None)
    result = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_root_answers_instead_of_404():
    body = client.get("/").json()
    assert body["service"] == "Khidmaty AI"
    assert body["status"] == "ok"
    assert body["version"] == cfg.SERVICE_VERSION
    assert body["docs"] == "/docs"
    assert body["auth_required"] is False


def test_config_has_no_placeholder_urls():
    text = (ROOT / "config.py").read_text(encoding="utf-8")
    assert "REPLACE-ME" not in text
    assert not hasattr(cfg, "NLP_API_URL")
    assert not hasattr(cfg, "VOICE_API_URL")


# ------------------------------------------------------------ 5. voice route
def test_voice_route_is_registered_but_refuses_without_a_key(monkeypatch):
    monkeypatch.setattr(service.cfg, "GROQ_API_KEY", "")
    assert "/analyze-voice/" in {route.path for route in service.app.routes}
    response = client.post("/analyze-voice/",
                           files={"file": ("clip.ogg", b"not really audio", "audio/ogg")})
    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_voice_route_rejects_an_unknown_suffix(monkeypatch):
    monkeypatch.setattr(service.cfg, "GROQ_API_KEY", "test-key")
    response = client.post("/analyze-voice/",
                           files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def test_voice_route_transcribes_then_analyses(monkeypatch):
    from voice import voice_pipeline as vp

    monkeypatch.setattr(service.cfg, "GROQ_API_KEY", "test-key")

    def fake_transcribe(path, api_key=None, model="whisper-large-v3-turbo", base_url=None):
        assert api_key == "test-key"
        return {"raw_text": "ماسورة غاز مكسورة", "fixed_text": "ماسورة غاز مكسورة",
                "seconds": 0.2, "engine": model}

    monkeypatch.setattr(vp, "transcribe_groq", fake_transcribe)
    response = client.post("/analyze-voice/",
                           files={"file": ("clip.ogg", b"fake-audio-bytes", "audio/ogg")})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "ماسورة غاز مكسورة"
    assert body["nlp_result"]["emergency"]["fired"] is True
    assert body["nlp_result"]["department"] == "شركة الغاز"


def test_health_reports_voice_state(monkeypatch):
    monkeypatch.setattr(service.cfg, "GROQ_API_KEY", "")
    assert client.get("/health").json()["voice_enabled"] is False
    monkeypatch.setattr(service.cfg, "GROQ_API_KEY", "test-key")
    assert client.get("/health").json()["voice_enabled"] is True


# ------------------------------------------------- 6. voice pipeline calls
def test_process_voice_note_accepts_api_url_and_token(monkeypatch):
    from voice import voice_pipeline as vp

    captured = {}

    def fake_transcribe(path, api_key=None, model="whisper-large-v3-turbo", base_url=None):
        captured["transcribe"] = {"api_key": api_key, "model": model, "base_url": base_url}
        return {"raw_text": "نص", "fixed_text": "نص", "seconds": 0.1, "engine": model}

    def fake_analyze(text, api_url=None, token=None):
        captured["analyze"] = {"text": text, "api_url": api_url, "token": token}
        return {"predicted_category": "Road Damage"}

    monkeypatch.setattr(vp, "transcribe_groq", fake_transcribe)
    monkeypatch.setattr(vp, "analyze_text", fake_analyze)

    result = vp.process_voice_note("clip.ogg", engine="groq", api_key="k",
                                   api_url="https://nlp.example", token="t")
    assert captured["transcribe"]["api_key"] == "k"
    assert captured["transcribe"]["model"] == "whisper-large-v3-turbo"
    assert captured["transcribe"]["base_url"] == vp.GROQ_BASE_URL
    assert captured["analyze"] == {"text": "نص", "api_url": "https://nlp.example", "token": "t"}
    assert result["decision"]["predicted_category"] == "Road Damage"


def test_process_voice_note_forwards_local_options(monkeypatch):
    from voice import voice_pipeline as vp

    captured = {}

    def fake_local(path, model_size="small", beam_size=2):
        captured.update({"model_size": model_size, "beam_size": beam_size})
        return {"raw_text": "نص", "fixed_text": "نص", "seconds": 1.0, "engine": "local"}

    monkeypatch.setattr(vp, "transcribe_local", fake_local)
    monkeypatch.setattr(vp, "analyze_text", lambda text, api_url=None, token=None: {})
    vp.process_voice_note("clip.ogg", engine="local", model_size="medium", beam_size=5)
    assert captured == {"model_size": "medium", "beam_size": 5}


def test_process_voice_note_rejects_an_unknown_engine():
    from voice import voice_pipeline as vp

    with pytest.raises(ValueError):
        vp.process_voice_note("clip.ogg", engine="groqq")


# ------------------------------------------------------ 7. v10.1: voice route
def test_voice_route_is_a_blocking_def_so_the_server_keeps_answering():
    import asyncio
    import inspect

    # An async def that calls requests.post blocks the only worker for the whole
    # Groq round trip. A plain def is run in FastAPI's thread pool instead.
    assert not asyncio.iscoroutinefunction(service.analyze_voice)
    source = inspect.getsource(service.analyze_voice)
    assert "file.file.read()" in source
    assert "await " not in source


GROQ_DOCUMENTED_TYPES = {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a",
                         ".ogg", ".wav", ".webm"}


def test_the_route_only_accepts_the_formats_groq_documents():
    assert set(cfg.VOICE_SUFFIXES) <= GROQ_DOCUMENTED_TYPES
    for dropped in (".oga", ".opus", ".aac", ".amr", ".3gp"):
        assert dropped not in cfg.VOICE_SUFFIXES, dropped


def test_an_opus_upload_is_refused_here_not_by_groq(monkeypatch):
    monkeypatch.setattr(service.cfg, "GROQ_API_KEY", "test-key")
    response = client.post("/analyze-voice/",
                           files={"file": ("PTT-2026.opus", b"OggS....", "audio/ogg")})
    assert response.status_code == 415
    assert ".ogg" in response.json()["detail"]


def test_transcribe_groq_sends_the_type_of_the_file_it_was_given(monkeypatch, tmp_path):
    import requests

    from voice import voice_pipeline as vp

    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"text": "ماسورة غاز مكسورة"}

    def fake_post(url, headers=None, files=None, data=None, timeout=None):
        captured["files"] = files
        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)

    for name, expected in (("clip.wav", "audio/wav"), ("clip.mp3", "audio/mpeg"),
                           ("clip.ogg", "audio/ogg"), ("clip.m4a", "audio/mp4"),
                           ("clip.mp4", "audio/mp4"), ("clip.webm", "audio/webm"),
                           ("clip.flac", "audio/flac")):
        path = tmp_path / name
        path.write_bytes(b"not really audio")
        vp.transcribe_groq(str(path), api_key="k")
        sent_name, _handle, content_type = captured["files"]["file"]
        assert sent_name == name
        assert content_type == expected, (name, content_type)

    unknown = tmp_path / "clip.bin"
    unknown.write_bytes(b"x")
    vp.transcribe_groq(str(unknown), api_key="k")
    assert captured["files"]["file"][2] == "application/octet-stream"


def test_audio_content_type_helper():
    from voice.voice_pipeline import audio_content_type

    assert audio_content_type("a.ogg") == "audio/ogg"
    assert audio_content_type("a.mp3") == "audio/mpeg"
    assert audio_content_type("a.opus") == "audio/ogg"  # same Ogg container
    assert audio_content_type("a.weird") == "application/octet-stream"
