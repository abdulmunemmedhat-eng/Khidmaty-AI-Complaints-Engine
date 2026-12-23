"""
Khidmaty AI service - v10.1.

Routes
  GET  /                   small status payload (what this is, what is open)
  GET  /health             real inference, versions, thresholds, voice state
  POST /predict            text -> category, priority, department, confidence
  POST /check-duplicate    duplicate decision by characters and numbers only
  POST /analyze-text       /predict + /check-duplicate in one call
  POST /analyze-voice/     audio upload -> Groq transcript -> /predict analysis

v10.1 is v10 with four fixes: /analyze-text/ takes the district and the
complaint_text alias and validates letters like /predict; /analyze-voice/ is a
blocking route read from the upload object so one recording cannot freeze the
server, and the content type sent to Groq comes from the file; a negated break
no longer fires the gas gate; and an open complaint with no timestamp can now
be matched, compared at zero hours.

Run locally:
    uvicorn app:app --host 0.0.0.0 --port 8000

Turn the token back on:      ALLOW_UNAUTHENTICATED=0 SERVICE_TOKEN=... uvicorn ...
Turn the API docs off:       KHIDMATY_ENABLE_DOCS=0 uvicorn ...
Turn the voice route on:     GROQ_API_KEY=gsk_... uvicorn ...
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

import config as cfg
from khidmaty.env_check import EnvironmentMismatchError, check_environment
from khidmaty.inference import KhidmatyEngine

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("khidmaty.api")

app = FastAPI(
    title="Khidmaty AI",
    version=cfg.SERVICE_VERSION,
    description="تصنيف الشكاوى وأولويتها، بوابة طوارئ، وكشف تكرار - بدون أي GPS.",
    # On by default in v10; KHIDMATY_ENABLE_DOCS=0 turns them off.
    docs_url="/docs" if cfg.ENABLE_API_DOCS else None,
    redoc_url="/redoc" if cfg.ENABLE_API_DOCS else None,
    openapi_url="/openapi.json" if cfg.ENABLE_API_DOCS else None,
)

# Refuse to start when the artifacts were pickled in another environment. This
# is the check that turns a silent NotFittedError under load into one line at
# startup, with the two versions and the command that fixes it.
try:
    ENVIRONMENT = check_environment(cfg.ARTIFACTS_DIR)
except EnvironmentMismatchError as exc:
    logger.critical("%s", exc)
    raise

engine = KhidmatyEngine(
    artifacts_dir=cfg.ARTIFACTS_DIR,
    department_by_category=cfg.DEPARTMENT_BY_CATEGORY,
    review_threshold=cfg.CATEGORY_REVIEW_THRESHOLD,
    margin_threshold=cfg.MARGIN_REVIEW_THRESHOLD,
    # Fallback only: the engine prefers artifacts/meta.json ("oos_threshold").
    oos_threshold=cfg.OOS_REVIEW_THRESHOLD_FALLBACK,
    oos_request_threshold=cfg.OOS_REQUEST_INTENT_THRESHOLD,
    treat_burning_waste_as_fire=cfg.TREAT_BURNING_WASTE_AS_FIRE,
    electrical_as_emergency=cfg.ELECTRICAL_AS_EMERGENCY,
)

_STARTED_AT = time.time()

ENDPOINTS = ["/", "/health", "/predict", "/check-duplicate/", "/analyze-text/",
             "/analyze-voice/"]


def voice_available() -> bool:
    """Voice works only when the route is on and a Groq key is in the environment."""
    return bool(cfg.VOICE_ROUTE_ENABLED and cfg.GROQ_API_KEY)


# --------------------------------------------------------------------- auth
def require_token(x_service_token: Optional[str] = Header(default=None)) -> None:
    if cfg.ALLOW_UNAUTHENTICATED:
        return
    if not cfg.SERVICE_TOKEN:
        raise HTTPException(status_code=503,
                            detail="الخدمة غير مهيأة: SERVICE_TOKEN غير مضبوط على السيرفر")
    if not x_service_token or not secrets.compare_digest(x_service_token, cfg.SERVICE_TOKEN):
        raise HTTPException(status_code=401, detail="غير مصرح")


# ------------------------------------------------------------------ logging
def log_event(event: str, payload: Dict[str, Any]) -> None:
    record = {"event": event, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **payload}
    logger.info(json.dumps(record, ensure_ascii=False))


# ------------------------------------------------------------------ schemas
class PredictRequest(BaseModel):
    """`text` is the field v7-v9 used. `complaint_text` is accepted as the same
    field so an older .NET binding keeps working without a change."""
    text: Optional[str] = Field(default=None, max_length=2000)
    complaint_text: Optional[str] = Field(default=None, max_length=2000)
    # Legacy fields from v7: accepted so the backend does not break, and
    # ignored here. Location is the backend's job after login.
    district: Optional[str] = None
    location_text: Optional[str] = None
    gps: Optional[Any] = None

    @model_validator(mode="after")
    def pick_the_text_field(self):
        value = (self.text or "").strip() or (self.complaint_text or "").strip()
        if len(value) < 2:
            raise ValueError("النص مطلوب في text أو complaint_text (حرفان على الأقل)")
        if not any(ch.isalpha() for ch in value):
            raise ValueError("النص لا يحتوي على حروف")
        self.text = value
        return self


class ComplaintItem(BaseModel):
    id: Optional[str] = None
    category: Optional[str] = None
    priority: Optional[str] = "Medium"
    status: Optional[str] = "Open"
    text: str = Field(..., min_length=1, max_length=2000)
    reporter_id: Optional[str] = None
    reporter_ids: Optional[List[str]] = None
    report_count: int = 1
    timestamp: Optional[str] = None
    created_at: Optional[str] = None
    # Used by the duplicate guard: when both sides carry a district and the two
    # differ, the pair is not merged. Absent on either side -> unchanged.
    district: Optional[str] = None
    location_text: Optional[str] = None  # ignored
    gps: Optional[Any] = None           # ignored

    @model_validator(mode="before")
    @classmethod
    def coerce_ids(cls, value):
        if isinstance(value, dict):
            ids = value.get("reporter_ids")
            if isinstance(ids, str):
                value = {**value, "reporter_ids": [ids] if ids.strip() else []}
        return value


class CheckDuplicateRequest(BaseModel):
    new_complaint: ComplaintItem
    open_complaints: List[ComplaintItem] = Field(default_factory=list)


class AnalyzeTextRequest(BaseModel):
    """Same text rules as /predict, plus the district the duplicate guard needs.

    v10.1: `complaint_text` is accepted as an alias for `text`, the text must
    carry letters (the check /predict already made), and `district` is passed
    into the new complaint, so the guard works here and not only on
    /check-duplicate/.
    """
    text: Optional[str] = Field(default=None, max_length=2000)
    complaint_text: Optional[str] = Field(default=None, max_length=2000)
    reporter_id: Optional[str] = None
    timestamp: Optional[str] = None
    district: Optional[str] = None
    open_complaints: List[ComplaintItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def pick_the_text_field(self):
        value = (self.text or "").strip() or (self.complaint_text or "").strip()
        if len(value) < 2:
            raise ValueError("النص مطلوب في text أو complaint_text (حرفان على الأقل)")
        if not any(ch.isalpha() for ch in value):
            raise ValueError("النص لا يحتوي على حروف")
        self.text = value
        return self


# ------------------------------------------------------------------- routes
@app.get("/")
def root() -> Dict[str, Any]:
    """A small status payload, so the root URL answers instead of 404."""
    return {
        "service": "Khidmaty AI",
        "status": "ok" if engine.loaded else "degraded",
        "version": cfg.SERVICE_VERSION,
        "model_version": engine.meta.get("version"),
        "docs": "/docs" if cfg.ENABLE_API_DOCS else None,
        "auth_required": not cfg.ALLOW_UNAUTHENTICATED,
        "voice_enabled": voice_available(),
        "endpoints": ENDPOINTS,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    """A real inference on a fixed string, so a corrupt artifact shows up."""
    probe = "فيه ماسورة مياه مكسورة في الشارع"
    started = time.perf_counter()
    try:
        result = engine.analyze(probe)
        ok = result.get("predicted_category") is not None
    except Exception:
        logger.exception("health probe failed")
        ok = False
        result = {}
    return {
        "status": "ok" if ok else "degraded",
        "version": cfg.SERVICE_VERSION,
        "models_loaded": engine.loaded,
        "model_version": engine.meta.get("version"),
        "trained_at": engine.meta.get("trained_at"),
        "sklearn_running": ENVIRONMENT["installed"].get("scikit-learn"),
        "sklearn_artifacts": ENVIRONMENT["recorded"].get("scikit-learn"),
        "python_running": ENVIRONMENT["installed"].get("python"),
        "python_artifacts": ENVIRONMENT["recorded"].get("python"),
        "out_of_scope_threshold": engine.oos_threshold,
        "out_of_scope_threshold_source": engine.oos_threshold_source,
        "docs_enabled": cfg.ENABLE_API_DOCS,
        "auth_required": not cfg.ALLOW_UNAUTHENTICATED,
        "voice_enabled": voice_available(),
        "groq_key_present": bool(cfg.GROQ_API_KEY),
        "probe_category": result.get("predicted_category"),
        "probe_latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "uptime_seconds": round(time.time() - _STARTED_AT, 1),
    }


@app.post("/predict", dependencies=[Depends(require_token)])
@app.post("/predict/", dependencies=[Depends(require_token)], include_in_schema=False)
def predict(payload: PredictRequest, request: Request) -> Dict[str, Any]:
    started = time.perf_counter()
    try:
        result = engine.analyze(payload.text)
    except Exception:
        logger.exception("predict failed")
        raise HTTPException(status_code=500, detail="حدث خطأ داخلي أثناء تحليل الشكوى")

    result["total_time_ms"] = round((time.perf_counter() - started) * 1000, 2)
    log_event("predict", {
        "text_sha256_12": hashlib.sha256(payload.text.encode("utf-8")).hexdigest()[:12],
        "category": result.get("predicted_category"),
        "category_confidence": result.get("category_confidence"),
        "priority": result.get("predicted_priority"),
        "emergency": (result.get("emergency") or {}).get("fired"),
        "review": result.get("needs_manual_review"),
        "model_version": cfg.SERVICE_VERSION,
    })
    return result


@app.post("/check-duplicate/", dependencies=[Depends(require_token)])
@app.post("/check-duplicate", dependencies=[Depends(require_token)], include_in_schema=False)
def check_duplicate(payload: CheckDuplicateRequest, request: Request) -> Dict[str, Any]:
    new_item = payload.new_complaint.model_dump()
    pool = [item.model_dump() for item in payload.open_complaints]
    try:
        result = engine.check_duplicate(new_item, pool, cfg.AUTO_MERGE_SCORE, cfg.REVIEW_SCORE,
                                        district_guard=cfg.DISTRICT_GUARD_ENABLED)
    except Exception:
        logger.exception("check-duplicate failed")
        raise HTTPException(status_code=500, detail="حدث خطأ داخلي في كشف التكرار")

    log_event("check_duplicate", {
        "new_id": new_item.get("id"),
        "duplicate": result.get("is_duplicate"),
        "score": result.get("similarity_score"),
        "candidates": len(pool),
        "district_blocked": result.get("district_blocked", 0),
    })
    return result


@app.post("/analyze-text/", dependencies=[Depends(require_token)])
@app.post("/analyze-text", dependencies=[Depends(require_token)], include_in_schema=False)
def analyze_text(payload: AnalyzeTextRequest, request: Request) -> Dict[str, Any]:
    started = time.perf_counter()
    try:
        nlp = engine.analyze(payload.text)
        new_item = {
            "id": str(uuid.uuid4())[:8],
            "category": nlp.get("predicted_category"),
            "priority": nlp.get("predicted_priority"),
            "text": payload.text,
            "reporter_id": payload.reporter_id,
            # v10.1: the district travels with the complaint, so the veto the
            # backend relies on here works on /analyze-text/ too.
            "district": payload.district,
            "timestamp": payload.timestamp or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "report_count": 1,
        }
        dup = engine.check_duplicate(new_item, [x.model_dump() for x in payload.open_complaints],
                                     cfg.AUTO_MERGE_SCORE, cfg.REVIEW_SCORE,
                                     district_guard=cfg.DISTRICT_GUARD_ENABLED)
    except Exception:
        logger.exception("analyze-text failed")
        raise HTTPException(status_code=500, detail="حدث خطأ داخلي أثناء تحليل الشكوى")

    log_event("analyze_text", {
        "category": nlp.get("predicted_category"),
        "priority": nlp.get("predicted_priority"),
        "duplicate": dup.get("is_duplicate"),
    })
    return {
        "status": "success",
        "total_time_sec": round(time.perf_counter() - started, 3),
        "nlp_result": nlp,
        "duplicate_decision": dup,
    }


@app.post("/analyze-voice/", dependencies=[Depends(require_token)])
@app.post("/analyze-voice", dependencies=[Depends(require_token)], include_in_schema=False)
def analyze_voice(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Audio upload -> Groq transcript -> the same analysis as /predict.

    Needs a Groq key in the environment (GROQ_API_KEY). Without one the route
    answers 503 with a clear message; it never fails at import.

    Plain `def`, not `async def`, on purpose: the transcription is a blocking
    HTTP call to Groq, and with --workers 1 an async route that blocks freezes
    every other request on the server until Groq answers. FastAPI runs a `def`
    route in its thread pool, so /predict keeps answering meanwhile.
    """
    if not cfg.VOICE_ROUTE_ENABLED:
        raise HTTPException(
            status_code=503,
            detail="مسار الصوت متوقف: KHIDMATY_ENABLE_VOICE=0. شيله أو خليه 1 عشان يشتغل.",
        )
    if not cfg.GROQ_API_KEY:
        raise HTTPException(
            status_code=503,
            detail=("مسار الصوت محتاج مفتاح Groq. ضيف GROQ_API_KEY في "
                    "Azure -> Configuration -> Application settings وأعد تشغيل الخدمة."),
        )

    filename = Path(file.filename or "clip.ogg").name
    suffix = Path(filename).suffix.lower() or ".ogg"
    if suffix not in cfg.VOICE_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"صيغة الملف {suffix} غير مدعومة. المدعوم: {', '.join(cfg.VOICE_SUFFIXES)}",
        )

    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="الملف فاضي")
    if len(data) > cfg.MAX_VOICE_BYTES:
        raise HTTPException(status_code=413,
                            detail=f"الملف أكبر من {cfg.MAX_VOICE_BYTES // (1024 * 1024)} ميجابايت")

    started = time.perf_counter()
    path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(data)
            path = handle.name
        from voice.voice_pipeline import transcribe_groq  # heavy import, only when used
        transcript = transcribe_groq(path, api_key=cfg.GROQ_API_KEY,
                                     model=cfg.GROQ_ASR_MODEL,
                                     base_url=cfg.GROQ_BASE_URL)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("voice transcription failed")
        raise HTTPException(
            status_code=502,
            detail=f"تعذر تحويل الصوت إلى كلام عبر Groq: {exc}",
        )
    finally:
        if path and os.path.exists(path):
            os.unlink(path)

    text = (transcript.get("fixed_text") or transcript.get("raw_text") or "").strip()
    if not text:
        raise HTTPException(status_code=422,
                            detail="التسجيل مفيهوش كلام مفهوم. جرّب تسجيل أوضح.")

    try:
        nlp = engine.analyze(text)
    except Exception:
        logger.exception("analyze-voice analysis failed")
        raise HTTPException(status_code=500, detail="حدث خطأ داخلي أثناء تحليل الشكوى")

    log_event("analyze_voice", {
        "file_suffix": suffix,
        "bytes": len(data),
        "transcript_chars": len(text),
        "category": nlp.get("predicted_category"),
        "priority": nlp.get("predicted_priority"),
        "emergency": (nlp.get("emergency") or {}).get("fired"),
        "total_time_ms": round((time.perf_counter() - started) * 1000, 1),
    })
    return {
        "status": "success",
        "file": filename,
        "transcript": transcript,
        "text": text,
        "nlp_result": nlp,
        "total_time_sec": round(time.perf_counter() - started, 3),
    }


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "حدث خطأ داخلي في الخدمة"})
