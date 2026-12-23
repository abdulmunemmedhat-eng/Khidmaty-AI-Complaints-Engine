"""
Khidmaty AI - one place for every setting you may want to change.

Nothing else in this project hard-codes a threshold or a file path.
Edit this file, not the code.
"""
from __future__ import annotations

import os
from pathlib import Path


def _flag(name: str, default: str = "1") -> bool:
    """Read a 0/1 environment flag. Unset or empty means the default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default == "1"
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _first_flag(names, default: str = "1") -> bool:
    """First of several accepted names that is set wins; otherwise the default."""
    for name in names:
        raw = os.getenv(name)
        if raw is not None and raw.strip():
            return _flag(name, default)
    return default == "1"


# ---------------------------------------------------------------- service
# v10.1: the four fixes on top of v10. The models are untouched, so
# artifacts/meta.json still says 10.0.0 and /health reports that as
# model_version; this is the service version.
SERVICE_VERSION = "10.1.0"

# Shared secret the backend sends as X-Service-Token. Set the same value in
# Azure (App Service -> Configuration -> Application settings).
SERVICE_TOKEN = os.getenv("SERVICE_TOKEN", "").strip()

# v10 opens the service by default: it answers with no token, so the demo and
# the .NET backend bindings work out of the box. The token path is still here,
# one line away: set ALLOW_UNAUTHENTICATED=0 in Azure and every request must
# then carry X-Service-Token: <SERVICE_TOKEN> or it is refused.
ALLOW_UNAUTHENTICATED = _flag("ALLOW_UNAUTHENTICATED", "1")

# Interactive API docs (/docs, /redoc, /openapi.json). ON by default in v10, so
# /docs works on a fresh Azure deploy with nothing to configure. Turn them off
# with KHIDMATY_ENABLE_DOCS=0 (or ENABLE_API_DOCS=0) once the demo is over: a
# live endpoint should not publish its schema to the internet. Read once, at
# startup.
ENABLE_API_DOCS = _first_flag(("KHIDMATY_ENABLE_DOCS", "ENABLE_API_DOCS"), "1")

# ---------------------------------------------------------------- artifacts
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", BASE_DIR / "artifacts"))
DATASET_FILE = Path(os.getenv(
    "KHIDMATY_DATASET",
    BASE_DIR / "data" / "khidmaty_dataset_v4_colloquial_augmented.xlsx",
))

# ---------------------------------------------------------------- models
CATEGORIES = [
    "Garbage Overflow",
    "Open Drains",
    "Road Damage",
    "Street Lighting",
    "Traffic Signals",
    "Water Leakage",
]
PRIORITIES = ["Low", "Medium", "High"]

DEPARTMENT_BY_CATEGORY = {
    "Water Leakage": "شركة المياه والصرف الصحي",
    "Open Drains": "شركة المياه والصرف الصحي",
    "Street Lighting": "شركة الكهرباء",
    "Traffic Signals": "إدارة المرور",
    "Garbage Overflow": "هيئة النظافة والتجميل",
    "Road Damage": "إدارة الطرق والكباري",
}

# ---------------------------------------------------------------- review rules
# A complaint goes to a human when the category model is unsure, when the text
# looks out of scope, or when the emergency gate fires. All four numbers below
# are used inside KhidmatyEngine.analyze().
CATEGORY_REVIEW_THRESHOLD = 0.55     # category confidence below this -> manual review
MARGIN_REVIEW_THRESHOLD = 0.12       # top-1 vs top-2 closer than this -> manual review

# A text that asks for information ("محتاج أعرف", "ممكن رقم", "استفسار") is also
# reviewed when its out-of-scope probability reaches this number, on top of the
# out-of-scope threshold below. It can only ADD reviews, never remove one, so it
# bites while it sits BELOW the measured threshold. At the measured 0.20 this
# value (0.35) is above it and adds nothing today: 0 of 216. Set it to 0.15 to
# add about 3 reviews per 216, or 0.10 to add about 6. Left at 0.35 on purpose:
# the owner asked for it to stay there.
OOS_REQUEST_INTENT_THRESHOLD = 0.35

# Out-of-scope threshold. The measured value is chosen by train/train_models.py
# and written to artifacts/meta.json under "oos_threshold". THAT FILE IS THE
# SOURCE OF TRUTH: the service reads it at startup and uses it. The number here
# is a FALLBACK ONLY, for the case where meta.json is missing or carries no
# oos_threshold key. Do not tune the gate here - retrain, or edit meta.json.
OOS_REVIEW_THRESHOLD_FALLBACK = 0.20

# ---------------------------------------------------------------- rules
# Burning rubbish next to homes is a SHOULD_FIRE case in your own
# Emergency_Test_Set, so it fires by default. Set False to keep burning-trash
# complaints with the cleaning authority instead.
TREAT_BURNING_WASTE_AS_FIRE = True
# Sparks and exposed wiring fire the gate and route to the electricity company.
ELECTRICAL_AS_EMERGENCY = True

# ---------------------------------------------------------------- voice
# POST /analyze-voice/ needs a Groq key: it transcribes the upload with a hosted
# Whisper model and runs the transcript through the same analysis. With no key
# in the environment the route answers 503 with a clear message instead of
# failing at import, and /health reports "voice_enabled": false.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
VOICE_ROUTE_ENABLED = _flag("KHIDMATY_ENABLE_VOICE", "1")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_ASR_MODEL = "whisper-large-v3-turbo"
LOCAL_WHISPER_MODEL = "small"
VOICE_LANGUAGE = "ar"
MAX_VOICE_BYTES = 20 * 1024 * 1024
# The formats Groq documents for /audio/transcriptions, and nothing else:
# flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav, webm. v10 also listed .oga, .opus,
# .aac, .amr and .3gp, which the route accepted and Groq then refused; those
# now get a clear 415 here instead of a 502 from Groq. A phone that exports
# .opus can be renamed to .ogg (same Ogg container) or converted with ffmpeg.
VOICE_SUFFIXES = (".ogg", ".mp3", ".m4a", ".wav", ".webm", ".flac",
                  ".mp4", ".mpeg", ".mpga")

# ---------------------------------------------------------------- duplicate
AUTO_MERGE_SCORE = 0.74
REVIEW_SCORE = 0.60
# When the backend sends a district on both complaints and the two differ, the
# pair is never merged. Absent on either side -> behaves exactly as before.
# v10.1 reads this on every call (khidmaty/duplicate.py: district_guard_enabled),
# so False really turns the veto off. The API passes it explicitly too.
DISTRICT_GUARD_ENABLED = True
