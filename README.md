# Khidmaty AI — Smart Municipal Complaints & Voice Triage Engine (v10.1)

**Developed by:** Abdulmunem Medhat  
**Role:** AI & NLP Engineer  

## License

The source code and trained model weights in this repository are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Personal, educational, and research use is permitted. Commercial use is not permitted without a separate agreement with the copyright holder.

## Live Demo

The service is deployed and running on Azure App Service. The interactive API docs (Swagger UI) list every endpoint, its request schema and a "Try it out" console, so the accuracy and latency numbers below can be checked against the live API: https://khidmaty-v10-test-2026-f6ehf8b2cyc9hybk.austriaeast-01.azurewebsites.net/docs

## Overview

An end-to-end production NLP and Speech-to-Text microservice built to automate citizen complaint classification, priority scoring, emergency detection, semantic duplicate merging, and Egyptian Arabic voice transcription.

One service, one training script, one config block. It trains on the v4 dataset (2,097 original rows plus 213 colloquial rows), evaluates only on the project's own `Real_Test_Set` and `Out_of_Scope_Test`, and serves category, priority, department, an emergency gate, duplicate detection and a voice route.

## Core Capabilities

- **6-Class Complaint Routing:** Classifies municipal complaints (`Water Leakage`, `Street Lighting`, `Road Damage`, `Garbage Overflow`, `Open Drains`, `Traffic Signals`) with **94%–99.8%** confidence on clear reports and maps each directly to the responsible authority in Arabic.
- **Safety & Emergency Gate:** Deterministic rule-based escalation for life-safety hazards (fire, gas leaks, exposed high-voltage wires) overriding model predictions to `High` priority immediately.
- **Out-of-Scope & Human-in-the-Loop Triage:** Rejects non-service queries and routes low-confidence cases (`< 0.55`) to `needs_manual_review` instead of guessing.
- **Semantic Duplicate Detection:** Detects and merges recurring complaints (`MERGE` / `CREATE_NEW`) across open district tickets to prevent duplicate dispatch.
- **Egyptian Arabic Voice Pipeline:** Integrates `whisper-large-v3-turbo` for colloquial Egyptian Arabic speech transcription + full NLP triage in **~0.4s** total latency.

## Tech Stack

- **Language & Runtime:** Python 3.12, FastAPI, Uvicorn
- **Machine Learning & NLP:** scikit-learn, TF-IDF / Linear & Ensemble Classifiers, Cosine Similarity
- **Speech Recognition:** Whisper (`whisper-large-v3-turbo`)
- **Cloud & CI/CD:** Microsoft Azure App Service (Linux), GitHub Actions

## Repository layout

```
app.py                     FastAPI service: /, /health, /predict, /check-duplicate, /analyze-text, /analyze-voice
config.py                  every setting and threshold in one place
khidmaty/                  normalize, inference, calibration, emergency gate, duplicate detection, env check
artifacts/                 the trained models (joblib) + meta.json with versions and the OOS threshold
data/                      the v4 training dataset (xlsx)
train/                     train_models.py (the trainer), optional_marbert_finetune.py
tests/                     127 tests: API, contracts, rules
reports/                   metrics.json, predictions, CV splits, the v10.1 report PDF
voice/                     voice pipeline module and the notebook
tools/                     notebook and report builders
MESSAGE_AR.txt             Arabic hand-off note for the v10.1 changes
```

## What changed in v10.1

v10.1 is v10 with the four defects found by running the code fixed. No new model, no new feature: the artifacts are unchanged, so `meta.json` still says 10.0.0 and `/health` reports that as `model_version` while the service reports 10.1.0.

| # | v10 | v10.1 |
| --- | --- | --- |
| 1 | `/analyze-text/` had no `district`, so the guard worked on `/check-duplicate/` only; it took `text` and nothing else | optional `district` passed into the new complaint, `complaint_text` accepted as an alias, and the same letter check `/predict` makes |
| 2 | `analyze_voice` was `async` and called blocking `requests.post`, so with `--workers 1` one upload froze the whole server; the content type sent to Groq was hardcoded `audio/ogg` | plain `def`, so FastAPI runs it in its thread pool; it reads the upload with `file.file.read()`; the content type comes from the filename; only the nine formats Groq documents are accepted |
| 3 | the gas gate looked for a negator before the gas word only, so "ماسورة الغاز مش مكسورة" fired | the danger marker is negated the way any other hazard word is |
| 4 | an open complaint with no timestamp or `created_at` was dropped: counted in `skipped_no_time`, never matched | compared at `hours = 0.0`, still counted, and `parent_has_no_time` says when that complaint was the one that matched |

Measured on a real uvicorn with `--workers 1` and a 4 s stand-in for Groq: while a voice upload was in flight, `/predict` took 3.34 s on v10 and 6.5 ms on v10.1.

## What changed in v10

| # | v9 | v10 |
| --- | --- | --- |
| 1 | `SERVICE_TOKEN` was mandatory (`503` without it), `/docs` was off by default, `/` returned 404, `/predict` only read `text` | open by default (`ALLOW_UNAUTHENTICATED=1`), `/docs` on by default, `GET /` returns a status payload, `/predict` accepts `text` or `complaint_text`. The token path is one line away: `ALLOW_UNAUTHENTICATED=0` |
| 2 | `requirements.txt` was the full pip-freeze of the training machine (48 pins, including `pytest`, `pandas`, `openpyxl`, `tomli`) | the serving set only: 26 pins, still the exact versions that pickled `artifacts/`. Training and tests need four more: `pandas openpyxl pytest httpx` |
| 3 | voice was a notebook only | `POST /analyze-voice/` uploads audio, transcribes it through Groq, then runs the same analysis. It needs `GROQ_API_KEY`; with no key it answers 503 with a clear message instead of failing at import. The notebook is unchanged |
| 4 | `direct_danger` read the whole text as one bag of tokens, so "مفيش بلاعة مفتوحة" raised the priority; gas vocabulary had no word for a broken pipe | clause-scoped negation, the same rule the main gate uses; `مكسوره`, `مكسور`, `انكسرت`, `اتكسرت`, `انكسر` added to the gas danger words, so "ماسورة غاز مكسورة" fires and routes to شركة الغاز |
| 5 | two identical complaints from two different districts merged | if the backend sends a district on **both** complaints and the two differ, the pair is not merged. Missing on either side: exactly the v9 behaviour, no error. No GPS, no coordinates |
| + | artifacts trained on Python 3.10, App Service runs 3.12 | retrained on Python 3.12.16, and `requirements.txt` is that environment. `meta.json` records it, `/health` reports both |
| + | `NLP_API_URL` / `VOICE_API_URL` placeholders in `config.py` | removed: nothing in the code ever read them |

## Run it

```bash
pip install -r requirements.txt          # 26 pins, the environment that built artifacts/

# 1) retrain only if you change the data or a version (about 36 s on CPU)
pip install pandas openpyxl              # training-only
python train/train_models.py             # rewrites artifacts/ and reports/

# 2) the service, no token, /docs open
uvicorn app:app --host 0.0.0.0 --port 8000

# 3) optional: the voice route
GROQ_API_KEY=gsk_... uvicorn app:app --host 0.0.0.0 --port 8000

# 4) checks (127, no network, no model download)
pip install pytest httpx
python -m pytest tests -q
```

Azure startup command:

```
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
```

## Azure app settings

| Setting | Value | Why |
| --- | --- | --- |
| `ALLOW_UNAUTHENTICATED` | `1` | the service answers with no token |
| `KHIDMATY_ENABLE_DOCS` | `1` | `/docs` and `/openapi.json` are on (this is the default in v10, so it also works unset) |
| `GROQ_API_KEY` | your Groq key, only if you want `/analyze-voice/` | with no key the route answers 503 and the rest of the service is unaffected |
| `SERVICE_TOKEN` + `ALLOW_UNAUTHENTICATED=0` | only when you want the token back | then every request needs `X-Service-Token` |

## Endpoints

| Route | Body | Returns |
| --- | --- | --- |
| `GET /` | - | service name, status, version, docs state, auth state, voice state, endpoint list |
| `GET /health` | - | real inference, model + sklearn + python versions, the out-of-scope threshold and its source, voice state, latency |
| `POST /predict` | `{"text": "..."}` or `{"complaint_text": "..."}` | category, calibrated confidence, band, margin, priority, department, emergency decision, out-of-scope probability, manual-review flag, thresholds used |
| `POST /check-duplicate/` | `{"new_complaint": {...}, "open_complaints": [...]}` | duplicate decision, the same keys v7 returned, plus `district_blocked`; location keys are always null |
| `POST /analyze-text/` | `{"text": "..."}` or `{"complaint_text": "..."}`, optional `district`, `open_complaints` | both of the above in one call |
| `POST /analyze-voice/` | multipart `file=@clip.ogg` | transcript (raw and corrected), the text, and the same analysis `/predict` returns |

`/predict`, `/check-duplicate`, `/analyze-text` and `/analyze-voice` also work without the trailing slash.
Legacy fields (`district`, `location_text`, `gps`) are accepted everywhere; `/predict` ignores them, and
`/check-duplicate` uses `district` only as the veto described above.

## Measured numbers

From `reports/metrics.json`, produced by `train/train_models.py` on this data, in the environment pinned by
`requirements.txt` (Python 3.12.16, scikit-learn 1.7.2):

| | Result |
| --- | --- |
| Category, 216 held-out rows | 94.91% accuracy, 94.96% macro F1, ECE 0.041 after calibration |
| Priority, 216 held-out rows | 71.30% accuracy, 71.71% macro F1, ECE 0.092 after calibration |
| Emergency gate, the 44-row sheet | 44/44 decided correctly, 26/26 departments right |
| Gate false alarms | 2.8% of training rows (65), 4.2% of test rows (9) |
| Out-of-scope, grouped CV | 65% caught at 0.3% false rejection; 0 of 40 dispatched end to end |
| Review rate, 216 valid rows | 12.96% (28) |
| Duplicates | 216/216 differently-spelled pairs merged, 0/108 false merges |
| Tests | 127 passing |

The models are unchanged from v9, so the numbers are unchanged: retraining on 3.12 reproduced every one of them.

## Limits worth saying out loud

* Every accuracy above is measured on text written in the same style as the training text.
* Priority is capped by its labels: the original 2,097 rows were labelled by quota, not by a rule.
* Duplicate detection has no location signal on purpose. The district guard only stops a merge; it never causes
  one. Two identical-sounding complaints with no district will still merge.
* `/analyze-voice/` needs a Groq key and a network round trip. It is not local Whisper: CPU Whisper takes 6 to 38
  seconds per six-second clip, which does not fit inside a request on a B1 plan.
* A broken gas pipe is routed by address, not by place: if the word ماسورة is in the complaint it goes to
  شركة الغاز even when the pipe is inside a flat. That is the v9 routing rule, unchanged, and it is what the
  Emergency_Test_Set expects (26/26).
* `/analyze-voice/` accepts the formats Groq documents: flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav, webm. An
  `.opus` upload gets a 415 that lists them; WhatsApp's `.ogg` voice note is the supported path, and `.opus` is the
  same Ogg container, so renaming or converting it is enough.
* The voice route is a blocking `def` on purpose. With `--workers 1` it must not be the thing that stops
  `/predict` from answering, so it runs in FastAPI's thread pool. A slow Groq call still occupies one thread.
* The version pins are not advice. Install a different scikit-learn and the service refuses to start on purpose.
  If you must change a pin, retrain in the new environment in the same breath.
* The request-intent review rule is wired but quiet at today's numbers: 0.35 sits above the measured 0.20, so it
  adds no reviews. It is set to stay at 0.35 on purpose.

Full reasoning and the before/after tables are in `reports/khidmaty_v10.1_report.pdf`.
