# Khidmaty AI — Smart Municipal Complaints & Voice Triage Engine (v10.1)

**Developed by:** Abdulmunem Medhat  
**Role:** AI & NLP Engineer  

## Live Demo
The service is deployed and running on Azure App Service. The interactive API docs (Swagger UI) list every endpoint, its request schema and a "Try it out" console, so the accuracy and latency numbers below can be checked against the live API: https://khidmaty-v10-test-2026-f6ehf8b2cyc9hybk.austriaeast-01.azurewebsites.net/docs

## Overview
An end-to-end production NLP and Speech-to-Text microservice built to automate citizen complaint classification, priority scoring, emergency detection, semantic duplicate merging, and Egyptian Arabic voice transcription.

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
