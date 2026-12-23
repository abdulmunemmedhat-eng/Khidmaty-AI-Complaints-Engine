"""Build voice/khidmaty_voice_final.ipynb.

Run:  python tools/build_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Khidmaty voice notes - final notebook

A WhatsApp voice note becomes a routed complaint: audio -> text -> category, priority and department.

This notebook is the whole voice path. It is **not** part of the web service, and that is a decision, not an omission: Whisper on the App Service CPU takes 9 to 38 seconds per six-second clip, which is longer than the request is allowed to live. The service takes text; this notebook turns voice into text and calls it.

What changed from your earlier notebook:

* no key is written in any cell - the Groq key and the service token are typed at run time and never saved;
* every call to the service sends the `X-Service-Token` header, so turning the token on cannot break this path;
* the results are reported **per clip**. There is no "6 out of 6, 100% accuracy" line, because six clips recorded by one person is a smoke test, not a measurement (section at the end explains what a real one needs).
"""),
    code("""
# 1) Dependencies. ffmpeg must exist on the machine: it decodes WhatsApp .ogg/Opus.
!pip install -q faster-whisper requests
!ffmpeg -version | head -1
"""),
    code("""
# 2) Configuration. Nothing secret is stored in this file.
import os
from getpass import getpass

# EDIT ME: the address of your service (no trailing slash).
NLP_API_URL = "https://REPLACE-ME-nlp-app.azurewebsites.net"

# Typed at run time, kept only in this session's memory.
SERVICE_TOKEN = getpass("Service token (X-Service-Token): ").strip()
GROQ_API_KEY = getpass("Groq API key (leave empty to use local Whisper): ").strip()

os.environ["SERVICE_TOKEN"] = SERVICE_TOKEN
if GROQ_API_KEY:
    os.environ["GROQ_API_KEY"] = GROQ_API_KEY
os.environ["NLP_API_URL"] = NLP_API_URL

AUDIO_GLOB_DIR = "/content"          # where Colab puts uploaded files
print("ready")
"""),
    code("""
# 3) The pipeline itself lives in voice/voice_pipeline.py, so the notebook and any
#    script use exactly the same code. Upload that file next to the audio, or clone
#    the repository into /content.
import sys, glob, os
sys.path.insert(0, "/content")
from voice_pipeline import (decode_audio, correct_transcript, sort_key, word_error_rate,
                            transcribe_local, transcribe_groq, analyze_text)

audio_files = []
for ext in ("*.ogg", "*.opus", "*.mp3", "*.wav", "*.m4a", "*.aac"):
    audio_files.extend(glob.glob(os.path.join(AUDIO_GLOB_DIR, ext)))
audio_files = sorted(audio_files, key=sort_key)   # AM/PM aware, unlike the old sort
print(f"{len(audio_files)} clips")
for f in audio_files:
    print("  ", os.path.basename(f))
"""),
    md("""
## 4) Local transcription, per clip

Local Whisper is here for comparison only. It runs on CPU, so it is slow; the service never does this.
"""),
    code("""
import pandas as pd
pd.set_option("display.max_colwidth", None)

local_rows = []
for path in audio_files:
    result = transcribe_local(path, model_size="small", beam_size=2)
    local_rows.append({"clip": os.path.basename(path), **result})
    print(f"{result['audio_seconds']:5.2f}s audio -> {result['seconds']:5.2f}s "
          f"| {result['fixed_text'][:70]}")

local_df = pd.DataFrame(local_rows)
local_df[["clip", "audio_seconds", "seconds", "raw_text", "fixed_text"]]
"""),
    md("""
## 5) Groq transcription, per clip

Same audio, hosted model. Compare the two columns yourself instead of trusting an average over six clips.
"""),
    code("""
groq_rows = []
for path in audio_files:
    try:
        result = transcribe_groq(path)
        groq_rows.append({"clip": os.path.basename(path), **result})
    except Exception as exc:               # one network hiccup must not end the batch
        groq_rows.append({"clip": os.path.basename(path), "raw_text": "", "fixed_text": "",
                          "seconds": None, "engine": f"error: {exc}"})

groq_df = pd.DataFrame(groq_rows)
comparison = local_df[["clip", "seconds", "fixed_text"]].rename(
    columns={"seconds": "local_seconds", "fixed_text": "local_text"}).merge(
    groq_df[["clip", "seconds", "fixed_text"]].rename(
        columns={"seconds": "groq_seconds", "fixed_text": "groq_text"}), on="clip", how="outer")
comparison
"""),
    md("""
## 6) Send each transcript to the service

The token header is sent on every call. Without it a secured service answers 401, which is exactly how the old notebook would have broken the night before the demo.
"""),
    code("""
routed = []
for row in groq_df.itertuples():
    if not row.fixed_text:
        continue
    try:
        decision = analyze_text(row.fixed_text)
    except Exception as exc:
        routed.append({"clip": row.clip, "error": str(exc)})
        continue
    emergency = decision.get("emergency") or {}
    routed.append({
        "clip": row.clip,
        "transcript": row.fixed_text,
        "category": decision.get("predicted_category"),
        "confidence": decision.get("category_confidence"),
        "band": decision.get("category_confidence_band"),
        "priority": decision.get("predicted_priority"),
        "department": decision.get("department"),
        "emergency": emergency.get("fired"),
        "review": decision.get("needs_manual_review"),
    })

routed_df = pd.DataFrame(routed)
routed_df
"""),
    md("""
## 7) If you have reference sentences, score them - per clip

Type the words that were actually spoken, before you look at the transcripts. A reference you edit after reading the output measures your editing, not the model.
"""),
    code("""
# Fill this in BEFORE running the batch above, from the audio only.
REFERENCES = {
    # "WhatsApp Audio 2026-12-08 at 9.41.20 PM.ogg": "في ماسورة مياه انفجرت وغرقت المكان",
}

if REFERENCES:
    scores = []
    for row in routed_df.itertuples():
        reference = REFERENCES.get(row.clip)
        if not reference:
            continue
        scores.append({
            "clip": row.clip,
            "wer": word_error_rate(reference, row.transcript),
            "category_correct": None,   # fill from your own label if you have one
        })
    scores_df = pd.DataFrame(scores)
    print(f"clips scored: {len(scores_df)}")
    display(scores_df)
    print("Report this per clip. An average over a handful of clips hides the one that failed.")
else:
    print("No references yet. That is the honest state: the transcripts are a smoke test.")
"""),
    md("""
## 8) What a real voice benchmark needs

Six clips, one speaker, sentences that repeat the six category definitions, and a correction table written after reading those same six transcripts: that is a smoke test, and it is worth saying so out loud in the defence rather than quoting "100%".

To get a number you can defend:

1. **30 clips, at least 3 speakers**, recorded on different phones, half of them by someone who was never told the six categories.
2. **Freeze the correction table** before the test run. If you change it after seeing a transcript, you are measuring the table.
3. **Write the reference from the audio, before running the model.**
4. Report **per clip**, plus the count of clips where the category changed after transcription. That last number is the one that matters for this project: a perfect transcript with the wrong category is still a wrong dispatch.
5. Keep the prompt short. A long prompt that lists all six categories makes Whisper invent vocabulary the citizen never said.
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "colab": {"provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = ROOT / "voice" / "khidmaty_voice_final.ipynb"
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out} with {len(cells)} cells")
