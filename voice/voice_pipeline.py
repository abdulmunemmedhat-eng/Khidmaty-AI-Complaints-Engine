"""
Voice note -> complaint text -> category and priority.

Completed from khidmaty_voice.ipynb. Two changes that matter:
  * no key is ever written in code: the Groq key comes from the environment or
    from getpass, and the API token is sent as X-Service-Token on every call;
  * the result is reported per clip. There is no "100% accuracy" line here,
    because six clips recorded by one person are a smoke test, not a measure.

Use it from the notebook, or directly:

    export GROQ_API_KEY=...
    export SERVICE_TOKEN=...
    export NLP_API_URL=https://your-nlp-app.azurewebsites.net
    python voice/voice_pipeline.py clip1.ogg clip2.ogg
"""
from __future__ import annotations

import mimetypes
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Whisper mishears these the same way every time; the table is fixed before any
# test run, never edited while looking at results.
ASR_CORRECTIONS = [
    (r"\b(مصورة|ماصورة|مسورة|موصورة|مصوره|ماسوره)\b", "ماسورة"),
    (r"\b(مواصير|مصاوير)\b", "مواسير"),
    (r"\b(مية|ميه|مايه|ماية|الميه|المية)\b", "مياه"),
    (r"\b(بلاعه|بلعة|بلعه|بلاعات|بالوعة|بالوعه)\b", "بلاعة"),
    (r"\b(كهربا|كهربه|كهربائيه)\b", "كهرباء"),
    (r"\b(عمود|عامود)\b", "عمود"),
    (r"\b(زباله|الزباله|قمامه)\b", "قمامة"),
    (r"\b(اسفلت|زفلت)\b", "أسفلت"),
    (r"\b(حفره|حفرات)\b", "حفرة"),
    (r"\b(اشاره|إشاره)\b", "إشارة"),
    (r"\b(غربت)\b", "غرقت"),
    (r"\b(مستوح|مصطوح|مستوحة|مصطوحة)\b", "مفتوحة"),
    (r"\b(مترقمة|متركمة)\b", "متراكمة"),
]

# Short on purpose. A long prompt listing all six categories makes Whisper
# invent vocabulary the citizen never said.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

EGYPTIAN_PROMPT = "شكوى مصرية: ماسورة مياه، حفرة أسفلت، سلك كهرباء، عمود نور، زبالة، بلاعة صرف، إشارة مرور."


def decode_audio(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode any mobile format (WhatsApp .ogg/Opus, m4a, mp3) through ffmpeg."""
    cmd = [
        "ffmpeg", "-nostdin", "-threads", "0", "-i", str(path),
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le",
        "-ar", str(sample_rate), "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).flatten().astype(np.float32) / 32768.0


def correct_transcript(text: str) -> str:
    cleaned = re.sub(r"[،,\.؟\?!؛;]+", " ", text or "")
    for pattern, replacement in ASR_CORRECTIONS:
        cleaned = re.sub(pattern, replacement, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def sort_key(path: str | Path) -> tuple:
    """WhatsApp names carry a 12-hour clock: 8.48 AM must sort before 9.00 PM."""
    name = Path(path).name
    match = re.search(r"at\s+(\d+)\.(\d+)\.(\d+)\s*(AM|PM)?", name, re.IGNORECASE)
    if not match:
        return (99, 99, 99, 0)
    hour, minute, second = (int(x) for x in match.groups()[:3])
    meridiem = (match.group(4) or "").upper()
    if meridiem == "PM" and hour != 12:
        hour += 12
    if meridiem == "AM" and hour == 12:
        hour = 0
    return (hour, minute, second, 0)


def transcribe_local(path: str | Path, model_size: str = "small", beam_size: int = 2) -> Dict[str, Any]:
    """faster-whisper on CPU. Fine for a demo, far too slow inside a request."""
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    audio = decode_audio(path)
    started = time.perf_counter()
    segments, _info = model.transcribe(
        audio, language="ar", initial_prompt=EGYPTIAN_PROMPT,
        beam_size=beam_size, vad_filter=True, condition_on_previous_text=False,
    )
    raw = " ".join(seg.text.strip() for seg in segments).strip()
    return {
        "raw_text": raw,
        "fixed_text": correct_transcript(raw),
        "seconds": round(time.perf_counter() - started, 2),
        "audio_seconds": round(len(audio) / 16000, 2),
        "engine": f"faster-whisper-{model_size}",
    }


# Containers that mimetypes types as video but Groq reads as audio. Everything
# else comes from the filename, and an unknown suffix is sent as
# application/octet-stream rather than pretending it is audio/ogg.
_AUDIO_CONTAINER_TYPES = {
    ".mp4": "audio/mp4",
    ".m4a": "audio/mp4",
    ".mpeg": "audio/mpeg",
    ".mpga": "audio/mpeg",
    ".webm": "audio/webm",
    ".wav": "audio/wav",
}


def audio_content_type(path: str | Path) -> str:
    """The content type to send to Groq for this file, from its own filename.

    v10 sent audio/ogg for every upload, so an .mp3 or a .wav reached Groq
    labelled as an Ogg stream.
    """
    suffix = Path(path).suffix.lower()
    if suffix in _AUDIO_CONTAINER_TYPES:
        return _AUDIO_CONTAINER_TYPES[suffix]
    guessed, _encoding = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def transcribe_groq(path: str | Path, api_key: Optional[str] = None,
                    model: str = "whisper-large-v3-turbo",
                    base_url: str = "https://api.groq.com/openai/v1") -> Dict[str, Any]:
    """Hosted transcription: about 0.2 s per clip instead of 38 s on this CPU."""
    import requests

    api_key = api_key or os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY غير موجود. استخدم getpass أو متغير بيئة، ولا تكتبه في الكود.")
    started = time.perf_counter()
    content_type = audio_content_type(path)
    with open(path, "rb") as handle:
        response = requests.post(
            base_url.rstrip("/") + "/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (Path(path).name, handle, content_type)},
            data={"model": model, "language": "ar", "prompt": EGYPTIAN_PROMPT,
                  "response_format": "json", "temperature": 0},
            timeout=120,
        )
    response.raise_for_status()
    raw = str(response.json().get("text", "")).strip()
    return {
        "raw_text": raw,
        "fixed_text": correct_transcript(raw),
        "seconds": round(time.perf_counter() - started, 2),
        "engine": model,
    }


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein WER on normalised Arabic words."""
    def words(text: str) -> List[str]:
        text = re.sub(r"[،,\.؟\?!؛;\u0640]", " ", text or "")
        text = re.sub(r"[إأآا]", "ا", text).replace("ة", "ه").replace("ى", "ي")
        return re.sub(r"\s+", " ", text).strip().split()

    ref, hyp = words(reference), words(hypothesis)
    if not ref:
        return 0.0
    d = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        d[i][0] = i
    for j in range(len(hyp) + 1):
        d[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return round(d[len(ref)][len(hyp)] / len(ref), 4)


def analyze_text(text: str, api_url: Optional[str] = None,
                 token: Optional[str] = None) -> Dict[str, Any]:
    """Send the transcript to the service. The token header is not optional."""
    import requests

    api_url = (api_url or os.environ.get("NLP_API_URL", "")).rstrip("/")
    token = token or os.environ.get("SERVICE_TOKEN", "").strip()
    if not api_url:
        raise RuntimeError("NLP_API_URL غير مضبوط")
    headers = {"X-Service-Token": token} if token else {}
    response = requests.post(f"{api_url}/predict", json={"text": text},
                             headers=headers, timeout=30)
    response.raise_for_status()
    return response.json()


def process_voice_note(path: str | Path, engine: str = "groq",
                       api_key: Optional[str] = None, model: Optional[str] = None,
                       model_size: Optional[str] = None, beam_size: int = 2,
                       api_url: Optional[str] = None, token: Optional[str] = None,
                       base_url: Optional[str] = None) -> Dict[str, Any]:
    """One voice note in, one routed complaint out.

    Every argument is named and forwarded to the function that accepts it. In v8
    this took **kwargs and handed all of them to transcribe_groq, which accepts
    only (path, api_key, model): any caller that passed api_url or token got
    TypeError: transcribe_groq() got an unexpected keyword argument 'api_url'
    before a single word was transcribed.
    """
    if engine == "groq":
        transcript = transcribe_groq(path, api_key=api_key,
                                     model=model or "whisper-large-v3-turbo",
                                     base_url=base_url or GROQ_BASE_URL)
    elif engine == "local":
        transcript = transcribe_local(path, model_size=model_size or "small",
                                      beam_size=beam_size)
    else:
        raise ValueError(f"engine غير معروف: {engine!r} (المسموح: 'groq' أو 'local')")
    try:
        decision = analyze_text(transcript["fixed_text"], api_url=api_url, token=token)
    except Exception as exc:  # keep the transcript even when the API is down
        decision = {"error": str(exc)}
    return {"file": Path(path).name, **transcript, "decision": decision}


if __name__ == "__main__":
    import json
    import sys

    for audio_file in sys.argv[1:]:
        print(json.dumps(process_voice_note(audio_file), ensure_ascii=False, indent=2))
