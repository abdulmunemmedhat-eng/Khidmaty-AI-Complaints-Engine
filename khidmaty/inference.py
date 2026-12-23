"""
One inference path for the whole service: gate -> out-of-scope -> category ->
priority -> department, with an honest confidence band.

Everything the backend needs comes out of `KhidmatyEngine.analyze()`; the API
layer only shapes the response.

Thresholds: the out-of-scope threshold is read from artifacts/meta.json, which
is written by train/train_models.py in the same run that pickles the models.
The value passed from config.py is a fallback for a missing meta.json key only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib

from .duplicate import canonical_category, has_request_intent
from .emergency import analyze as emergency_analyze, direct_danger

MODEL_VERSION = "10.0.0"

# Used only when neither meta.json nor the caller supplies an out-of-scope
# threshold. Kept equal to the last measured value so a half-copied folder still
# behaves like the build it came from.
DEFAULT_OOS_THRESHOLD = 0.20


def confidence_band(prob: float, margin: float) -> str:
    if prob >= 0.80 and margin >= 0.30:
        return "high"
    if prob >= 0.55 and margin >= 0.12:
        return "medium"
    return "low"


class KhidmatyEngine:
    def __init__(self, artifacts_dir: Path, department_by_category: Dict[str, str],
                 review_threshold: float = 0.55, margin_threshold: float = 0.12,
                 oos_threshold: Optional[float] = None, oos_request_threshold: float = 0.35,
                 treat_burning_waste_as_fire: bool = True,
                 electrical_as_emergency: bool = True):
        self.artifacts_dir = Path(artifacts_dir)
        self.department_by_category = department_by_category
        self.review_threshold = review_threshold
        self.margin_threshold = margin_threshold
        self.oos_request_threshold = oos_request_threshold
        self.treat_burning_waste_as_fire = treat_burning_waste_as_fire
        self.electrical_as_emergency = electrical_as_emergency

        self.meta = self._load_meta()
        self.oos_threshold, self.oos_threshold_source = self._resolve_oos_threshold(oos_threshold)

        self.category_bundle = self._load("category_model.joblib")
        self.priority_bundle = self._load("priority_model.joblib")
        self.oos_bundle = self._load("oos_gate.joblib")

    # ------------------------------------------------------------------ load
    def _load(self, name: str) -> Optional[Dict[str, Any]]:
        path = self.artifacts_dir / name
        if not path.exists():
            return None
        return joblib.load(path)

    def _load_meta(self) -> Dict[str, Any]:
        path = self.artifacts_dir / "meta.json"
        if not path.exists():
            return {}
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return meta if isinstance(meta, dict) else {}

    def _resolve_oos_threshold(self, fallback: Optional[float]) -> Tuple[float, str]:
        """meta.json wins; the argument from config.py is a fallback only."""
        meta_value = self.meta.get("oos_threshold")
        try:
            value = float(meta_value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            value = None
        if value is not None and 0.0 <= value <= 1.0:
            return value, "artifacts/meta.json (oos_threshold)"
        if fallback is not None:
            return float(fallback), "config.py (fallback: meta.json has no usable oos_threshold)"
        return DEFAULT_OOS_THRESHOLD, "built-in default (meta.json has no usable oos_threshold)"

    @property
    def loaded(self) -> bool:
        return all(b is not None for b in (self.category_bundle, self.priority_bundle, self.oos_bundle))

    # -------------------------------------------------------------- predict
    def _proba(self, bundle: Dict[str, Any], text: str) -> Dict[str, float]:
        pipeline = bundle["pipeline"]
        classes = list(bundle["classes"])
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba([text])[0]
        else:  # calibrated SVM exposes predict_proba, but keep a safety net
            pred = pipeline.predict([text])[0]
            probs = [1.0 if c == pred else 0.0 for c in classes]
        return {c: float(p) for c, p in zip(classes, probs)}

    def analyze(self, text: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        text = str(text or "").strip()
        out: Dict[str, Any] = {
            "status": "success",
            "model_version": MODEL_VERSION,
            "text_length": len(text),
        }

        gate = emergency_analyze(text, treat_burning_waste_as_fire=self.treat_burning_waste_as_fire)
        if gate.fired and not self.electrical_as_emergency and set(gate.kinds) <= {"electrical"}:
            gate.fired = False
            gate.kinds = []
            gate.department = None
            gate.reason = ""

        out["emergency"] = gate.as_dict()
        out["hazard_evidence"] = direct_danger(text)

        if not self.loaded:
            out.update({
                "status": "degraded",
                "predicted_category": None,
                "predicted_priority": "High" if gate.fired else "Medium",
                "needs_manual_review": True,
                "review_reason": "الموديلات غير محمّلة على السيرفر",
                "review_reasons": ["الموديلات غير محمّلة على السيرفر"],
            })
            return out

        cat_probs = self._proba(self.category_bundle, text)
        ordered = sorted(cat_probs.items(), key=lambda kv: kv[1], reverse=True)
        category, cat_conf = ordered[0]
        margin = cat_conf - ordered[1][1] if len(ordered) > 1 else cat_conf
        band = confidence_band(cat_conf, margin)

        oos_prob = 0.0
        if self.oos_bundle is not None:
            oos_prob = float(self._proba(self.oos_bundle, text).get("out_of_scope", 0.0))

        pri_probs = self._proba(self.priority_bundle, text)
        priority, pri_conf = max(pri_probs.items(), key=lambda kv: kv[1])

        department = self.department_by_category.get(category)
        priority_source = "MODEL"
        review_reasons: List[str] = []

        if gate.fired:
            priority = "High"
            priority_source = "EMERGENCY_GATE"
            department = gate.department
            review_reasons.append("طوارئ: " + ", ".join(gate.kinds))
        elif direct_danger(text) and priority != "High":
            priority = "High"
            priority_source = "HAZARD_RULE"
            review_reasons.append("خطر مباشر في النص")

        # ---------------------------------------------------- review rules
        # Every threshold below is read from this object, so changing it in
        # config.py (or on the engine) changes the decision.
        request_intent = has_request_intent(text)
        if oos_prob >= self.oos_threshold:
            review_reasons.append(f"خارج النطاق باحتمال {oos_prob:.2f}")
        elif request_intent and oos_prob >= self.oos_request_threshold:
            review_reasons.append(
                f"صيغة طلب أو استفسار مع احتمال خارج النطاق {oos_prob:.2f}"
            )
        if cat_conf < self.review_threshold:
            review_reasons.append(
                f"ثقة الفئة {cat_conf:.2f} أقل من عتبة المراجعة {self.review_threshold:.2f}"
            )
        if margin < self.margin_threshold:
            review_reasons.append(f"فرق ضئيل بين أعلى فئتين ({margin:.2f})")

        out.update({
            "predicted_category": category,
            "category_confidence": round(cat_conf, 4),
            "category_confidence_band": band,
            "category_margin": round(margin, 4),
            "category_probabilities": {k: round(v, 4) for k, v in ordered},
            "predicted_priority": priority,
            "priority_confidence": round(pri_conf, 4),
            "priority_probabilities": {k: round(v, 4) for k, v in sorted(pri_probs.items())},
            "priority_source": priority_source,
            "department": department,
            "is_out_of_scope": oos_prob >= self.oos_threshold,
            "out_of_scope_probability": round(oos_prob, 4),
            "request_intent": request_intent,
            "needs_manual_review": bool(review_reasons),
            "review_reasons": review_reasons,
            "review_reason": " | ".join(review_reasons) if review_reasons else None,
            "thresholds": {
                "category_review": self.review_threshold,
                "margin": self.margin_threshold,
                "out_of_scope": self.oos_threshold,
                "out_of_scope_request_intent": self.oos_request_threshold,
                "out_of_scope_source": self.oos_threshold_source,
            },
        })
        out["processing_time_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return out

    def check_duplicate(self, new_complaint: Dict[str, Any], open_complaints: List[Dict[str, Any]],
                        auto_merge_score: float = 0.74, review_score: float = 0.60,
                        district_guard: Optional[bool] = None) -> Dict[str, Any]:
        from .duplicate import check_duplicate as _check

        t0 = time.perf_counter()
        result = _check(new_complaint, open_complaints, auto_merge_score, review_score,
                        district_guard=district_guard)
        result["processing_time_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return result


def normalize_category(value: Optional[str]) -> Optional[str]:
    return canonical_category(value)
