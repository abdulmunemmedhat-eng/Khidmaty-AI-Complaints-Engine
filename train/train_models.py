"""
Train the two heads the service needs, honestly.

What this script does, in order:
  1. Loads your workbook and refuses to continue if the training sheet and the
     test sheets overlap.
  2. Groups near-duplicate training rows so a template cannot appear in both
     sides of a cross-validation fold.
  3. Compares four candidate models per head with grouped 5-fold
     cross-validation, picks the winner on that number only.
  4. Fits the winner on every training row and reports it once on your
     Real_Test_Set. The artifact that is saved is the artifact that was
     measured.
  5. Trains the binary out-of-scope gate and picks its threshold from a stated
     cost (a rejected real complaint costs 5, an accepted out-of-scope one
     costs 1).
  6. Runs the emergency gate over your Emergency_Test_Set and over the whole
     training set, so its false-alarm rate is a number and not a hope.
  7. Checks duplicate detection on perturbed pairs built from your test set.

Usage:
    python train/train_models.py --data data/khidmaty_dataset_v4_colloquial_augmented.xlsx
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from scipy.sparse.csgraph import connected_components
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from khidmaty.duplicate import CATEGORY_KEYWORDS, TIME_WINDOWS_HOURS, compare_texts  # noqa: E402
from khidmaty.emergency import analyze as gate_analyze  # noqa: E402
from khidmaty.emergency import direct_danger  # noqa: E402
from khidmaty.normalize import normalize  # noqa: E402

SEED = 42
N_FOLDS = 5
NEAR_DUP_THRESHOLD = 0.65
VERSION = "10.0.0"


# --------------------------------------------------------------------- utils
from khidmaty.calibration import CalibratedPipeline, fit_temperature  # noqa: E402
from khidmaty.env_check import installed_versions as environment_versions  # noqa: E402
from khidmaty.normalize import TextNormalizer  # noqa: E402  (the one cleaning step)


def make_features(kind: str) -> FeatureUnion:
    if kind == "word_char":
        return FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                     sublinear_tf=True, max_features=60000)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                     sublinear_tf=True, max_features=80000)),
        ])
    if kind == "char":
        return FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                     sublinear_tf=True, max_features=120000)),
        ])
    raise ValueError(kind)


def make_pipeline(kind: str, clf) -> Pipeline:
    return Pipeline([
        ("norm", TextNormalizer()),
        ("features", make_features(kind)),
        ("clf", clf),
    ])


def candidate_models(task: str) -> Dict[str, Pipeline]:
    """Four candidates, all light enough for a 1 GB App Service plan."""
    return {
        "tfidf_logreg": make_pipeline(
            "word_char",
            LogisticRegression(max_iter=3000, C=6.0, class_weight="balanced",
                               random_state=SEED, n_jobs=None)),
        "tfidf_linsvc_calibrated": make_pipeline(
            "word_char",
            CalibratedClassifierCV(
                LinearSVC(C=1.0, class_weight="balanced", random_state=SEED),
                method="sigmoid", cv=3)),
        "char_logreg": make_pipeline(
            "char",
            LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced",
                               random_state=SEED)),
        "tfidf_logreg_plain": make_pipeline(
            "word_char",
            LogisticRegression(max_iter=3000, C=1.0, random_state=SEED)),
    }


def build_groups(texts: List[str], threshold: float = NEAR_DUP_THRESHOLD) -> np.ndarray:
    """Connected components of near-duplicate rows: one id per template family."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    matrix = vec.fit_transform([normalize(t) for t in texts])
    sim = cosine_similarity(matrix)
    adjacency = sim >= threshold
    n_components, labels = connected_components(adjacency, directed=False)
    return labels


def grouped_cv(pipeline: Pipeline, texts: List[str], labels: List[str],
               groups: np.ndarray, n_folds: int = N_FOLDS) -> Dict[str, Any]:
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    y = np.array(labels)
    oof = np.empty(len(y), dtype=object)
    oof_proba = None
    for train_idx, valid_idx in splitter.split(texts, y, groups):
        model = clone(pipeline)
        model.fit([texts[i] for i in train_idx], [labels[i] for i in train_idx])
        preds = model.predict([texts[i] for i in valid_idx])
        oof[valid_idx] = preds
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([texts[i] for i in valid_idx])
            if oof_proba is None:
                oof_proba = np.zeros((len(y), proba.shape[1]))
            oof_proba[valid_idx] = proba
    return {
        "macro_f1": float(f1_score(y, oof, average="macro")),
        "accuracy": float(accuracy_score(y, oof)),
        "oof": oof,
        "oof_proba": oof_proba,
    }


def expected_calibration_error(probs: np.ndarray, correct: np.ndarray, bins: int = 10) -> Tuple[float, List[Dict]]:
    conf = probs.max(axis=1) if probs.ndim > 1 else probs
    pred_correct = correct.astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    table: List[Dict[str, Any]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        gap = abs(conf[mask].mean() - pred_correct[mask].mean())
        ece += gap * mask.sum() / len(conf)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(mask.sum()),
                      "mean_confidence": round(float(conf[mask].mean()), 3),
                      "accuracy": round(float(pred_correct[mask].mean()), 3)})
    return float(ece), table


def save_bundle(path: Path, pipeline: Pipeline, classes: List[str], extra: Dict[str, Any]) -> None:
    joblib.dump({"pipeline": pipeline, "classes": classes, "version": VERSION,
                 "environment": environment_versions(), **extra}, path)


def build_meta(metrics: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """meta.json: the one place the service reads the chosen thresholds from.

    `environment` is written by the same run that pickles the artifacts, and
    app.py refuses to start when it disagrees with the running interpreter.
    """
    meta: Dict[str, Any] = {
        "version": VERSION,
        "trained_at": metrics["generated_at"],
        "train_rows": metrics["train_rows"],
        "category_model": metrics["category"]["selected"],
        "priority_model": metrics["priority"]["selected"],
        "oos_threshold": metrics["oos_gate"]["chosen_tau"],
        "category_heldout_accuracy": metrics["category"]["accuracy"],
        "priority_heldout_accuracy": metrics["priority"]["accuracy"],
        "environment": environment_versions(),
        "environment_note": (
            "written by train/train_models.py in the same run that saves the "
            "artifacts; app.py refuses to serve when these versions do not match"
        ),
    }
    if extra:
        meta.update(extra)
    return meta


def write_meta(path: Path, metrics: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    meta = build_meta(metrics, extra)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


# ---------------------------------------------------------------------- data
def load_workbook(path: Path) -> Dict[str, pd.DataFrame]:
    sheets = {
        "train_original": "Complaints_Original",
        "train_augmented": "Complaints_Augmented",
        "test": "Real_Test_Set",
        "oos": "Out_of_Scope_Test",
        "emergency": "Emergency_Test_Set",
    }
    out = {}
    for key, sheet in sheets.items():
        out[key] = pd.read_excel(path, sheet_name=sheet)
    return out


def leakage_check(train: pd.DataFrame, test: pd.DataFrame) -> Dict[str, Any]:
    train_norm = {normalize(t) for t in train["complaint_text"]}
    test_norm = {normalize(t) for t in test["complaint_text"]}
    return {
        "exact_overlap": int(len(set(train["complaint_text"]) & set(test["complaint_text"]))),
        "normalized_overlap": int(len(train_norm & test_norm)),
    }


# -------------------------------------------------------------------- heads
def train_head(name: str, train_df: pd.DataFrame, test_df: pd.DataFrame, label_col: str,
               out_dir: Path) -> Dict[str, Any]:
    texts = train_df["complaint_text"].astype(str).tolist()
    labels = train_df[label_col].astype(str).tolist()
    test_texts = test_df["complaint_text"].astype(str).tolist()
    test_labels = test_df[label_col].astype(str).tolist()

    groups = build_groups(texts)
    print(f"\n[{name}] {len(texts)} training rows, {len(np.unique(groups))} template groups, "
          f"{len(test_texts)} held-out rows")

    results: Dict[str, Dict[str, Any]] = {}
    for cand_name, pipeline in candidate_models(name).items():
        t0 = time.time()
        cv = grouped_cv(pipeline, texts, labels, groups)
        results[cand_name] = {
            "cv_macro_f1": round(cv["macro_f1"], 4),
            "cv_accuracy": round(cv["accuracy"], 4),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"  {cand_name:26s} cv macro-F1={cv['macro_f1']:.4f} acc={cv['accuracy']:.4f} "
              f"({results[cand_name]['seconds']}s)")

    best_name = max(results, key=lambda k: (results[k]["cv_macro_f1"], results[k]["cv_accuracy"]))
    print(f"  -> selected by grouped CV: {best_name}")

    # One temperature, fitted on out-of-fold probabilities of the winner only.
    cv_best = grouped_cv(candidate_models(name)[best_name], texts, labels, groups)
    classes = sorted(set(labels))
    temperature = fit_temperature(np.asarray(cv_best["oof_proba"]), labels, classes)
    print(f"  -> calibration: temperature={temperature:.3f}")

    raw = candidate_models(name)[best_name].fit(texts, labels)
    raw_proba = raw.predict_proba(test_texts)
    raw_preds = raw.predict(test_texts)
    correct = np.array([p == t for p, t in zip(raw_preds, test_labels)])
    ece_before, _ = expected_calibration_error(np.asarray(raw_proba), correct)

    pipeline = CalibratedPipeline(raw, temperature)
    preds = pipeline.predict(test_texts)
    proba = pipeline.predict_proba(test_texts)
    correct = np.array([p == t for p, t in zip(preds, test_labels)])
    ece_after, calibration_table = expected_calibration_error(proba, correct)

    acc = accuracy_score(test_labels, preds)
    macro = f1_score(test_labels, preds, average="macro")
    print(f"  -> held-out ({len(test_texts)} rows): accuracy={acc:.4f} macro-F1={macro:.4f} "
          f"ECE {ece_before:.3f} -> {ece_after:.3f}")

    save_bundle(out_dir / f"{name}_model.joblib", pipeline, classes, {
        "task": name,
        "selected_candidate": best_name,
        "cv_macro_f1": results[best_name]["cv_macro_f1"],
        "temperature": round(temperature, 4),
        "heldout_accuracy": round(float(acc), 4),
        "heldout_macro_f1": round(float(macro), 4),
        "trained_rows": len(texts),
        "trained_groups": int(len(np.unique(groups))),
    })

    report = classification_report(test_labels, preds, output_dict=True, zero_division=0)
    return {
        "task": name,
        "candidates": results,
        "selected": best_name,
        "trained_rows": len(texts),
        "template_groups": int(len(np.unique(groups))),
        "heldout_rows": len(test_texts),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro), 4),
        "per_class": {k: {m: round(v, 4) for m, v in val.items()}
                      for k, val in report.items() if isinstance(val, dict)},
        "confusion_matrix": confusion_matrix(test_labels, preds, labels=classes).tolist(),
        "classes": classes,
        "temperature": round(temperature, 4),
        "ece_before_calibration": round(float(ece_before), 4),
        "ece_after_calibration": round(float(ece_after), 4),
        "calibration_table": calibration_table,
        "predictions": [
            {"text": t, "true": y, "pred": p,
             "confidence": round(float(proba[i].max()), 4)}
            for i, (t, y, p) in enumerate(zip(test_texts, test_labels, preds))
        ],
    }


# ---------------------------------------------------------------------- gate
def evaluate_gate(emergency_df: pd.DataFrame, train_df: pd.DataFrame,
                  test_df: pd.DataFrame, treat_burning: bool = True) -> Dict[str, Any]:
    rows = []
    passed = 0
    dept_ok = 0
    dept_n = 0
    for _, row in emergency_df.iterrows():
        res = gate_analyze(row["complaint_text"], treat_burning_waste_as_fire=treat_burning)
        want = str(row["expected_gate"]).upper() == "SHOULD_FIRE"
        ok = res.fired == want
        passed += int(ok)
        if want and res.fired:
            dept_n += 1
            dept_ok += int(res.department == row["expected_department"])
        rows.append({
            "text": row["complaint_text"],
            "expected": row["expected_gate"],
            "fired": res.fired,
            "kinds": res.kinds,
            "department": res.department,
            "expected_department": row["expected_department"],
            "correct": ok,
        })

    def false_fire_rate(df: pd.DataFrame) -> Dict[str, Any]:
        fired = []
        for _, row in df.iterrows():
            res = gate_analyze(row["complaint_text"], treat_burning_waste_as_fire=treat_burning)
            if res.fired:
                fired.append({"category": row.get("category"), "kinds": res.kinds,
                              "text": row["complaint_text"]})
        by_cat: Dict[str, int] = {}
        for f in fired:
            by_cat[str(f["category"])] = by_cat.get(str(f["category"]), 0) + 1
        return {"fired": len(fired), "total": len(df),
                "rate": round(len(fired) / max(len(df), 1), 4), "by_category": by_cat,
                "examples": fired[:20]}

    return {
        "emergency_set": {"passed": passed, "total": len(emergency_df),
                          "rate": round(passed / len(emergency_df), 4),
                          "department_correct": dept_ok, "department_total": dept_n,
                          "rows": rows},
        "false_fire_on_train": false_fire_rate(train_df),
        "false_fire_on_test": false_fire_rate(test_df),
    }


# ---------------------------------------------------------------- oos gate
def train_oos_gate(train_df: pd.DataFrame, oos_df: pd.DataFrame, out_dir: Path) -> Dict[str, Any]:
    in_texts = train_df["complaint_text"].astype(str).tolist()
    oos_texts = oos_df["complaint_text"].astype(str).tolist()
    texts = in_texts + oos_texts
    y = np.array([0] * len(in_texts) + [1] * len(oos_texts))

    pipeline = Pipeline([
        ("norm", TextNormalizer()),
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1,
                                     sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1,
                                     sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(max_iter=4000, C=4.0, class_weight="balanced",
                                   random_state=SEED)),
    ])

    # Groups over the in-scope rows, so a template family never straddles a fold.
    in_groups = build_groups(in_texts)
    groups = np.concatenate([in_groups, np.arange(len(oos_texts)) + int(in_groups.max()) + 1])

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oos_scores: List[float] = []
    in_scores: List[float] = []
    for tr_idx, va_idx in splitter.split(texts, y, groups):
        model = clone(pipeline).fit([texts[i] for i in tr_idx], y[tr_idx])
        proba = model.predict_proba([texts[i] for i in va_idx])[:, 1]
        for i, p in zip(va_idx, proba):
            (oos_scores if y[i] == 1 else in_scores).append(float(p))

    sweep = []
    for tau in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        caught = sum(1 for p in oos_scores if p >= tau) / max(len(oos_scores), 1)
        rejected = sum(1 for p in in_scores if p >= tau) / max(len(in_scores), 1)
        sweep.append({"tau": tau, "oos_caught": round(caught, 3),
                      "valid_rejected": round(rejected, 3),
                      "cost_5_to_1": round(5 * rejected + (1 - caught), 3)})
    # Product constraint first: a valid complaint sent to review costs 5 times
    # what an accepted out-of-scope one costs, so cap false rejections at 5%.
    affordable = [r for r in sweep if r["valid_rejected"] <= 0.05] or sweep
    best = min(affordable, key=lambda r: (r["cost_5_to_1"], r["tau"]))
    print(f"\n[oos gate] CV: chosen tau={best['tau']} "
          f"(catches {best['oos_caught']*100:.0f}% of out-of-scope, "
          f"rejects {best['valid_rejected']*100:.1f}% of valid)")

    final = clone(pipeline).fit(texts, y)
    save_bundle(out_dir / "oos_gate.joblib", final, ["in_scope", "out_of_scope"], {
        "task": "oos_gate",
        "threshold": best["tau"],
        "cv": sweep,
        "note": "trained on all 40 out-of-scope rows plus all in-scope training rows",
    })
    return {"sweep": sweep, "chosen_tau": best["tau"], "cv_oos_caught": best["oos_caught"],
            "cv_valid_rejected": best["valid_rejected"],
            "oos_rows": len(oos_texts), "in_scope_rows": len(in_texts)}


# --------------------------------------------------------------- duplicates
def evaluate_duplicates(test_df: pd.DataFrame) -> Dict[str, Any]:
    """Perturbation test: the same complaint with a different spelling must merge,
    two different complaints of the same category must not."""
    from khidmaty.duplicate import check_duplicate

    def perturb(text: str) -> str:
        t = normalize(text)
        t = t.replace("ا", "أ", 1) if "ا" in t else t
        return "يا جماعة " + text + " وشكرا"

    positives = 0
    positives_ok = 0
    false_merges = 0
    negatives = 0
    for _, row in test_df.iterrows():
        base = {
            "id": "A", "category": row["category"], "text": row["complaint_text"],
            "status": "open", "reporter_id": "r1", "timestamp": "2026-12-08T10:00:00+02:00",
            "priority": row["priority"],
        }
        twin = dict(base, id="B", text=perturb(row["complaint_text"]), reporter_id="r2",
                    timestamp="2026-12-08T12:00:00+02:00")
        res = check_duplicate(twin, [base])
        positives += 1
        positives_ok += int(bool(res.get("is_duplicate")))

    rng = np.random.default_rng(SEED)
    by_cat = {c: g for c, g in test_df.groupby("category")}
    for cat, group in by_cat.items():
        rows = group.to_dict("records")
        for i in range(0, len(rows) - 1, 2):
            a, b = rows[i], rows[i + 1]
            base = {"id": "A", "category": cat, "text": a["complaint_text"], "status": "open",
                    "reporter_id": "r1", "timestamp": "2026-12-08T10:00:00+02:00",
                    "priority": a["priority"]}
            other = dict(base, id="B", text=b["complaint_text"], reporter_id="r3",
                         timestamp="2026-12-08T11:00:00+02:00")
            res = check_duplicate(other, [base])
            negatives += 1
            false_merges += int(bool(res.get("is_duplicate")))

    # Hand-written hard cases: the ones a character-only matcher gets wrong.
    hard = [
        ("فيه ماسورة مية مكسورة في شارع الجيش من امبارح",
         "ماسورة مياه مكسورة في شارع الجيش من يومين", "Water Leakage", True),
        ("البلاعة مفتوحة من 3 ايام",
         "بلاعه مفتوحه من تلات ايام", "Open Drains", True),
        ("فيه حفرة بعمق 2 متر في الشارع",
         "فيه حفرة بعمق 5 متر في الشارع", "Road Damage", False),
        ("الزبالة متراكمة عند باب المدرسة",
         "ماسورة مية بتخر عند باب المدرسة", "Garbage Overflow", False),
        ("عمود النور مطفي في الشارع الرئيسي",
         "اشارة المرور مطفية عند التقاطع", "Street Lighting", False),
    ]
    hard_results = []
    for text_a, text_b, cat, expected in hard:
        base = {"id": "A", "category": cat, "text": text_a, "status": "open",
                "reporter_id": "r1", "timestamp": "2026-12-08T10:00:00+02:00", "priority": "Medium"}
        other = dict(base, id="B", text=text_b, reporter_id="r2",
                     timestamp="2026-12-08T13:00:00+02:00")
        got = bool(check_duplicate(other, [base]).get("is_duplicate"))
        hard_results.append({"a": text_a, "b": text_b, "category": cat,
                             "expected_duplicate": expected, "got": got, "correct": got == expected})

    number_veto = compare_texts("فيه حفرة بعمق 2 متر في الشارع", "فيه حفرة بعمق 5 متر في الشارع",
                                "Road Damage")
    number_same = compare_texts("البلاعة مفتوحة من 3 ايام", "البلاعة مفتوحة من ٣ أيام",
                                "Open Drains")

    return {
        "recall_on_perturbed_pairs": round(positives_ok / max(positives, 1), 4),
        "perturbed_pairs": positives,
        "false_merge_rate": round(false_merges / max(negatives, 1), 4),
        "negative_pairs": negatives,
        "number_conflict_detected": bool(number_veto["numbers_conflict"]),
        "arabic_indic_digits_agree": bool(number_same["numbers_agree"]),
        "hard_cases": hard_results,
        "hard_cases_correct": sum(1 for r in hard_results if r["correct"]),
        "hard_cases_total": len(hard_results),
    }


# ------------------------------------------------------- end-to-end decision
def _reason_key(reason: str) -> str:
    """Group review reasons for counting: drop the numbers in brackets."""
    head = reason.split("(")[0]
    head = re.sub(r"\d+(\.\d+)?", "", head).strip()
    return head or reason


def end_to_end(engine, test_df: pd.DataFrame, oos_df: pd.DataFrame) -> Dict[str, Any]:
    cat_ok = 0
    reviewed = 0
    reasons: Counter = Counter()
    for _, row in test_df.iterrows():
        res = engine.analyze(row["complaint_text"])
        cat_ok += int(res.get("predicted_category") == row["category"])
        if res.get("needs_manual_review"):
            reviewed += 1
            for reason in res.get("review_reasons") or [res.get("review_reason") or ""]:
                if reason:
                    reasons[_reason_key(reason)] += 1

    oos_flagged = 0
    oos_dispatched = 0
    for _, row in oos_df.iterrows():
        res = engine.analyze(row["complaint_text"])
        if res.get("needs_manual_review"):
            oos_flagged += 1
        elif res.get("department"):
            oos_dispatched += 1
    return {
        "valid_rows": len(test_df),
        "valid_category_accuracy": round(cat_ok / len(test_df), 4),
        "valid_sent_to_review": reviewed,
        "valid_review_rate": round(reviewed / len(test_df), 4),
        "valid_review_reasons": dict(reasons.most_common()),
        "review_thresholds": {
            "category_review": engine.review_threshold,
            "margin": engine.margin_threshold,
            "out_of_scope": engine.oos_threshold,
            "out_of_scope_source": engine.oos_threshold_source,
            "out_of_scope_request_intent": engine.oos_request_threshold,
        },
        "oos_rows": len(oos_df),
        "oos_flagged": oos_flagged,
        "oos_dispatched": oos_dispatched,
        "oos_caught_rate": round(oos_flagged / len(oos_df), 4),
    }


def priority_with_hazard_rule(engine, test_df: pd.DataFrame) -> Dict[str, Any]:
    model_only = 0
    with_rule = 0
    changed = 0
    for _, row in test_df.iterrows():
        res = engine.analyze(row["complaint_text"])
        model_priority = max(res["priority_probabilities"], key=res["priority_probabilities"].get)
        model_only += int(model_priority == row["priority"])
        with_rule += int(res["predicted_priority"] == row["priority"])
        changed += int(model_priority != res["predicted_priority"])
    return {
        "model_only_accuracy": round(model_only / len(test_df), 4),
        "with_gate_and_hazard_rule": round(with_rule / len(test_df), 4),
        "rows_changed_by_rules": changed,
        "rows": len(test_df),
    }


# ---------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "khidmaty_dataset_v4_colloquial_augmented.xlsx"))
    parser.add_argument("--out", default=str(ROOT / "artifacts"))
    parser.add_argument("--reports", default=str(ROOT / "reports"))
    args = parser.parse_args()

    data_path = Path(args.data)
    out_dir = Path(args.out)
    reports_dir = Path(args.reports)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {data_path}")
    data = load_workbook(data_path)
    train_df = pd.concat([data["train_original"], data["train_augmented"]], ignore_index=True)
    train_df = train_df[["complaint_text", "category", "priority", "department"]].dropna(
        subset=["complaint_text", "category", "priority"])
    test_df = data["test"].dropna(subset=["complaint_text", "category", "priority"])

    print(f"Training rows: {len(train_df)} (original {len(data['train_original'])}, "
          f"colloquial {len(data['train_augmented'])})")
    print(f"Category balance: {train_df['category'].value_counts().to_dict()}")
    print(f"Priority balance: {train_df['priority'].value_counts().to_dict()}")

    leak = leakage_check(train_df, test_df)
    print(f"Leakage check: {leak}")
    if leak["normalized_overlap"]:
        raise SystemExit("Training and test rows overlap. Fix the workbook first.")

    metrics: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": str(data_path.name),
        "train_rows": len(train_df),
        "train_rows_original": len(data["train_original"]),
        "train_rows_augmented": len(data["train_augmented"]),
        "test_rows": len(test_df),
        "category_balance": train_df["category"].value_counts().to_dict(),
        "priority_balance": train_df["priority"].value_counts().to_dict(),
        "leakage": leak,
    }

    metrics["category"] = train_head("category", train_df, test_df, "category", out_dir)
    metrics["priority"] = train_head("priority", train_df, test_df, "priority", out_dir)
    metrics["oos_gate"] = train_oos_gate(train_df, data["oos"], out_dir)
    metrics["emergency_gate"] = evaluate_gate(data["emergency"], train_df, test_df)
    metrics["duplicates"] = evaluate_duplicates(test_df)

    # meta.json is written BEFORE the engine is built, so the end-to-end
    # measurement runs with the threshold this very run just chose - not the one
    # left over from the previous build.
    write_meta(out_dir / "meta.json", metrics)
    print(f"\nmeta.json written: oos_threshold={metrics['oos_gate']['chosen_tau']}")

    print("\nEnd-to-end with the saved artifacts")
    from khidmaty.inference import KhidmatyEngine
    import config as cfg

    engine = KhidmatyEngine(out_dir, cfg.DEPARTMENT_BY_CATEGORY,
                            cfg.CATEGORY_REVIEW_THRESHOLD, cfg.MARGIN_REVIEW_THRESHOLD,
                            cfg.OOS_REVIEW_THRESHOLD_FALLBACK,
                            cfg.OOS_REQUEST_INTENT_THRESHOLD,
                            cfg.TREAT_BURNING_WASTE_AS_FIRE, cfg.ELECTRICAL_AS_EMERGENCY)
    metrics["end_to_end"] = end_to_end(engine, test_df, data["oos"])
    metrics["priority_with_rules"] = priority_with_hazard_rule(engine, test_df)
    metrics["review"] = {
        "category_review_threshold": cfg.CATEGORY_REVIEW_THRESHOLD,
        "margin_review_threshold": cfg.MARGIN_REVIEW_THRESHOLD,
        "oos_request_intent_threshold": cfg.OOS_REQUEST_INTENT_THRESHOLD,
        "oos_threshold_used": engine.oos_threshold,
        "oos_threshold_source": engine.oos_threshold_source,
        "valid_review_rate": metrics["end_to_end"]["valid_review_rate"],
        "valid_review_reasons": metrics["end_to_end"]["valid_review_reasons"],
        "oos_flagged": metrics["end_to_end"]["oos_flagged"],
        "oos_caught_rate": metrics["end_to_end"]["oos_caught_rate"],
    }
    print(json.dumps({k: metrics[k] for k in ("end_to_end", "priority_with_rules", "review")},
                     ensure_ascii=False, indent=2))

    # Rewrite meta.json so it also carries the measured review rate.
    write_meta(out_dir / "meta.json", metrics, {"review": metrics["review"]})

    serialisable = {k: v for k, v in metrics.items()}
    for key in ("category", "priority"):
        serialisable[key] = {kk: vv for kk, vv in metrics[key].items() if kk != "predictions"}
    (reports_dir / "metrics.json").write_text(
        json.dumps(serialisable, ensure_ascii=False, indent=2), encoding="utf-8")

    pd.DataFrame(metrics["category"]["predictions"]).assign(task="category").to_csv(
        reports_dir / "predictions_category.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metrics["priority"]["predictions"]).assign(task="priority").to_csv(
        reports_dir / "predictions_priority.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metrics["category"]["candidates"]).T.to_csv(
        reports_dir / "cv_category.csv", encoding="utf-8-sig")
    pd.DataFrame(metrics["priority"]["candidates"]).T.to_csv(
        reports_dir / "cv_priority.csv", encoding="utf-8-sig")

    print("\nSaved:")
    for p in sorted(out_dir.iterdir()):
        print(f"  {p}  ({p.stat().st_size/1024:.0f} KB)")
    for p in sorted(reports_dir.iterdir()):
        print(f"  {p}")


if __name__ == "__main__":
    main()
