"""
Refuse to serve artifacts that were built in a different environment.

v8 shipped artifacts pickled with scikit-learn 1.7.2 next to a requirements.txt
that pinned 1.5.2. On Azure the container starts, /health answers, and the model
then fails on the first real request with

    NotFittedError: idf vector is not fitted

because an older scikit-learn cannot rebuild a newer TfidfVectorizer. This
module turns that into one check at startup, before any model is loaded, with a
message that says which version built the artifacts, which version is running,
and what to do about it.

The versions come from artifacts/meta.json ("environment"), which
train/train_models.py writes in the same run that pickles the artifacts. When an
older artifacts folder has no environment block, the version recorded inside the
saved estimators is used instead.
"""
from __future__ import annotations

import json
import platform
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sklearn

# Packages whose version can invalidate a pickled estimator.
TRACKED = ("scikit-learn", "numpy", "scipy", "joblib")


class EnvironmentMismatchError(RuntimeError):
    """The saved artifacts cannot be trusted on this interpreter."""


def installed_versions() -> Dict[str, str]:
    """Versions of the packages that must match the training environment."""
    out: Dict[str, str] = {"python": platform.python_version()}
    for name in TRACKED:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def read_meta(artifacts_dir: str | Path) -> Dict[str, Any]:
    path = Path(artifacts_dir) / "meta.json"
    if not path.exists():
        return {}
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def recorded_versions(artifacts_dir: str | Path) -> Dict[str, str]:
    env = read_meta(artifacts_dir).get("environment")
    if not isinstance(env, dict):
        return {}
    return {str(k): str(v) for k, v in env.items()}


def _walk_sklearn_versions(obj: Any, depth: int = 0) -> List[str]:
    """Versions recorded on the estimators inside a joblib bundle."""
    found: List[str] = []
    if depth > 6 or obj is None:
        return found
    version = getattr(obj, "_sklearn_version", None)
    if isinstance(version, str):
        found.append(version)
    children: List[Any] = []
    if isinstance(obj, dict):
        children = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        children = list(obj)
    else:
        for attr in ("pipeline", "steps", "calibrated_classifiers_", "estimator", "best_estimator_"):
            value = getattr(obj, attr, None)
            if value is not None:
                children.append(value)
    for child in children:
        found.extend(_walk_sklearn_versions(child, depth + 1))
    return found


def bundle_sklearn_versions(artifacts_dir: str | Path) -> Dict[str, str]:
    """Fallback when meta.json carries no environment block."""
    import joblib

    out: Dict[str, str] = {}
    for name in ("category_model.joblib", "priority_model.joblib", "oos_gate.joblib"):
        path = Path(artifacts_dir) / name
        if not path.exists():
            continue
        try:
            bundle = joblib.load(path)
        except Exception as exc:  # a bundle that will not load at all is the same failure
            raise EnvironmentMismatchError(
                f"الملف {name} مش بيتحمّل على النسخة الحالية من scikit-learn "
                f"({sklearn.__version__}): {exc}. شغّل pip install -r requirements.txt "
                f"أو أعد التدريب: python train/train_models.py"
            ) from exc
        versions = _walk_sklearn_versions(bundle)
        out[name] = versions[0] if versions else "unknown"
    return out


def check_environment(artifacts_dir: str | Path) -> Dict[str, Any]:
    """Compare the artifacts' build environment with this interpreter.

    Returns a report. Raises EnvironmentMismatchError when the artifacts were
    built with a different scikit-learn, because that is the failure that only
    shows up later, under load.
    """
    installed = installed_versions()
    recorded = recorded_versions(artifacts_dir)
    report: Dict[str, Any] = {
        "artifacts_dir": str(artifacts_dir),
        "installed": installed,
        "recorded": recorded,
        "ok": True,
        "mismatches": [],
        "source": "artifacts/meta.json",
    }

    build_sklearn: Optional[str] = recorded.get("scikit-learn")
    if not build_sklearn:
        bundles = bundle_sklearn_versions(artifacts_dir)
        report["source"] = "the _sklearn_version recorded inside each bundle"
        report["bundle_versions"] = bundles
        build_sklearn = next((v for v in bundles.values() if v != "unknown"), None)
        if build_sklearn:
            recorded = {**recorded, "scikit-learn": build_sklearn}
            report["recorded"] = recorded

    if not build_sklearn:
        report["note"] = ("لا توجد نسخة مسجّلة في meta.json ولا في الملفات؛ "
                          "الخدمة هتشتغل لكن مش قادرة تثبت إن البيئة مطابقة")
        return report

    mismatches: List[Tuple[str, str, str]] = []
    if build_sklearn != installed["scikit-learn"]:
        mismatches.append(("scikit-learn", build_sklearn, installed["scikit-learn"]))
    # The interpreter itself: v9's artifacts were trained on Python 3.10 while
    # the App Service runs 3.12. v10 retrains on the same minor version, and a
    # difference is reported as a warning rather than a refusal, because a
    # pickled scikit-learn pipeline survives it while a sklearn mismatch does not.
    built_py, running_py = recorded.get("python"), installed.get("python")
    if built_py and running_py and built_py.split(".")[:2] != running_py.split(".")[:2]:
        report.setdefault("warnings", []).append(
            f"python: artifacts built on {built_py}, running {running_py}")

    for name in ("numpy", "scipy"):
        built, running = recorded.get(name), installed.get(name)
        if built and running and built != running:
            # Not fatal on its own, but worth logging: it is the first thing to
            # check if the model loads and then misbehaves.
            report.setdefault("warnings", []).append(f"{name}: built {built}, running {running}")

    if mismatches:
        report["ok"] = False
        report["mismatches"] = [{"package": p, "built_with": b, "running": r} for p, b, r in mismatches]
        built_list = ", ".join(f"{p} {b}" for p, b, _ in mismatches)
        running_list = ", ".join(f"{p} {r}" for p, _, r in mismatches)
        raise EnvironmentMismatchError(
            "الموديلات المحفوظة في artifacts/ اتبنت بـ " + built_list +
            "، والنسخة اللي شغالة دلوقتي هي " + running_list + ".\n"
            "الخدمة رافضة تشتغل لأن الموديل مش هيتحمّل صح، وهتفشل بعدين بـ "
            "NotFittedError: idf vector is not fitted بدل ما تفشل دلوقتي.\n"
            "الحل: pip install -r requirements.txt (الملف مثبّت على نفس النسخة اللي "
            "اتدرب عليها الموديل)، أو أعد التدريب في نفس البيئة: python train/train_models.py\n"
            f"Artifacts were built with {built_list}; this interpreter runs {running_list}. "
            "Refusing to serve until they match."
        )
    return report
