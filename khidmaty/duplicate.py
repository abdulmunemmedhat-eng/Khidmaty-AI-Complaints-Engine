"""
Duplicate complaint detection: characters and numbers only.

What this module does NOT do, on purpose: it never reads GPS, coordinates,
landmark, street or distance. Location belongs to the backend, which already
knows the citizen's coordinates after login. Here two complaints are the same
only if the text and the numbers agree inside the category's time window.

The one exception, added in v10 at the owner's request: if the backend sends a
district string on BOTH complaints and the two differ, the pair is not merged.
It is a veto, never a signal - it can only stop a merge, never cause one - and
when the district is missing on either side nothing changes from v9.

Matching has three independent signals:
  characters  - token similarity and character-trigram cosine on normalised text
  numbers     - Arabic-Indic digits normalised, number words mapped, sizes are a
                hard veto when they disagree ("حفرة 2 متر" vs "حفرة 5 متر")
  keywords    - a small per-category vocabulary, so "ماسورة بتخر" and "تسريب
                مياه" count as the same fault in different words

v10.1 changes two things here, both at the owner's request:
  * the district veto reads config.DISTRICT_GUARD_ENABLED on every call, so the
    flag really switches it off instead of sitting unread in config.py;
  * an open complaint with no timestamp or created_at used to be dropped before
    it could be compared. It is compared now, at hours = 0.0, and still counted
    in skipped_no_time so the number stays visible.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from rapidfuzz import fuzz

from .normalize import extract_quantities, normalize, strip_clitics, tokens

ENGINE_VERSION = "10.1.0"

# How long a complaint of each category stays open for merging.
TIME_WINDOWS_HOURS: Dict[str, int] = {
    "Water Leakage": 72,
    "Street Lighting": 120,
    "Traffic Signals": 48,
    "Open Drains": 120,
    "Garbage Overflow": 72,
    "Road Damage": 336,
}

PRIORITY_LEVELS = ["Low", "Medium", "High"]
CLOSED_STATUSES = {"closed", "resolved", "rejected", "cancelled", "canceled", "done", "archived"}

# Decision thresholds. Tuned on the perturbation pairs in tests/test_duplicate.py.
AUTO_MERGE_SCORE = 0.74
REVIEW_SCORE = 0.60
MAX_CANDIDATES = 200

# Egyptian spelling variants that carry no meaning for matching.
_VARIANTS = {
    "ميه": "مياه", "مايه": "مياه", "مية": "مياه", "مياه": "مياه",
    "مصورة": "ماسوره", "مصوره": "ماسوره", "مسوره": "ماسوره", "ماصوره": "ماسوره",
    "بلاعه": "بلاعه", "بالوعه": "بلاعه", "بلعه": "بلاعه",
    "زباله": "قمامه", "زبل": "قمامه",
    "اسفلت": "اسفلت", "زفلت": "اسفلت",
    "حفره": "حفره", "حفر": "حفره", "حفرات": "حفره",
    "اشاره": "اشاره", "اشارات": "اشاره",
    "اناره": "اناره", "انارات": "اناره", "نور": "اناره",
    "مطفي": "مطفي", "طافي": "مطفي", "طافيه": "مطفي", "مطفيه": "مطفي",
    "كهربا": "كهرباء", "كهربه": "كهرباء",
    "ماسوره": "ماسوره", "مواسير": "ماسوره", "مصوره": "ماسوره",
}

_STOPWORDS = {
    "في", "علي", "على", "من", "الي", "عن", "مع", "بعد", "قبل", "بقالي",
    "بقالنا", "بقالها", "بقاله", "منذ", "يوم", "ايام", "اسبوع", "اسبوعين",
    "شهر", "شهور", "ساعه", "ساعات", "دلوقتي", "النهارده", "امبارح", "الصبح",
    "بالليل", "جدا", "قوي", "اوي", "خالص", "بس", "ياريت", "لو", "سمحت",
    "لو سمحت", "رجاء", "برجاء", "شكرا", "السلام", "عليكم", "مرحبا", "اهلا",
    "انا", "احنا", "هو", "هي", "ده", "دي", "اللي", "التي", "الذي", "كان",
    "كانت", "مش", "مفيش", "مافيش", "ولا", "او", "و", "يا", "جماعه", "فندم",
    "باشا", "استاذ", "حضرتك", "محتاج", "محتاجين", "عايز", "عاوز", "عايزين",
    "عاوزين", "ممكن", "افيدونا", "الافاده", "للعلم", "للمتابعه", "فقط",
    "بسيطه", "مزعجه", "مستعجله", "مستعجل", "ضروري", "كده", "بقي", "تاني",
    "جديد", "جديده", "قديم", "قديمه",
}

# Category vocabulary used only for the keyword signal.
CATEGORY_KEYWORDS: Dict[str, Set[str]] = {
    "Water Leakage": {"ماسوره", "تسريب", "بتخر", "مياه", "صنبور", "عداد", "طافح",
                      "غرق", "انفجار", "ميه", "خرطوم", "شبكه", "بتنقط", "رشح"},
    "Street Lighting": {"اناره", "عمود", "لمبه", "كشاف", "مطفي", "نور", "محروق",
                        "بتومض", "اسلاك", "كهرباء", "مظلم"},
    "Traffic Signals": {"اشاره", "مرور", "اشارات", "مطفي", "بتومض", "عطلانه",
                        "التقاطع", "السيارات", "تكدس", "زحمه"},
    "Open Drains": {"بلاعه", "صرف", "غطا", "مفتوحه", "طافح", "ريحه", "مجاري",
                    "منهول", "انسداد", "مسدود", "بتطفح"},
    "Garbage Overflow": {"قمامه", "زباله", "حاويه", "مخلفات", "تراكم", "ريحه",
                         "صناديق", "عربيه", "نظافه", "متراكمه", "اكياس"},
    "Road Damage": {"حفره", "اسفلت", "طريق", "مطب", "تشققات", "رصيف", "متكسر",
                    "هبوط", "بلاط", "كباري", "شوارع"},
}

_REQUEST_INTENT = ("محتاج", "محتاجين", "عايز", "عاوز", "عايزين", "عاوزين",
                   "ممكن اعرف", "ممكن رقم", "اريد", "اطلب", "اعمل ايه",
                   "ازاي", "مواعيد", "استفسر", "استفسار")

_CATEGORY_ALIASES = {
    "تسريب مياه": "Water Leakage", "مياه": "Water Leakage", "water leakage": "Water Leakage",
    "اناره": "Street Lighting", "اناره شوارع": "Street Lighting",
    "street lighting": "Street Lighting", "كهرباء": "Street Lighting",
    "اشارات مرور": "Traffic Signals", "مرور": "Traffic Signals",
    "traffic signals": "Traffic Signals",
    "بالوعات مفتوحه": "Open Drains", "بلاعات": "Open Drains", "صرف صحي": "Open Drains",
    "open drains": "Open Drains",
    "تراكم قمامه": "Garbage Overflow", "قمامه": "Garbage Overflow",
    "زباله": "Garbage Overflow", "garbage overflow": "Garbage Overflow",
    "تلف طرق": "Road Damage", "طرق": "Road Damage", "حفر": "Road Damage",
    "road damage": "Road Damage",
}


def canonical_category(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    raw = str(value).strip()
    if raw in TIME_WINDOWS_HOURS:
        return raw
    norm = normalize(raw)
    if norm in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[norm]
    low = raw.lower()
    if low in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[low]
    for name in TIME_WINDOWS_HOURS:
        if normalize(name) == norm:
            return name
    return None


def canonical_priority(value: Optional[str]) -> str:
    if not value:
        return "Medium"
    v = str(value).strip().lower()
    for level in PRIORITY_LEVELS:
        if v == level.lower():
            return level
    if v in {"high", "عالي", "عاجل"}:
        return "High"
    if v in {"low", "منخفض"}:
        return "Low"
    return "Medium"


def _parse_ts(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        s = str(value).strip()
        if not s:
            return None
        s = s.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%d/%m/%Y"):
                try:
                    dt = datetime.strptime(s, fmt)
                    break
                except ValueError:
                    continue
            else:
                return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _match_tokens(text: str) -> List[str]:
    out: List[str] = []
    for tok in tokens(text):
        if tok in _STOPWORDS:
            continue
        tok = strip_clitics(tok)
        if tok in _STOPWORDS or len(tok) < 2:
            continue
        out.append(_VARIANTS.get(tok, tok))
    return out


def _char_ngrams(text: str, n: int = 3) -> Set[str]:
    s = f" {text} "
    if len(s) <= n:
        return {s}
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def _cosine(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / math.sqrt(len(a) * len(b))


def compare_texts(text_a: str, text_b: str, category: Optional[str] = None) -> Dict[str, Any]:
    """Text-only comparison. No location, no time."""
    ta, tb = _match_tokens(text_a), _match_tokens(text_b)
    joined_a, joined_b = " ".join(ta), " ".join(tb)
    if not joined_a or not joined_b:
        return {"score": 0.0, "token_sim": 0.0, "char_sim": 0.0, "keyword_sim": 0.0,
                "numbers_agree": None, "numbers_conflict": False, "shared_keywords": []}

    token_sim = (0.7 * fuzz.token_set_ratio(joined_a, joined_b)
                 + 0.3 * fuzz.partial_ratio(joined_a, joined_b)) / 100.0
    char_sim = _cosine(_char_ngrams(joined_a), _char_ngrams(joined_b))

    vocab = CATEGORY_KEYWORDS.get(category or "", set())
    ka = {t for t in ta if t in vocab}
    kb = {t for t in tb if t in vocab}
    shared = sorted(ka & kb)
    keyword_sim = len(shared) / max(len(ka | kb), 1) if (ka and kb) else 0.0

    score = 0.45 * token_sim + 0.35 * char_sim + 0.20 * keyword_sim

    qa = extract_quantities(text_a)
    qb = extract_quantities(text_b)
    numbers_agree: Optional[bool] = None
    numbers_conflict = False
    if qa and qb:
        size_units = {"meter", "cm", "km"}
        sizes_a = {v for v, u in qa if u in size_units}
        sizes_b = {v for v, u in qb if u in size_units}
        if sizes_a and sizes_b and sizes_a != sizes_b:
            numbers_conflict = True
        values_a = {round(v, 3) for v, _ in qa}
        values_b = {round(v, 3) for v, _ in qb}
        numbers_agree = bool(values_a & values_b)
        if numbers_agree:
            score += 0.06
        elif not numbers_conflict:
            score -= 0.03

    return {
        "score": max(0.0, min(score, 1.0)),
        "token_sim": round(token_sim, 4),
        "char_sim": round(char_sim, 4),
        "keyword_sim": round(keyword_sim, 4),
        "numbers_agree": numbers_agree,
        "numbers_conflict": numbers_conflict,
        "shared_keywords": shared,
    }


def has_request_intent(text: str) -> bool:
    """True when the text asks for information ("محتاج أعرف", "ممكن رقم") rather
    than reporting a fault. Such a complaint needs less evidence before the
    out-of-scope gate sends it to review."""
    norm = normalize(text)
    return any(phrase in norm for phrase in _REQUEST_INTENT)


# Kept under the old private name so nothing that imported it breaks.
_has_request_intent = has_request_intent


def _district_key(value: Any) -> str:
    """A district as a comparable key. Empty means the caller sent nothing."""
    if value is None:
        return ""
    return normalize(str(value)).strip()


def districts_conflict(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """True only when BOTH complaints name a district and the two differ.

    Missing on either side is not a conflict: the backend may send a district on
    some rows and not others, and v9 behaviour is kept exactly for those pairs.
    No coordinates, no distance, no GPS anywhere in this module.
    """
    left, right = _district_key(a.get("district")), _district_key(b.get("district"))
    if not left or not right:
        return False
    return left != right


def district_guard_enabled() -> bool:
    """Whether the district veto is on, read from config.py at call time.

    v10 declared DISTRICT_GUARD_ENABLED in config.py and nothing ever read it.
    Reading it here, per call, is what makes it a real switch: False turns the
    veto off without a code change. When this module is used on its own, with no
    config.py on the path, the guard stays on, which is the v10 behaviour.
    """
    try:
        import config as cfg
    except Exception:
        return True
    return bool(getattr(cfg, "DISTRICT_GUARD_ENABLED", True))


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    try:
        return [str(v) for v in value if str(v).strip()]
    except TypeError:
        return []


def reporters_of(complaint: Dict[str, Any]) -> Set[str]:
    ids = set(_as_list(complaint.get("reporter_ids")))
    single = complaint.get("reporter_id")
    if single:
        ids.add(str(single))
    return {i for i in ids if i}


# How far the priority ladder climbs for N independent reporters.
# (minimum reporters, steps up the ladder). High is the top of the ladder, so
# 12 reporters cannot move further than 6: the point is that more people never
# move the priority LESS than fewer people, which is exactly what v8 got wrong.
# In v8 both the >= 6 and the >= 3 branch returned PRIORITY_LEVELS[idx + 1], so
# six citizens on one broken main moved Low only to Medium.
ESCALATION_LADDER: Tuple[Tuple[int, int], ...] = ((12, 2), (6, 2), (3, 1))


def escalation_steps(distinct_reporters: int) -> int:
    """How many levels N independent reporters add. 0 means no escalation."""
    for minimum, steps in ESCALATION_LADDER:
        if distinct_reporters >= minimum:
            return steps
    return 0


def escalate_priority(priority: str, distinct_reporters: int) -> Tuple[str, bool, Optional[str]]:
    """More independent citizens on the same fault means it is bigger."""
    base = canonical_priority(priority)
    idx = PRIORITY_LEVELS.index(base)
    steps = escalation_steps(distinct_reporters)
    if steps == 0:
        return base, False, None
    new_idx = min(idx + steps, len(PRIORITY_LEVELS) - 1)
    if new_idx == idx:
        # Already at High: nothing to escalate, and say so instead of pretending.
        return base, False, f"{distinct_reporters} مبلغين مختلفين، والفئة {base} هي الأعلى خلاص"
    return (
        PRIORITY_LEVELS[new_idx],
        True,
        f"ارتفاع عدد المبلغين إلى {distinct_reporters} مواطناً مختلفاً: "
        f"{base} -> {PRIORITY_LEVELS[new_idx]}",
    )


def check_duplicate(new_complaint: Dict[str, Any], open_complaints: List[Dict[str, Any]],
                    auto_merge_score: float = AUTO_MERGE_SCORE,
                    review_score: float = REVIEW_SCORE,
                    district_guard: Optional[bool] = None) -> Dict[str, Any]:
    """Decide whether a new complaint repeats one already open.

    Returns the same keys the v7 service returned, so the backend does not
    change. Every location-related key is always null: this engine has no
    location signal at all.

    `district_guard` overrides config.DISTRICT_GUARD_ENABLED for one call; None
    means read the flag from config.py.
    """
    if district_guard is None:
        district_guard = district_guard_enabled()
    raw_category = new_complaint.get("category")
    category = canonical_category(raw_category)
    if category is None:
        return {
            "is_duplicate": False,
            "action": "CREATE_NEW",
            "decision_source": "RULE",
            "same_reporter_spam": False,
            "out_of_scope": True,
            "counted": True,
            "skipped_no_time": 0,
            "no_time_compared": 0,
            "district_guard": district_guard,
            "candidates_truncated": False,
            "scan_complete": True,
            "degraded": False,
            "location_match_method": None,
            "reason": "فئة غير معروفة: الشكوى خارج نطاق الخدمة أو تحتاج مراجعة يدوية",
        }

    new_time = _parse_ts(new_complaint.get("timestamp")) or _parse_ts(new_complaint.get("created_at"))
    new_id = str(new_complaint.get("id") or "").strip()
    new_text = str(new_complaint.get("text") or "")
    new_reporters = reporters_of(new_complaint)
    max_hours = TIME_WINDOWS_HOURS[category]
    request_intent = has_request_intent(new_text)

    skipped_no_time = 0
    pool: List[Tuple[Dict[str, Any], Optional[datetime], float]] = []
    for old in open_complaints:
        if not isinstance(old, dict):
            continue
        old_id = str(old.get("id") or "").strip()
        if new_id and old_id and new_id == old_id:
            continue
        if str(old.get("status", "open")).strip().lower() in CLOSED_STATUSES:
            continue
        if canonical_category(old.get("category")) != category:
            continue
        old_time = _parse_ts(old.get("timestamp")) or _parse_ts(old.get("created_at"))
        if old_time is None:
            # v10 dropped this complaint here, so it could never be matched: the
            # count went up and nothing was ever compared against it. It is
            # compared now at hours = 0.0 - the text and the numbers still have
            # to agree - and it is still counted, in skipped_no_time (the key
            # the backend already reads) and in no_time_compared.
            skipped_no_time += 1
            pool.append((old, None, 0.0))
            continue
        if new_time is None:
            hours = 0.0
        else:
            hours = (new_time - old_time).total_seconds() / 3600.0
            if hours < -1.0 or hours > max_hours:
                continue
        pool.append((old, old_time, max(0.0, hours)))

    truncated = len(pool) > MAX_CANDIDATES
    pool = pool[:MAX_CANDIDATES]

    best: Optional[Dict[str, Any]] = None
    district_blocked = 0
    for old, old_time, hours in pool:
        if district_guard and districts_conflict(new_complaint, old):
            # Two different districts named on both sides: never the same fault.
            district_blocked += 1
            continue
        cmp = compare_texts(new_text, str(old.get("text") or ""), category)
        if cmp["numbers_conflict"]:
            continue
        old_reporters = reporters_of(old)
        same_reporter = bool(new_reporters & old_reporters)
        shared = len(cmp["shared_keywords"])

        merge = cmp["score"] >= auto_merge_score
        if not merge and cmp["score"] >= review_score:
            merge = (cmp["numbers_agree"] is True and shared >= 1) or shared >= 2
        if same_reporter and cmp["score"] >= 0.55:
            merge = True
        if request_intent and not merge:
            continue
        if not merge:
            continue

        candidate = {
            "parent": old,
            "score": round(cmp["score"], 4),
            "hours": hours,
            "old_time": old_time,
            "same_reporter": same_reporter,
            "cmp": cmp,
            "old_reporters": old_reporters,
        }
        if best is None or candidate["score"] > best["score"]:
            best = candidate

    if best is None:
        return {
            "is_duplicate": False,
            "action": "CREATE_NEW",
            "decision_source": "RULE",
            "same_reporter_spam": False,
            "out_of_scope": False,
            "counted": True,
            "skipped_no_time": skipped_no_time,
            "no_time_compared": skipped_no_time,
            "candidates_truncated": truncated,
            "scan_complete": not truncated,
            "degraded": False,
            "location_match_method": None,
            "similarity_score": None,
            "text_similarity": None,
            "district_blocked": district_blocked,
            "district_guard": district_guard,
            "reason": ("لا يوجد بلاغ مفتوح مطابق في النص والأرقام داخل نافذة الوقت"
                       + (f" (اتجاهل {district_blocked} بلاغ في منطقة مختلفة)"
                          if district_blocked else "")),
        }

    parent = best["parent"]
    cmp = best["cmp"]
    old_count = int(parent.get("report_count") or 1)
    distinct = len(best["old_reporters"] | new_reporters) or max(old_count + 1, 1)
    old_priority = canonical_priority(parent.get("priority"))
    new_priority, escalated, esc_reason = escalate_priority(old_priority, distinct)

    numbers_note = ""
    if cmp["numbers_agree"]:
        numbers_note = " | الأرقام متطابقة"
    elif cmp["numbers_agree"] is False:
        numbers_note = " | الأرقام مختلفة (إشارة أضعف)"

    return {
        "is_duplicate": True,
        "action": "MERGE",
        "decision_source": "RULE",
        "same_reporter_spam": best["same_reporter"],
        "out_of_scope": False,
        "counted": not best["same_reporter"],
        "parent_complaint_id": str(parent.get("id") or "") or None,
        "similarity_score": best["score"],
        "text_similarity": best["score"],
        "location_match_method": None,
        "hours_since_parent": round(best["hours"], 1),
        "parent_has_no_time": best["old_time"] is None,
        "old_report_count": old_count,
        "new_report_count": old_count + (0 if best["same_reporter"] else 1),
        "verified_reporter_count": distinct,
        "old_priority": old_priority,
        "new_priority": new_priority,
        "priority_escalated": escalated,
        "escalation_reason": esc_reason,
        "skipped_no_time": skipped_no_time,
        "no_time_compared": skipped_no_time,
        "candidates_truncated": truncated,
        "scan_complete": not truncated,
        "degraded": False,
        "district_blocked": district_blocked,
        "district_guard": district_guard,
        "match_reason": (
            f"نص متشابه ({best['score']:.2f}): كلمات {cmp['token_sim']:.2f}، حروف "
            f"{cmp['char_sim']:.2f}، مفاهيم مشتركة {cmp['shared_keywords']}{numbers_note}"
            + (" | البلاغ الأصلي من غير وقت: اتقارن بصفر ساعة"
               if best["old_time"] is None else "")
        ),
        "reason": "شكوى مكررة على نفس العطل" + (" (من نفس المبلغ)" if best["same_reporter"] else ""),
    }
