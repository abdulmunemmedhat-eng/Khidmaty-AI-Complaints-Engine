"""
Emergency gate: fire, gas, exposed wiring, collapse, someone trapped.

This runs before the classifier and it can override it. It is a deterministic
rule engine, not a model, for one measured reason: the training data has zero
fire rows and zero in-home gas rows (all 37 gas rows are labelled Water
Leakage), so a seventh class would be trained on nothing.

Design rules that the earlier regex version got wrong:
  1. Match whole tokens, never substrings. "الاناره" is one token and it is not
     the token "نار", so lighting can never be read as fire.
  2. Judge a hazard inside its own clause, so "مفيش حريق ولا خطر" is not a fire.
  3. A negator in the three tokens before a hazard word cancels it.
  4. Known benign contexts are excused by name: prices, cooking, a burnt lamp,
     exhaust and grill smoke, and the "شغال نار" idiom.
  5. A gas word alone is not an emergency. There must be a leak or risk marker
     in the same clause, otherwise "ضغط الغاز ضعيف" becomes a fire alarm. The
     marker is judged like any other hazard word: negated before it, it does not
     count ("ماسورة الغاز مش مكسورة" is not an emergency).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from .normalize import canonical_forms, canonical_in, clauses

GATE_VERSION = "1.1.1"

# ---------------------------------------------------------------- vocabulary
FIRE_WORDS: Set[str] = {
    "حريق", "حريقه", "حرايق", "حريقات",
    "حرق", "حرقوا", "حرقنا", "حرقه", "محرقه", "محرق",
    "بيحرق", "بيحرقوا", "يحرق", "يحرقوا", "اتحرق", "اتحرقت", "اتحرقوا",
    "محروق", "محروقه", "محروقين",
    "ولع", "ولعت", "ولعوا", "مولع", "مولعه",
    "شعل", "شعله", "لهب", "لهيب", "سعير",
}
NAR_WORDS: Set[str] = {"نار"}
SPARK_WORDS: Set[str] = {"شرر", "شرره", "شرار", "شراره"}
SMOKE_WORDS: Set[str] = {"دخان", "دخنه"}

GAS_WORDS: Set[str] = {
    "غاز", "غازات", "بوتاجاز", "بوتجاز", "اسطوانه", "اسطوانات", "انبوبه",
    "انابيب",
}
# A gas word needs one of these in the same clause to mean danger.
GAS_RISK_PREFIXES = ("تسري", "تسرب", "بتسرب", "بيسرب", "مسرب", "ريح", "رايح")
GAS_RISK_WORDS: Set[str] = {
    "تسريب", "تسرب", "تسريبات", "بتسرب", "بيسرب", "مسرب", "سرب",
    "فحيح", "انفجار", "انفجرت", "انفجر", "انفجروا", "فرقعه", "صوت",
    "طالع", "طالعه", "ماليه", "مالي", "قويه",
    # A broken gas pipe is the most common gas report and v9 missed it: the
    # clause had the gas word and the break, but no leak marker, so
    # "ماسورة غاز مكسورة" never fired. v10 reads the break as the danger.
    "مكسوره", "مكسور", "مكسورين", "انكسرت", "اتكسرت", "انكسر",
}

WIRE_WORDS: Set[str] = {
    "سلك", "اسلاك", "كابل", "كيبل", "كابلات", "واير", "wire", "wires",
}
EXPOSED_WORDS: Set[str] = {
    "مكشوف", "مكشوفه", "عريان", "عاريه", "مقطوع", "مقطوعه", "واقع",
    "واقعه", "متلامس",
}
ELECTRIC_WORDS: Set[str] = {
    "كهربا", "كهرباء", "كهربي", "كهربيه", "عمود", "اعمده", "لوحه", "لوحات",
    "كابل", "سلك",
}

TRAPPED_WORDS: Set[str] = {
    "محبوس", "محبوسين", "محتجز", "محتجزين", "اتحبس", "اتحبست",
    "محاصر", "محاصرين", "الردم", "ردم",
}
COLLAPSE_WORDS: Set[str] = {"انهيار", "انهار", "وقع", "وقعت", "سقط", "سقطت", "بيسقط"}
INJURY_WORDS: Set[str] = {
    "اتصعق", "صعق", "صعقه", "مصاب", "مصابين", "بيصرخ", "بتصرخ", "صرخ",
    "بيتعور", "اتعور", "متوفي", "مات", "ماتت", "جريح", "بيتعصر",
}
ELEVATOR_WORDS: Set[str] = {"مصعد", "اسانسير", "للفت"}
STOPPED_WORDS: Set[str] = {"وقف", "واقف", "عطلان", "معلق", "معلقه"}
PERSON_WORDS: Set[str] = {
    "ست", "راجل", "طفل", "طفله", "ولد", "بنت", "ناس", "حد", "واحد", "واحده",
    "ستات", "اطفال", "عيل", "عيال", "ساكن", "سكان", "مواطنه", "مواطن",
    "عامل", "شخص", "شباب", "جواه", "جوا",
}

NEGATORS: Set[str] = {
    "مفيش", "مافيش", "مش", "لا", "ولا", "بدون", "غير", "معدش", "مبقاش",
    "اتصلح", "اتصلحت", "اتنضف", "اتنضفت", "خلص", "خلصت", "بطل", "بطلت",
    "انتهي", "انتهت", "ملغى",
}

# Benign contexts, checked inside the same clause.
PRICE_PREFIXES = ("اسعار", "سعار", "سعر", "غلا", "غلاء", "غالي", "جنيه", "فلوس", "تمن")
COOKING_WORDS: Set[str] = {
    "شاي", "مطبخ", "غلايه", "حله", "طبخ", "بيطبخ", "اكل", "طبيخ", "قهوه",
    "سخانه", "فرن", "مكرونه", "رز",
}
LAMP_WORDS: Set[str] = {
    "لمبه", "مبه", "لمبات", "كشاف", "كشافات", "اناره", "انارات", "نور",
    "نورها", "مناره", "سبوت",
}
SMOKE_SOURCE_WORDS: Set[str] = {
    "عادم", "شوايه", "شيشه", "سيجاره", "فحم", "مطعم", "جريل", "مشويات",
    "بخور", "عطر",
}
IDIOM_PREV = {"شغال", "شغالين", "بيشغل", "عامل", "عامله"}
# "حنفية الحريق" is a hydrant and "طفاية حريق" is an extinguisher: equipment,
# not a fire. A fire word directly after one of these is not an emergency.
EQUIPMENT_PREV = {"حنفيه", "صندوق", "طفايه", "خرطوم", "عربه", "عربيه", "ملف", "ملف"}

# Fire words that are also used for a burnt lamp.
LAMP_SENSITIVE = {"محروق", "محروقه", "محروقين", "اتحرق", "اتحرقت", "حرق", "حرقه"}

BURNING_WORDS = {"حرق", "حرقوا", "بيحرق", "بيحرقوا", "يحرق", "يحرقوا"}


@dataclass
class GateResult:
    fired: bool = False
    kinds: List[str] = field(default_factory=list)
    department: Optional[str] = None
    reason: str = ""
    evidence: List[str] = field(default_factory=list)
    version: str = GATE_VERSION

    def as_dict(self) -> Dict[str, object]:
        return {
            "fired": self.fired,
            "kinds": self.kinds,
            "department": self.department,
            "reason": self.reason,
            "evidence": self.evidence,
            "version": self.version,
        }


# ---------------------------------------------------------------- authority
CIVIL_PROTECTION = "الحماية المدنية"
GAS_COMPANY = "شركة الغاز"
ELECTRICITY_COMPANY = "شركة الكهرباء"


def _in(token: str, vocab: Set[str]) -> bool:
    return canonical_in(token, vocab) is not None


def _any_in(toks: List[str], vocab: Set[str]) -> bool:
    return any(_in(t, vocab) for t in toks)


def _prefix_hit(toks: List[str], prefixes) -> bool:
    for tok in toks:
        for form in canonical_forms(tok):
            if form.startswith(prefixes):
                return True
    return False


def _negated(toks: List[str], idx: int, window: int = 3) -> bool:
    for j in range(max(0, idx - window), idx):
        if _in(toks[j], NEGATORS) or toks[j] in NEGATORS:
            return True
    return False


def analyze(text: object, treat_burning_waste_as_fire: bool = True) -> GateResult:
    """Decide whether this complaint is an emergency.

    `treat_burning_waste_as_fire` follows the owner's own Emergency_Test_Set,
    where burning rubbish next to homes is a SHOULD_FIRE case.
    """
    result = GateResult()
    if not text:
        return result

    for toks in clauses(text):
        # ---- fire / smoke -------------------------------------------------
        for i, word in enumerate(toks):
            c = canonical_in(word, FIRE_WORDS | NAR_WORDS)
            if c is None:
                continue
            if _negated(toks, i):
                continue
            if c in BURNING_WORDS and not treat_burning_waste_as_fire:
                continue
            if _prefix_hit(toks, PRICE_PREFIXES):
                continue
            if i > 0 and toks[i - 1] in IDIOM_PREV:
                continue
            if i > 0 and toks[i - 1] in EQUIPMENT_PREV:
                continue
            if i > 0 and toks[i - 1] in {"علي", "على", "فوق"} and _any_in(toks, COOKING_WORDS):
                continue
            if c in LAMP_SENSITIVE and _any_in(toks, LAMP_WORDS):
                continue
            result.kinds.append("fire")
            result.evidence.append(word)

        for i, word in enumerate(toks):
            if canonical_in(word, SMOKE_WORDS) is None:
                continue
            if _negated(toks, i):
                continue
            if _any_in(toks, SMOKE_SOURCE_WORDS):
                continue
            result.kinds.append("smoke")
            result.evidence.append(word)

        # ---- gas ----------------------------------------------------------
        for i, word in enumerate(toks):
            if canonical_in(word, GAS_WORDS) is None:
                continue
            if _negated(toks, i):
                continue
            if _prefix_hit(toks, PRICE_PREFIXES):
                continue
            marker = False
            for j, other in enumerate(toks):
                if j == i:
                    continue
                # v10.1: the danger marker is judged the same way the hazard
                # words are. v10 only checked for a negator before the gas word,
                # so "ماسورة الغاز مش مكسورة" fired: the gas word was not
                # negated, the negated break was never looked at.
                if _negated(toks, j):
                    continue
                if canonical_in(other, GAS_RISK_WORDS):
                    marker = True
                    break
                if _prefix_hit([other], GAS_RISK_PREFIXES):
                    marker = True
                    break
            if marker:
                result.kinds.append("gas")
                result.evidence.append(word)

        # ---- exposed wiring / sparks --------------------------------------
        has_wire = _any_in(toks, WIRE_WORDS)
        has_exposed = _any_in(toks, EXPOSED_WORDS)
        sparks = _any_in(toks, SPARK_WORDS)
        wire_idx = [i for i, t in enumerate(toks) if canonical_in(t, WIRE_WORDS | EXPOSED_WORDS)]
        all_negated = bool(wire_idx) and all(_negated(toks, i) for i in wire_idx)
        if (has_wire and has_exposed and not all_negated) or \
                (sparks and _any_in(toks, ELECTRIC_WORDS)):
            result.kinds.append("electrical")
            result.evidence.extend(t for t in toks if canonical_in(t, WIRE_WORDS | SPARK_WORDS))

        # ---- collapse / trapped / injured ---------------------------------
        trapped = [t for t in toks if canonical_in(t, TRAPPED_WORDS)]
        if trapped and not all(_negated(toks, i) for i, t in enumerate(toks) if t in trapped):
            result.kinds.append("trapped")
            result.evidence.extend(trapped)

        if _any_in(toks, PERSON_WORDS):
            injury = [t for t in toks if canonical_in(t, INJURY_WORDS)]
            collapse = [t for t in toks if canonical_in(t, COLLAPSE_WORDS)]
            if injury:
                result.kinds.append("injury")
                result.evidence.extend(injury)
            elif collapse and any(_in(t, {"تحت", "جوه", "جوا"}) or t == "الردم" for t in toks):
                result.kinds.append("collapse")
                result.evidence.extend(collapse)
            elif _any_in(toks, ELEVATOR_WORDS) and _any_in(toks, STOPPED_WORDS):
                result.kinds.append("trapped")
                result.evidence.extend(t for t in toks if canonical_in(t, ELEVATOR_WORDS))

    result.kinds = sorted(set(result.kinds))
    result.evidence = sorted(set(result.evidence))
    result.fired = bool(result.kinds)
    if result.fired:
        result.department = route_department(text, result)
        result.reason = "بوابة الطوارئ: " + " + ".join(_KIND_AR.get(k, k) for k in result.kinds)
    return result


_KIND_AR = {
    "fire": "حريق أو نار",
    "smoke": "دخان",
    "gas": "تسريب غاز",
    "electrical": "كهرباء مكشوفة",
    "trapped": "شخص محتجز",
    "injury": "إصابة",
    "collapse": "انهيار",
}


def route_department(text: object, result: GateResult) -> str:
    """Who answers this emergency.

    Someone hurt or trapped, a collapse, or an open flame -> civil protection.
    A sparking pole or an exposed cable with no fire and nobody hurt -> the
    electricity company.
    A gas pipe or gas main in the street -> the gas company; a cylinder or gas
    inside a flat -> civil protection.
    """
    kinds = set(result.kinds)
    toks = [t for clause in clauses(text) for t in clause]

    if kinds & {"trapped", "injury", "collapse"}:
        return CIVIL_PROTECTION

    flame = [e for e in result.evidence if canonical_in(e, FIRE_WORDS | NAR_WORDS)]
    strong_flame = [e for e in flame if canonical_in(e, FIRE_WORDS)]
    if "electrical" in kinds and not strong_flame:
        return ELECTRICITY_COMPANY
    if flame:
        return CIVIL_PROTECTION
    if "smoke" in kinds:
        return CIVIL_PROTECTION

    if "gas" in kinds:
        pipe = any(_in(t, {"ماسوره", "ماسور", "شبكه", "طبه", "خط"}) for t in toks)
        indoor = any(_in(t, {"شقه", "مطبخ", "سلم", "بوتاجاز", "اسطوانه", "انبوبه"})
                     for t in toks)
        basement = any(_in(t, {"بدروم", "قبو"}) for t in toks)
        if pipe:
            return GAS_COMPANY
        if indoor:
            return CIVIL_PROTECTION
        if basement:
            return GAS_COMPANY
        return CIVIL_PROTECTION
    return CIVIL_PROTECTION


# anchor word -> words that make it dangerous when they sit in the same clause.
DANGER_PAIRS = (
    ("سلك", {"مكشوف", "عريان", "واقع"}),
    ("كابل", {"مكشوف", "عريان", "واقع", "الارض"}),
    ("عمود", {"مايل", "واقع", "مكسور"}),
    ("بلاعه", {"مفتوحه", "مفتوح"}),
    ("بالوعه", {"مفتوحه", "مفتوح"}),
    ("منهول", {"مفتوحه", "مفتوح"}),
    ("حفره", {"كبيره", "عميقه"}),
    ("غرق", {"كهربا", "اساس"}),
    ("انهيار", {"جزء", "وشيك"}),
)


def direct_danger(text: object) -> bool:
    """A narrower hazard check used only to raise priority.

    Deliberately small: things that can hurt a person even when nobody wrote
    "خطر". Fire, gas and emergencies are not here, that is the gate's job.

    v9 read the whole text as one bag of tokens, so "مفيش بلاعة مفتوحة" was a
    direct danger and raised priority for a complaint that says the hole is
    already covered. v10 uses the same two rules the gate above uses: judge a
    hazard inside its own clause, and let a negator in the three tokens before
    the hazard word cancel it.
    """
    for toks in clauses(text):
        for anchor, markers in DANGER_PAIRS:
            for i, token in enumerate(toks):
                if canonical_in(token, {anchor}) is None:
                    continue
                if _negated(toks, i):
                    continue
                for j, other in enumerate(toks):
                    if j == i:
                        continue
                    if canonical_in(other, markers) is None:
                        continue
                    if _negated(toks, j):
                        continue
                    return True
    return False

