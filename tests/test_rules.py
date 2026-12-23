"""Run these before you push. They need no network and no model download.

    python -m pytest tests -q
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from khidmaty.duplicate import (check_duplicate, compare_texts,  # noqa: E402
                                escalate_priority, escalation_steps)
from khidmaty.emergency import analyze, direct_danger  # noqa: E402

DATA = ROOT / "data" / "khidmaty_dataset_v4_colloquial_augmented.xlsx"


@pytest.fixture(scope="module")
def emergency_sheet():
    return pd.read_excel(DATA, sheet_name="Emergency_Test_Set")


def test_gate_handles_the_whole_emergency_sheet(emergency_sheet):
    failures = []
    for _, row in emergency_sheet.iterrows():
        result = analyze(row["complaint_text"])
        expected = str(row["expected_gate"]).upper() == "SHOULD_FIRE"
        if result.fired != expected:
            failures.append((row["complaint_text"], expected, result.kinds))
    assert not failures, failures


@pytest.mark.parametrize("text", [
    "الإنارة مش شغالة في شارعنا من أسبوع",
    "منارة الشارع القديمة محتاجة ترميم والدهان واقع",
    "مفيش حريق ولا خطر خالص، احنا بس عايزين عربية تنضف الشارع",
    "الحمد لله مفيش دخان ولا نار، الشكوى بس على تراكم الزبالة",
    "الأسعار بقت نار والغلاء حريقة، والشارع كله بيشتكي",
    "المبة اللي في العمود محروقة ومحتاجة تتغير",
    "الشاي على النار في المطبخ وغلاية المية بايظة",
    "ضغط الغاز ضعيف والطبخ بياخد ساعة والاسطوانة لسه جديدة",
    "دخان شواية المطعم بيطلع على شققنا كل ليلة",
    "حنفية الحريق اللي على الرصيف بتنقط ومحتاجة صيانة",
])
def test_benign_text_never_fires(text):
    assert analyze(text).fired is False


@pytest.mark.parametrize("text,kind", [
    ("فيه حريقة في العمارة اللي جنبنا", "fire"),
    ("فيه تسريب غاز من اسطوانة البوتاجاز داخل الشقة", "gas"),
    ("سلك كهرباء مكشوف على رصيف المدرسة", "electrical"),
    ("طفل وقع في منهول الصرف ومحتجز", "trapped"),
    ("العمارة القديمة جزء منها وقع وفيه ناس تحت الردم", "trapped"),
])
def test_real_emergencies_fire(text, kind):
    result = analyze(text)
    assert result.fired is True
    assert kind in result.kinds


def test_gas_routes_to_the_right_authority():
    assert analyze("فيه تسريب غاز من اسطوانة البوتاجاز داخل الشقة").department == "الحماية المدنية"
    assert analyze("ريحة غاز في الشارع من ماسورة الغاز الرئيسية").department == "شركة الغاز"


def _item(**kwargs):
    base = {"id": "A", "category": "Water Leakage", "text": "", "status": "open",
            "reporter_id": "r1", "timestamp": "2026-12-08T10:00:00+02:00",
            "priority": "Medium"}
    base.update(kwargs)
    return base


def test_same_complaint_merges():
    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش من امبارح")
    child = _item(id="B", reporter_id="r2", timestamp="2026-12-08T14:00:00+02:00",
                  text="ماسورة مياه مكسورة في شارع الجيش من يومين")
    assert check_duplicate(child, [parent])["is_duplicate"] is True


def test_numbers_are_a_hard_veto():
    parent = _item(category="Road Damage", text="فيه حفرة بعمق 2 متر في الشارع")
    child = _item(id="B", category="Road Damage", text="فيه حفرة بعمق 5 متر في الشارع")
    assert check_duplicate(child, [parent])["is_duplicate"] is False


def test_arabic_indic_digits_match_ascii():
    parent = _item(category="Open Drains", text="البلاعة مفتوحة من 3 ايام")
    child = _item(id="B", category="Open Drains", text="بلاعه مفتوحه من ٣ أيام")
    assert check_duplicate(child, [parent])["is_duplicate"] is True


def test_different_fault_does_not_merge():
    parent = _item(category="Garbage Overflow", text="الزبالة متراكمة عند باب المدرسة")
    child = _item(id="B", category="Garbage Overflow",
                  text="ماسورة مية بتخر عند باب المدرسة")
    assert check_duplicate(child, [parent])["is_duplicate"] is False


def test_same_reporter_is_flagged():
    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش من امبارح")
    child = _item(id="B", reporter_id="r1", timestamp="2026-12-08T11:00:00+02:00",
                  text="ماسورة مية مكسورة شارع الجيش")
    result = check_duplicate(child, [parent])
    assert result["is_duplicate"] is True
    assert result["same_reporter_spam"] is True


def test_escalation_with_many_reporters():
    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش",
                   reporter_ids=["r1", "r2", "r3"])
    child = _item(id="B", reporter_id="r4", text="ماسورة مياه مكسورة في شارع الجيش")
    result = check_duplicate(child, [parent])
    assert result["is_duplicate"] is True
    assert result["new_priority"] == "High"
    assert result["priority_escalated"] is True


def test_closed_complaint_is_ignored():
    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش", status="Closed")
    child = _item(id="B", text="ماسورة مياه مكسورة في شارع الجيش")
    assert check_duplicate(child, [parent])["is_duplicate"] is False


def test_unknown_category_is_out_of_scope():
    parent = _item(text="فيه ماسورة مية مكسورة")
    child = _item(id="B", category="كهرباء المنزل", text="فيه ماسورة مية مكسورة")
    result = check_duplicate(child, [parent])
    assert result["out_of_scope"] is True
    assert result["is_duplicate"] is False


def test_direct_danger_is_narrow():
    assert direct_danger("سلك مكشوف جنب البيت") is True
    assert direct_danger("الإنارة ضعيفة في الشارع") is False


@pytest.mark.parametrize("start,reporters,expected", [
    ("Low", 3, "Medium"),
    ("Medium", 3, "High"),
    ("Low", 6, "High"),
    ("Medium", 6, "High"),
    ("Low", 12, "High"),
    ("Medium", 12, "High"),
    ("High", 12, "High"),
])
def test_escalation_ladder(start, reporters, expected):
    assert escalate_priority(start, reporters)[0] == expected


def test_more_reporters_never_escalate_less():
    order = {"Low": 0, "Medium": 1, "High": 2}
    for start in ("Low", "Medium", "High"):
        levels = [order[escalate_priority(start, n)[0]] for n in (0, 1, 2, 3, 6, 12)]
        assert levels == sorted(levels), (start, levels)


def test_escalation_steps_are_monotonic():
    assert escalation_steps(0) == 0
    assert escalation_steps(2) == 0
    assert escalation_steps(3) == 1
    assert escalation_steps(6) == 2
    assert escalation_steps(12) == 2


def test_six_reporters_reach_high_from_low():
    parent = _item(priority="Low", text="فيه ماسورة مية مكسورة في شارع الجيش",
                   reporter_ids=["r1", "r2", "r3", "r4", "r5"])
    child = _item(id="B", reporter_id="r6", priority="Low",
                  text="ماسورة مياه مكسورة في شارع الجيش")
    result = check_duplicate(child, [parent])
    assert result["is_duplicate"] is True
    assert result["verified_reporter_count"] == 6
    assert result["new_priority"] == "High"
    assert result["priority_escalated"] is True


def test_twelve_reporters_do_not_lower_a_high_priority():
    parent = _item(priority="High", text="فيه ماسورة مية مكسورة في شارع الجيش",
                   reporter_ids=[f"r{i}" for i in range(11)])
    child = _item(id="B", reporter_id="r12", priority="High",
                  text="ماسورة مياه مكسورة في شارع الجيش")
    result = check_duplicate(child, [parent])
    assert result["new_priority"] == "High"
    assert result["priority_escalated"] is False


# ------------------------------------------------------------ v10 additions
@pytest.mark.parametrize("text", [
    "مفيش بلاعة مفتوحة قدام المدرسة، اتغطت الشهر اللي فات",
    "البلاعة مش مفتوحة",
    "مفيش حفرة كبيرة في الشارع",
    "السلك مش مكشوف خلاص",
])
def test_direct_danger_respects_negation(text):
    assert direct_danger(text) is False


@pytest.mark.parametrize("text", [
    "بلاعة مفتوحة قدام المدرسة",
    "عمود نور مايل على الرصيف",
    "فيه حفرة كبيرة في نص الشارع",
])
def test_direct_danger_still_fires_on_a_real_hazard(text):
    assert direct_danger(text) is True


def test_a_negated_hazard_does_not_raise_the_priority():
    import app as service
    result = service.engine.analyze("مفيش بلاعة مفتوحة قدام المدرسة خلاص اتغطت، بس الزبالة متراكمة")
    assert result["hazard_evidence"] is False


@pytest.mark.parametrize("text,department", [
    ("ماسورة غاز مكسورة في الشارع", "شركة الغاز"),
    ("انكسرت ماسورة الغاز في الشارع الرئيسي", "شركة الغاز"),
    ("انكسرت اسطوانة الغاز جوه الشقة", "الحماية المدنية"),
])
def test_a_broken_gas_pipe_is_an_emergency(text, department):
    result = analyze(text)
    assert result.fired is True
    assert "gas" in result.kinds
    assert result.department == department


def test_a_broken_water_pipe_is_not_a_gas_emergency():
    assert analyze("ماسورة مياه مكسورة في الشارع").fired is False


def test_different_districts_never_merge():
    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش", district="مدينة نصر")
    child = _item(id="B", reporter_id="r2", text="ماسورة مياه مكسورة في شارع الجيش",
                  district="المعادي")
    result = check_duplicate(child, [parent])
    assert result["is_duplicate"] is False
    assert result["district_blocked"] == 1
    assert "منطقة مختلفة" in result["reason"]


def test_same_district_still_merges():
    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش", district="مدينة نصر")
    child = _item(id="B", reporter_id="r2", text="ماسورة مياه مكسورة في شارع الجيش",
                  district="مدينة نصر ")
    assert check_duplicate(child, [parent])["is_duplicate"] is True


@pytest.mark.parametrize("parent_district,child_district", [
    ("مدينة نصر", None),
    (None, "المعادي"),
    (None, None),
    ("", "المعادي"),
])
def test_a_missing_district_keeps_v9_behaviour(parent_district, child_district):
    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش", district=parent_district)
    child = _item(id="B", reporter_id="r2", text="ماسورة مياه مكسورة في شارع الجيش",
                  district=child_district)
    result = check_duplicate(child, [parent])
    assert result["is_duplicate"] is True
    assert result["district_blocked"] == 0


def test_the_district_guard_never_creates_a_merge():
    parent = _item(category="Garbage Overflow", district="مدينة نصر",
                   text="الزبالة متراكمة عند باب المدرسة")
    child = _item(id="B", category="Garbage Overflow", district="مدينة نصر",
                  text="ماسورة مية بتخر عند باب المدرسة")
    assert check_duplicate(child, [parent])["is_duplicate"] is False


def test_the_district_guard_never_reads_coordinates():
    import inspect
    from khidmaty import duplicate as dup
    source = inspect.getsource(dup)
    for forbidden in ("gps", "latitude", "longitude", "haversine", "distance_km"):
        assert forbidden not in source.lower().replace("no gps", "").replace("never reads gps", "")


# ------------------------------------------------------------ v10.1 additions
@pytest.mark.parametrize("text", [
    "ماسورة الغاز مش مكسورة",
    "ماسورة الغاز مش مكسورة ومفيش ريحة غاز خالص",
    "انابيب الغاز مش مكسورة، الكلام على الرصيف بس",
])
def test_a_negated_break_does_not_fire_the_gas_gate(text):
    result = analyze(text)
    assert result.fired is False, result.kinds


def test_the_gas_break_still_fires_when_it_is_not_negated():
    result = analyze("ماسورة الغاز مكسورة")
    assert result.fired is True
    assert "gas" in result.kinds
    assert result.department == "شركة الغاز"


def test_gas_negation_does_not_leak_into_a_second_clause():
    result = analyze("ماسورة الغاز مش مكسورة، بس فيه تسريب غاز من الاسطوانة جوه الشقة")
    assert result.fired is True
    assert "gas" in result.kinds


def test_the_district_guard_flag_is_read_from_config(monkeypatch):
    import config

    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش", district="مدينة نصر")
    child = _item(id="B", reporter_id="r2", text="ماسورة مياه مكسورة في شارع الجيش",
                  district="المعادي")

    monkeypatch.setattr(config, "DISTRICT_GUARD_ENABLED", True)
    guard_on = check_duplicate(child, [parent])
    assert guard_on["district_guard"] is True
    assert guard_on["is_duplicate"] is False
    assert guard_on["district_blocked"] == 1

    monkeypatch.setattr(config, "DISTRICT_GUARD_ENABLED", False)
    guard_off = check_duplicate(child, [parent])
    assert guard_off["district_guard"] is False
    assert guard_off["is_duplicate"] is True
    assert guard_off["district_blocked"] == 0


def test_an_explicit_parameter_beats_the_config_flag(monkeypatch):
    import config

    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش", district="مدينة نصر")
    child = _item(id="B", reporter_id="r2", text="ماسورة مياه مكسورة في شارع الجيش",
                  district="المعادي")

    monkeypatch.setattr(config, "DISTRICT_GUARD_ENABLED", True)
    assert check_duplicate(child, [parent], district_guard=False)["is_duplicate"] is True

    monkeypatch.setattr(config, "DISTRICT_GUARD_ENABLED", False)
    assert check_duplicate(child, [parent], district_guard=True)["is_duplicate"] is False


def test_an_open_complaint_with_no_timestamp_is_compared_not_skipped():
    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش")
    parent.pop("timestamp")
    child = _item(id="B", reporter_id="r2", text="ماسورة مياه مكسورة في شارع الجيش")

    result = check_duplicate(child, [parent])
    assert result["is_duplicate"] is True
    assert result["parent_has_no_time"] is True
    assert result["hours_since_parent"] == 0.0
    assert result["skipped_no_time"] == 1
    assert result["no_time_compared"] == 1
    assert "من غير وقت" in result["match_reason"]


def test_created_at_alone_is_still_a_time():
    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش")
    parent.pop("timestamp")
    parent["created_at"] = "2026-12-08T10:00:00+02:00"
    child = _item(id="B", reporter_id="r2", text="ماسورة مياه مكسورة في شارع الجيش",
                  timestamp="2026-12-08T12:00:00+02:00")
    result = check_duplicate(child, [parent])
    assert result["is_duplicate"] is True
    assert result["parent_has_no_time"] is False
    assert result["hours_since_parent"] == 2.0


def test_a_no_time_complaint_still_has_to_match_the_text():
    parent = _item(category="Garbage Overflow", text="الزبالة متراكمة عند باب المدرسة")
    parent.pop("timestamp")
    child = _item(id="B", category="Garbage Overflow", reporter_id="r2",
                  text="ماسورة مية بتخر عند باب المدرسة")
    assert check_duplicate(child, [parent])["is_duplicate"] is False


def test_a_closed_complaint_with_no_time_is_still_ignored():
    parent = _item(text="فيه ماسورة مية مكسورة في شارع الجيش", status="Closed")
    parent.pop("timestamp")
    child = _item(id="B", reporter_id="r2", text="ماسورة مياه مكسورة في شارع الجيش")
    assert check_duplicate(child, [parent])["is_duplicate"] is False
