"""Build reports/khidmaty_v10_report.pdf from the measured numbers.

Run after train_models.py:  python tools/build_report.py
"""
import json
from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

import sys  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
META = json.loads((ROOT / "artifacts" / "meta.json").read_text(encoding="utf-8"))

pdfmetrics.registerFont(TTFont("Naskh", "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"))
pdfmetrics.registerFont(TTFont("NaskhBold", "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf"))

styles = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=styles["BodyText"], fontName="Helvetica",
                      fontSize=9.7, leading=13.6, spaceAfter=5, alignment=TA_LEFT)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.4, leading=11.2)
H1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="Helvetica-Bold",
                    fontSize=15, leading=19, spaceBefore=14, spaceAfter=6,
                    textColor=colors.HexColor("#123a5c"), keepWithNext=True)
H2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="Helvetica-Bold",
                    fontSize=11.4, leading=15, spaceBefore=10, spaceAfter=4,
                    textColor=colors.HexColor("#1f5f8b"), keepWithNext=True)
TITLE = ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold",
                       fontSize=20, leading=24, spaceAfter=4)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=10.5, textColor=colors.HexColor("#555555"),
                     spaceAfter=14)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.1, leading=10.4, spaceAfter=0)
CELLAR = ParagraphStyle("cellar", parent=CELL, fontName="Naskh", alignment=TA_RIGHT)
CODE = ParagraphStyle("code", parent=BODY, fontName="Courier", fontSize=8.0, leading=10.6,
                      backColor=colors.HexColor("#f4f6f8"), borderPadding=5)


def A(text: str) -> str:
    """Inline Arabic inside an English paragraph."""
    return f'<font name="Naskh">{get_display(arabic_reshaper.reshape(text))}</font>'


def ar_para(text: str) -> Paragraph:
    return Paragraph(get_display(arabic_reshaper.reshape(text)), CELLAR)


def P(text: str) -> Paragraph:
    return Paragraph(text, BODY)


def S(text: str) -> Paragraph:
    return Paragraph(text, SMALL)


def bullets(items):
    return [Paragraph(f"&bull; {item}", BODY) for item in items]


def table(rows, widths, header=True, arabic_cols=()):
    data = []
    for r_i, row in enumerate(rows):
        cells = []
        for c_i, cell in enumerate(row):
            if isinstance(cell, str):
                if r_i > 0 and c_i in arabic_cols:
                    cells.append(Paragraph(get_display(arabic_reshaper.reshape(cell)), CELLAR))
                else:
                    cells.append(Paragraph(cell, CELL))
            else:
                cells.append(cell)
        data.append(cells)
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d3dc")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef4")),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


# ------------------------------------------------------------------- numbers
cat = METRICS["category"]
pri = METRICS["priority"]
oos = METRICS["oos_gate"]
gate = METRICS["emergency_gate"]
gate_set = gate["emergency_set"]
dup = METRICS["duplicates"]
e2e = METRICS["end_to_end"]
pr = METRICS["priority_with_rules"]
env = META["environment"]
from khidmaty.duplicate import escalate_priority  # noqa: E402  (ladder table below)

_EMERGENCY_AR = {"fire": "حريق", "smoke": "دخان", "gas": "غاز",
                 "electrical": "كهرباء", "trapped": "احتجاز", "collapse": "انهيار"}


def review_label(reason: str) -> str:
    label = " ".join(reason.split())
    if label.startswith("طوارئ") and ":" in label:
        kinds = [k.strip() for k in label.split(":", 1)[1].split(",") if k.strip()]
        return "طوارئ " + " و ".join(_EMERGENCY_AR.get(k, k) for k in kinds)
    return label


story = []
story.append(Paragraph("Khidmaty AI v10.1: the four fixes, applied and measured", TITLE))
story.append(Paragraph("9 December 2026 &nbsp;|&nbsp; v10 with the four defects you found fixed: the district guard on "
                       "/analyze-text/, a voice route that cannot freeze the server, gas negation, and an open "
                       "complaint with no timestamp", SUB))

story.append(Paragraph("1. What v10.1 is", H1))
story.append(P(
    "This folder is v10 with the four defects you found in it fixed, and nothing else. The models are untouched: "
    "artifacts/ is the v10 build, so meta.json still says 10.0.0 and /health reports that as "
    "<font face='Courier'>model_version</font> while the service reports 10.1.0. No new feature, no new model, and "
    "nothing here touches your Azure app or your GitHub."))
story.append(P(
    "How findings are marked. <b>[ran]</b> means I executed it on this machine and the number is what came back. "
    "<b>[read]</b> means it comes from reading your files, and I did not re-run it. Every number in the tables "
    "below is [ran]."))
story.append(P(
    "The one thing that is bigger than a five-line edit: your models were trained on Python 3.10 and the App "
    "Service runs 3.12. You asked me to retrain on 3.12 if I could get it, so I did: this build was trained on "
    "Python 3.12.16, and the pins in requirements.txt are that environment. Every measured number came back "
    "identical, which is the evidence that the retrain was a no-op for the models."))

story.append(Paragraph("2. What v10 had already changed", H1))
story.append(P(
    "v10 was v9 with your five final edits: open by default, a smaller requirements file, the voice route, two "
    "rule fixes and the district guard. That work is unchanged in v10.1 and is listed here so this report still "
    "explains the whole build."))
story.append(table([
    ["#", "v9", "v10", "How you can check it"],
    ["1", "SERVICE_TOKEN was mandatory (503 without it), /docs was off, / returned 404, /predict read only text",
     "open by default (ALLOW_UNAUTHENTICATED=1), /docs on, GET / returns a status payload, /predict accepts text "
     "or complaint_text; the token path is one app setting away",
     "test_service_is_open_by_default, test_docs_are_on_by_default, test_root_answers_instead_of_404, "
     "test_predict_accepts_complaint_text, plus a real server run with a token and without one"],
    ["2", "requirements.txt was the full pip-freeze of the training machine: 48 pins, including pytest, pandas, "
          "openpyxl, tomli, and packages that only exist on Python 3.10",
     "the serving set only: 26 pins, still the exact versions that pickled artifacts/, on Python 3.12",
     "test_requirements_is_the_serving_set_only and a fresh 3.12 environment built from the file alone, where "
     "the service started and answered"],
    ["3", "voice was a notebook, and /analyze-voice was deleted in v8",
     "POST /analyze-voice/ takes an audio upload, transcribes it through Groq, and runs the same analysis. It "
     "needs GROQ_API_KEY; with no key it answers 503 with a clear message and never fails at import",
     "three tests: no key, wrong suffix, and a stubbed transcript that reaches the emergency gate; plus a real "
     "server call with a fake key, which Groq refused with 401 and the service reported as a clean 502"],
    ["4", "direct_danger read the whole text as one bag of tokens, so " + A("مفيش بلاعة مفتوحة") + " raised the "
          "priority; the gas words had no term for a broken pipe",
     "clause-scoped negation, the same rule the gate uses, and " + A("مكسوره") + ", " + A("مكسور") + ", "
     + A("انكسرت") + ", " + A("اتكسرت") + ", " + A("انكسر") + " added to the gas danger words",
     "test_direct_danger_respects_negation, test_a_broken_gas_pipe_is_an_emergency, and the whole Emergency_Test_Set "
     "still at 44/44 with 26/26 departments"],
    ["5", "two identical complaints from two different districts merged, because nothing in the text separated them",
     "if the backend sends a district on BOTH complaints and the two differ, the pair is not merged. Missing on "
     "either side: exactly the v9 behaviour, no error. No GPS, no coordinates",
     "four unit tests (different, same, missing on either side, same district but different fault) and an endpoint "
     "test through /check-duplicate/"],
], widths=[0.8 * cm, 4.3 * cm, 4.9 * cm, 6.8 * cm]))
story.append(Spacer(1, 5))
story.append(P(
    "Also removed, as you asked: the two placeholder URL lines in config.py (<font face='Courier'>NLP_API_URL</font> "
    "and <font face='Courier'>VOICE_API_URL</font>). Nothing in the code ever read them, and a test now fails if a "
    "REPLACE-ME line comes back."))

story.append(Paragraph("3. The four fixes in v10.1", H1))
story.append(P(
    "You ran the code and found four real defects. None of them stopped the server from starting, which is why "
    "each one is worth a row: every one of them is silent until the right request arrives."))
story.append(table([
    ["#", "What was wrong in v10", "What v10.1 does", "How you can check it"],
    ["1", "/analyze-text/ had no district field, so the district guard worked on /check-duplicate/ only; it took "
          "neither complaint_text nor the letter check /predict makes",
     "AnalyzeTextRequest takes an optional district and passes it into the new complaint, accepts text or "
     "complaint_text, and refuses a text with no letters exactly like /predict",
     "test_analyze_text_applies_the_district_guard, test_analyze_text_accepts_complaint_text, "
     "test_analyze_text_rejects_a_text_without_letters, and a real server run"],
    ["2", "analyze_voice was async but called the blocking requests.post, so with --workers 1 one upload froze "
          "every other request until Groq answered; the content type sent to Groq was hardcoded audio/ogg for "
          "every file",
     "the route is a plain def, so FastAPI runs it in its thread pool, and it reads the upload with "
     "file.file.read(); the content type now comes from the file name, with application/octet-stream as the "
     "fallback; the accepted suffixes are only the nine Groq documents",
     "the measurement below on a real server, plus four tests: the route is not a coroutine, the helper maps "
     "each suffix, an .opus upload is refused here, and transcribe_groq sends audio/wav for a .wav"],
    ["3", "the gas path looked for a negator only before the gas word, so " + A("ماسورة الغاز مش مكسورة") +
          " fired the gate",
     "the danger marker is judged like any hazard word: a negator in the three tokens before it cancels it, "
     "inside the same clause",
     "three negation tests, a second-clause test, and your Emergency_Test_Set still at 44/44 with 26/26"],
    ["4", "an open complaint with no timestamp or created_at was dropped before comparison: counted in "
          "skipped_no_time and never matched",
     "it is compared at hours = 0.0 and still counted (skipped_no_time, plus no_time_compared); the response "
     "says parent_has_no_time when that complaint is the one that matched",
     "three tests: it matches, created_at alone still counts as a time, and a no-time complaint still has to "
     "match the text"],
], widths=[0.8 * cm, 4.6 * cm, 5.2 * cm, 6.2 * cm]))
story.append(Spacer(1, 4))
story.append(P(
    "Nothing else moved: no CORS, no caching, no rate limiting, no security middleware. The backend team owns "
    "that, and you asked us to stay out of it."))

story.append(Paragraph("The voice route, measured on a real server", H2))
story.append(P(
    "This is the fix that is hard to believe without a number, so here is the number. A local stand-in for Groq "
    "that sleeps four seconds, one uvicorn process with --workers 1, a voice upload in flight, and a /predict call "
    "made 0.7 s later [ran]:"))
story.append(table([["Build", "/analyze-voice/ against the 4 s stand-in", "/predict, sent 0.7 s later"],
                    ["v10 (async def)", "502 after 4.03 s",
                     "answered after <b>3.34 s</b>: the whole server was frozen"],
                    ["v10.1 (plain def)", "502 after 4.07 s", "answered after <b>0.0065 s</b>"]],
                   widths=[3.4 * cm, 6.3 * cm, 7.1 * cm]))
story.append(Spacer(1, 4))
story.append(P(
    "Both runs hit the same stand-in with the same fake key and both returned the same 502. The only difference "
    "is the route shape. What this does not prove is Groq's own latency: the stand-in is mine, at four seconds, "
    "and a real transcription is a second or two."))

story.append(Paragraph("The gas negation, as input and output", H2))
story.append(table([["Input", "v10", "v10.1"],
                    [ar_para("ماسورة الغاز مش مكسورة"), "gate fires, kind gas, gas company", "gate quiet"],
                    [ar_para("ماسورة الغاز مش مكسورة ومفيش ريحة غاز"), "gate fires", "gate quiet"],
                    [ar_para("ماسورة الغاز مش مكسورة، بس فيه تسريب غاز من الاسطوانة"), "gate fires",
                     "gate fires: the second clause is its own clause"],
                    [ar_para("ماسورة الغاز مكسورة"), "gate fires, gas company",
                     "gate fires, still the gas company"]],
                   widths=[6.4 * cm, 5.2 * cm, 5.2 * cm]))

story.append(Paragraph("The district and the missing timestamp", H2))
story.append(table([["Request", "v10", "v10.1"],
                    ["/analyze-text/ with district " + A("المعادي") + " against an open complaint in " +
                     A("مدينة نصر"), "no district field, so the pair merged", "not merged, district_blocked 1"],
                    ["/analyze-text/ with complaint_text only", "422, text was required", "200, analysed"],
                    ["/analyze-text/ with text " + A("12345"), "200, analysed a string with no letters", "422"],
                    ["DISTRICT_GUARD_ENABLED = False in config.py", "no effect: nothing read it",
                     "the veto is off, and the response says district_guard false"],
                    ["An open complaint with no timestamp",
                     "skipped: never compared, skipped_no_time 1",
                     "compared at 0 hours, merged, parent_has_no_time true, skipped_no_time 1"]],
                   widths=[6.6 * cm, 5.1 * cm, 5.1 * cm]))
story.append(Spacer(1, 4))
story.append(P(
    "One consequence worth saying out loud: dropping the formats Groq does not document means an .opus upload is "
    "now refused with a 415 that lists the supported ones, instead of being accepted and then failing at Groq. "
    "WhatsApp's .ogg voice note is the supported path; an .opus file is the same Ogg container, so renaming it to "
    ".ogg or converting it with ffmpeg is enough."))

story.append(Paragraph("4. The environment, and why it matters", H1))
story.append(P(
    "The v9 defect you were told about was artifacts pickled by one scikit-learn and served by another. v10 keeps "
    "that guard and closes the remaining gap: the interpreter itself. Your training machine is 3.10, the App "
    "Service is 3.12, and a pipeline pickled on 3.10 is not a thing to ship to 3.12 if you can avoid it."))
story.append(table([["", "artifacts/meta.json", "this interpreter"],
                    ["Python", env["python"], "3.12.16"],
                    ["scikit-learn", env["scikit-learn"], "1.7.2"],
                    ["numpy", env["numpy"], "2.5.5"],
                    ["scipy", env["scipy"], "1.18.1"],
                    ["joblib", env["joblib"], "1.6.0"]],
                   widths=[4.2 * cm, 6.1 * cm, 6.1 * cm]))
story.append(Spacer(1, 5))
story.append(P(
    "The guard still refuses to serve when scikit-learn differs, and now also <i>warns</i> when only the Python "
    "minor version differs: a warning, not a refusal, because a pipeline survives that while a sklearn mismatch "
    "does not. /health reports both sides: <font face='Courier'>python_running</font> and "
    "<font face='Courier'>python_artifacts</font>."))
story.append(P(
    "On the requirements file: 26 lines instead of 48, and every line is still the version installed when the "
    ".joblib files were written. What came out is what nothing imports: pytest, pluggy, iniconfig, pandas, "
    "openpyxl, et-xmlfile, python-dateutil, pytz, tomli, pygments, httpx, and the uvicorn [standard] extras. "
    "Training and the tests still need four of them, and the file's header says so."))
story.append(Paragraph(
    "pip install -r requirements.txt &nbsp;&nbsp;# 26 pins, the serving set<br/>"
    "pip install pandas openpyxl pytest httpx &nbsp;&nbsp;# only to retrain or to run the tests<br/>"
    "python -m pytest tests -q &nbsp;&nbsp;# 127 checks, no network", CODE))

story.append(Paragraph("5. The measured numbers", H1))
story.append(P(
    "The models are untouched, so the numbers are the v9 numbers, re-measured on 3.12 for v10 and re-measured "
    "again here with the v10.1 rules in place. Every row came back identical, including the 44/44 emergency "
    "sheet, the 216/216 duplicate pairs and the 12.96% review rate: the gas negation and the timestamp change "
    "move no measured row, which is what a narrow fix should do."))
story.append(table([["Measure", "Result", "v9"],
                    ["Category accuracy, 216 held-out rows", f"{cat['accuracy']*100:.2f}%", "same"],
                    ["Category macro F1", f"{cat['macro_f1']*100:.2f}%", "same"],
                    ["Priority accuracy, 216 held-out rows", f"{pri['accuracy']*100:.2f}%", "same"],
                    ["Priority macro F1", f"{pri['macro_f1']*100:.2f}%", "same"],
                    ["Emergency gate, your 44-row sheet", f"{gate_set['passed']} / {gate_set['total']}", "same"],
                    ["Department on the rows that fire",
                     f"{gate_set['department_correct']} / {gate_set['department_total']}", "same"],
                    ["Gate false alarms, training / test",
                     f"{gate['false_fire_on_train']['fired']} rows ({gate['false_fire_on_train']['rate']*100:.1f}%) / "
                     f"{gate['false_fire_on_test']['fired']} rows ({gate['false_fire_on_test']['rate']*100:.1f}%)",
                     "same"],
                    ["Out-of-scope caught, grouped CV", f"{oos['cv_oos_caught']*100:.0f}% at "
                     f"{oos['cv_valid_rejected']*100:.1f}% false rejection", "same"],
                    ["Out-of-scope rows dispatched end to end",
                     f"{e2e['oos_dispatched']} of {e2e['oos_rows']}", "same"],
                    ["Review rate, 216 valid rows",
                     f"{e2e['valid_review_rate']*100:.2f}% ({e2e['valid_sent_to_review']})", "same"],
                    ["Duplicates merged / false merges",
                     f"{dup['recall_on_perturbed_pairs']*100:.0f}% of {dup['perturbed_pairs']} / "
                     f"{dup['false_merge_rate']*100:.0f}% of {dup['negative_pairs']}", "same"],
                    ["Priority with the gate and hazard rule in front",
                     f"{pr['with_gate_and_hazard_rule']*100:.2f}% ({pr['rows_changed_by_rules']} rows changed)", "same"],
                    ["Tests", "127 passing", "103"]],
                   widths=[7.6 * cm, 6.2 * cm, 2.6 * cm]))
story.append(Spacer(1, 5))
story.append(P(
    "Two of those rows deserve a note. The gate false alarms did not move even though the gas vocabulary grew: "
    "the added words only fire when a gas word is in the same clause, and no row in your sheets has a broken gas "
    "pipe marked as SHOULD_NOT_FIRE. And the review rate did not move because the two review thresholds you asked "
    "me to leave alone are untouched, including " + A("صيغة الطلب") + " at 0.35."))

story.append(Paragraph("6. The two rule fixes from v10, before and after", H1))
story.append(P(
    "These were v10's two behaviour changes. Here they are as inputs and outputs rather than as prose. Every "
    "line was executed on this machine."))
story.append(table([["Input", "v9", "v10", "Why"],
                    [ar_para("مفيش بلاعة مفتوحة"), "hazard = True, priority to High",
                     "hazard = False, model priority",
                     "full sentence: \"no open manhole, it was covered last month\". A negator in the three "
                     "tokens before the hazard now cancels it, inside the clause"],
                    [ar_para("البلاعة مش مفتوحة"), "True", "False", "same rule, with the marker negated"],
                    [ar_para("بلاعة مفتوحة"), "True", "True", "a real hazard still raises the priority"],
                    [ar_para("ماسورة غاز مكسورة"), "gate quiet: no leak word in the clause",
                     "gate fires, kind gas, routed to the gas company",
                     "the break is the danger; a gas pipe in the street is the gas company's job"],
                    [ar_para("اسطوانة الغاز اتكسرت"), "gate quiet", "gate fires, kind gas, civil protection",
                     "a cylinder inside a flat is civil protection"],
                    [ar_para("ماسورة مياه مكسورة"), "no fire", "no fire",
                     "the new words only count next to a gas word"]],
                   widths=[4.4 * cm, 3.6 * cm, 4.4 * cm, 4.5 * cm]))
story.append(Spacer(1, 5))
story.append(P(
    "One thing I did not change, because it is your routing rule and your sheet expects it: a gas pipe is routed "
    "by address, not by place. If the complaint says " + A("ماسورة") + ", it goes to " + A("شركة الغاز") +
    " even when the pipe is inside a flat. Your Emergency_Test_Set is 26 of 26 on exactly that rule. If you would "
    "rather send an in-flat pipe to civil protection, that is a one-line change in "
    "<font face='Courier'>route_department</font>, and it would need a new measurement."))

story.append(Paragraph("7. Duplicates: the district guard", H1))
story.append(P(
    "The guard is a veto and only a veto. It can stop a merge; it can never cause one, and it never adds a "
    "location signal to the matcher. The four cases, all tested:"))
story.append(table([["New complaint", "Open complaint", "v10 decision"],
                    ["district = " + A("المعادي"), "district = " + A("مدينة نصر"),
                     "never merged, and the reason says how many candidates were skipped for it"],
                    ["district = " + A("مدينة نصر"), "district = " + A("مدينة نصر"),
                     "merged as before (whitespace and spelling normalised)"],
                    ["district missing", "district = " + A("مدينة نصر"), "merged as before, no error"],
                    ["district = " + A("مدينة نصر"), "different fault, same district",
                     "not merged: the text still decides"]],
                   widths=[5.6 * cm, 5.6 * cm, 5.2 * cm]))
story.append(Spacer(1, 5))
story.append(P(
    "The measured duplicate numbers are unchanged (216 of 216 differently-spelled pairs merged, 0 of 108 false "
    "merges) because that test set sends no districts at all: with the field absent the engine behaves exactly as "
    "it did in v9. That is the point of the guard: nothing improves, and one class of wrong merge becomes "
    "impossible. The response also carries <font face='Courier'>district_blocked</font> so the backend can see it "
    "happen."))

story.append(Paragraph("8. Voice as an endpoint", H1))
story.append(P(
    "POST /analyze-voice/ takes one file, writes it to a temporary file, sends it to Groq's Whisper "
    "(<font face='Courier'>whisper-large-v3-turbo</font>), applies the same correction table the notebook uses, "
    "and runs the transcript through the same engine as /predict. The notebook itself is unchanged, as you asked."))
story.append(table([["Situation", "What the route does"],
                    ["GROQ_API_KEY missing", "503 with a message naming the setting and where to put it in Azure"],
                    ["KHIDMATY_ENABLE_VOICE=0", "503 saying the route is switched off"],
                    ["Suffix not in the allowed list", "415 listing the allowed suffixes"],
                    ["Empty file / over 20 MB", "400 / 413"],
                    ["Groq rejects the key", "502 with Groq's own reason, and the service keeps running"],
                    ["Transcript empty", "422 asking for a clearer recording"],
                    ["Success", "200 with raw transcript, corrected transcript, the text, and the full analysis"]],
                   widths=[6.0 * cm, 10.5 * cm]))
story.append(Spacer(1, 5))
story.append(P(
    "What I actually ran [ran]: a real uvicorn server with no key, an upload of random bytes with an .ogg name, "
    "and the answer was 503 with the message above. Then the same server with a deliberately fake key: the upload "
    "reached api.groq.com, Groq answered 401, and the service returned 502 with that reason and stayed up. An "
    ".opus upload now stops at the route with a 415 that lists the supported formats. The success path is covered "
    "by a test that stubs the transcriber and checks that the transcript reaches the emergency gate and comes "
    "back with a department. I did not send a real recording to Groq: no key of yours is in this environment, and "
    "I would not use one without you asking."))
story.append(P(
    "The cost of that choice is a dependency you should know about: voice now needs a working key and a network "
    "round trip on every call. If the key expires, /predict keeps working and only /analyze-voice/ answers 503. "
    "/health reports <font face='Courier'>voice_enabled</font> and <font face='Courier'>groq_key_present</font> "
    "so you can see it in one request."))

story.append(Paragraph("9. What I ran on a real server", H1))
story.append(P(
    "The tests run the app object in-process. This table is a real uvicorn process, started from a fresh Python "
    "3.12 environment built only from requirements.txt, then called with curl [ran]. It is here because "
    "\"the tests pass\" and \"the service answers\" are two different claims."))
story.append(table([["Request", "Answer"],
                    ["GET /", "200, status ok, version 10.1.0, model_version 10.0.0, docs /docs, auth_required "
                               "false, voice_enabled false, six endpoints listed"],
                    ["GET /health", "200, status ok, models_loaded true, sklearn 1.7.2 on both sides, python "
                                    "3.12.16 on both sides, out_of_scope 0.2 from artifacts/meta.json, probe "
                                    "Water Leakage"],
                    ["GET /docs and /openapi.json", "200 and 200, no setting needed, six documented paths"],
                    ["POST /predict {text}", "200, Water Leakage, Medium, water authority, emergency not fired"],
                    ["POST /predict {complaint_text}", "200, Garbage Overflow, Medium, cleaning authority"],
                    ["POST /predict {text: 12345}", "422, " + A("النص لا يحتوي على حروف")],
                    ["POST /predict, " + A("ماسورة الغاز مش مكسورة"),
                     "200, emergency fired <b>false</b> (v10 fired it)"],
                    ["POST /predict, " + A("ماسورة الغاز مكسورة في الشارع الرئيسي"),
                     "200, emergency fired true, kind gas, " + A("شركة الغاز") + ", priority High"],
                    ["POST /analyze-text/ with district " + A("المعادي") + " against " + A("مدينة نصر"),
                     "200, not a duplicate, district_blocked 1, district_guard true"],
                    ["POST /analyze-text/ {complaint_text}", "200, analysed (v10: 422)"],
                    ["POST /analyze-text/ {text: 12345}", "422, the same message as /predict"],
                    ["POST /check-duplicate/, open complaint with no timestamp",
                     "200, duplicate true, parent_has_no_time true, hours_since_parent 0.0, skipped_no_time 1"],
                    ["POST /analyze-voice/, no key", "503, message naming GROQ_API_KEY and where to set it"],
                    ["POST /analyze-voice/, .opus with a key set",
                     "415 listing the nine supported suffixes"],
                    ["POST /analyze-voice/, .ogg with a fake key",
                     "502 with Groq's own 401 from api.groq.com; /predict answered 200 straight after"],
                    ["POST /predict while a voice upload is in flight",
                     "200 in <b>6.5 ms</b> (v10: 3.34 s, the server frozen)"],
                    ["POST /predict, ALLOW_UNAUTHENTICATED=0", "401 without the header, 401 with a wrong token, "
                                                               "200 with the right one"]],
                   widths=[6.4 * cm, 10.1 * cm]))

story.append(Paragraph("10. Open by default, and how to close it again", H1))
story.append(P(
    "v10.1 answers with no token, as v10 did. That is what you asked for and it is what makes the demo work from "
    "a phone browser, but it is worth saying plainly: while ALLOW_UNAUTHENTICATED=1, anyone who learns the URL can "
    "post complaints to it and read the docs. The token path is intact and tested, and turning it on is two app "
    "settings, not a code change:"))
story.append(Paragraph(
    "ALLOW_UNAUTHENTICATED=0 &nbsp;&nbsp;# every request must then carry X-Service-Token<br/>"
    "SERVICE_TOKEN=&lt;long random string&gt;<br/>"
    "KHIDMATY_ENABLE_DOCS=0 &nbsp;&nbsp;# if you also want the schema closed after the demo", CODE))
story.append(P(
    "With those set, a request without the header gets 401, a wrong token gets 401, and an empty SERVICE_TOKEN "
    "gets 503 rather than silently accepting everything. I ran that too: same server, token on, 401 without the "
    "header, 200 with it."))

story.append(Paragraph("11. Deploy checklist", H1))
story.append(table([["Where", "Setting", "Value"],
                    ["Azure", "Runtime", "Linux, Python 3.12"],
                    ["Azure", "Startup command", "uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1"],
                    ["Azure", "ALLOW_UNAUTHENTICATED", "1"],
                    ["Azure", "KHIDMATY_ENABLE_DOCS", "1 (default in v10, so it also works unset)"],
                    ["Azure", "GROQ_API_KEY", "only if you want /analyze-voice/"],
                    ["Azure", "SERVICE_TOKEN", "only with ALLOW_UNAUTHENTICATED=0"],
                    ["Azure", "Build", "pip install -r requirements.txt"],
                    ["Your laptop", "Push", "git push to your own repository"]],
                   widths=[2.6 * cm, 6.2 * cm, 7.7 * cm]))
story.append(Spacer(1, 5))
story.append(P("After the deploy, in this order:"))
story.extend(bullets([
    "Open <font face='Courier'>/health</font> and check <b>status ok</b>, <b>models_loaded true</b>, and that "
    "<font face='Courier'>sklearn_running</font> equals <font face='Courier'>sklearn_artifacts</font>.",
    "Open <font face='Courier'>/</font> and check it answers instead of 404, and that "
    "<font face='Courier'>voice_enabled</font> says what you expect.",
    "Open <font face='Courier'>/docs</font> and try one complaint in /predict, with no token and no GPS.",
    "If you set a Groq key, send one short recording to /analyze-voice/ and read the transcript in the response "
    "before you trust it.",
    "Then retire the old app. Both services can run at once while you compare; nothing in this folder points at "
    "the old one.",
]))

story.append(Paragraph("12. What I could not verify, and what you do yourself", H1))
story.extend(bullets([
    "<b>Azure itself.</b> Nothing here was deployed or touched. No URL in this folder resolves to your apps, and I "
    "have not seen your App Service configuration.",
    "<b>A real Groq transcription.</b> No key was available, so the success path is tested with a stubbed "
    "transcriber and the failure path is real (Groq answered 401 to a fake key from a real server).",
    "<b>Groq's own latency.</b> The threadpool measurement in section 3 uses a four-second stand-in I wrote, not "
    "Groq. What it proves is that a slow transcription no longer holds the server; it does not tell you how slow "
    "a real one is.",
    "<b>Real citizen complaints.</b> Every accuracy in this report is measured on text written in the same style as "
    "the training text. Nothing about v10.1 changes that.",
    "<b>Your two steps.</b> Pushing to GitHub, and setting the app settings in Azure. Both are yours; the code is "
    "ready for them.",
]))

story.append(Paragraph("13. Numbers you can and cannot put in your report", H1))
story.append(table([["Claim", "Status"],
                    [f"Category accuracy {cat['accuracy']*100:.2f}% on 216 held-out complaints",
                     "Yes, and say the set is synthetic"],
                    [f"Priority accuracy {pri['accuracy']*100:.2f}%",
                     "Yes, and explain the quota labels as the ceiling"],
                    [f"Emergency gate {gate_set['passed']}/{gate_set['total']} on your emergency sheet",
                     "Yes, it is your own sheet"],
                    [f"Duplicates: {dup['perturbed_pairs']} of {dup['perturbed_pairs']} merged, "
                     f"{dup['false_merge_rate']*100:.0f}% false merges", "Yes"],
                    ["127 tests passing", "Yes"],
                    ["Voice works end to end on your recordings", "No, not yet: it is wired, gated and error-handled, "
                     "but no real clip was transcribed here"],
                    ["Out-of-scope caught 40/40", "No, not alone: that is the in-sample score. Quote the 65% "
                     "cross-validation figure and the 0 dispatched rows"],
                    ["The service is secure", "Not while ALLOW_UNAUTHENTICATED=1. Say it is open for the demo, and "
                     "that the token switch exists"]],
                   widths=[9.5 * cm, 7.0 * cm]))

story.append(Paragraph("14. What is in the folder", H1))
story.append(Paragraph(
    "config.py &nbsp;the token switch, the docs switch, the thresholds, the voice settings<br/>"
    "app.py &nbsp;/ , /health, /predict, /check-duplicate, /analyze-text, /analyze-voice<br/>"
    "khidmaty/normalize.py &nbsp;the single cleaning step used by training, serving and duplicates<br/>"
    "khidmaty/emergency.py &nbsp;the fire / gas / wiring / trapped gate, its routing, and the hazard rule<br/>"
    "khidmaty/duplicate.py &nbsp;character and number matching, escalation, the district veto, no coordinates<br/>"
    "khidmaty/inference.py &nbsp;gate -&gt; out-of-scope -&gt; category -&gt; priority -&gt; department<br/>"
    "khidmaty/env_check.py &nbsp;the startup guard on scikit-learn, with a Python-version warning<br/>"
    "train/train_models.py &nbsp;the whole training pipeline and every number in this report<br/>"
    "artifacts/ &nbsp;three joblib files plus meta.json, built on Python 3.12.16<br/>"
    "voice/ &nbsp;the unchanged notebook and the pipeline module<br/>"
    "tests/ &nbsp;127 checks<br/>"
    "reports/ &nbsp;metrics.json, cross-validation tables, per-row predictions, this PDF", SMALL))

story.append(Spacer(1, 4))
story.append(S(
    "One sentence, if you only read one: v10.1 is v10 with your four fixes in it, the models and every measured "
    "number unchanged, the district guard now working on /analyze-text/, a voice route that cannot freeze the "
    "server, and a negated gas break that no longer raises an alarm."))


# ------------------------------------------------------------------ document
def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.2 * cm, "Khidmaty AI v10.1 - 9 December 2026")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {doc.page}")
    canvas.restoreState()


doc = BaseDocTemplate(str(ROOT / "reports" / "khidmaty_v10.1_report.pdf"), pagesize=A4,
                      leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title="Khidmaty AI v10.1 report", author="Khidmaty review")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=footer)])
doc.build(story)
print("wrote reports/khidmaty_v10.1_report.pdf")
