"""Verification for the correctness screen (SENG 691 Phase 3, Feature 2).

Runs fully offline; no API key is needed. It covers:

  The test maker: reading its JSON, dropping a malformed check with the
  reason kept, the cap of 8, and never raising.
  The guarantee in code: a coverage check for every element the task
  explicitly asks for, added when the answer has none, and the fixed
  priority in which checks are left out to fit the cap.
  Value checks: reading figures and units out of text, converting between
  common units, finding the figure beside a check's keywords, and comparing
  inside the tolerance.
  Coverage checks: the judge's verdict, and that a check which cannot be
  evaluated is recorded as failed with the reason.
  Storage: the round trip through the session store, and the in-place
  migration of a database made before the columns existed.
  The offline stand-ins, for a Mars task and a Venus task.
  The report, and the session screen's panel, button, and Evaluation column.

Run:  python demo/test_correctness.py
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Offline by construction: no provider key reaches these checks, whether it
# sits in the shell or in a .env file (CAMEL loads one when it is imported,
# and a variable that is already set, even to nothing, is not overridden).
# The names are the key variables of the PLATFORMS table, plus its defaults.
for _name in ("OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY",
              "CEREBRAS_API_KEY", "ANTHROPIC_API_KEY", "MODEL_PLATFORM", "MODEL_NAME"):
    os.environ[_name] = ""

import correctness  # noqa: E402
from correctness import (COVERAGE, DEFAULT_TOLERANCE_PCT, FAILED, MAX_CHECKS, PASSED, VALUE,  # noqa: E402
                         check_coverage, check_value, convert, covers_element,
                         distinctive_keywords, element_check, shared_keywords,
                         final_deliverable, is_definition, reconcile, targets_element,
                         task_elements,
                         find_figures, locate_quote, make_checks, maker_prompt, panel_html,
                         parse_checks, record_from_json, record_to_json, results_from_json,
                         results_to_json, run_checks, score, score_text, stub_checks,
                         stub_items, stub_judge, summary_line, within_tolerance)

FAILURES = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(label)


def near(a, b, rel=1e-6):
    return a is not None and abs(a - b) <= abs(b) * rel


def value(name="Mars diameter", keywords=("Mars", "diameter"), expected=6779, unit="km",
          tolerance=2.0):
    return dict(name=name, kind=VALUE, keywords=list(keywords), expected=float(expected),
                unit=unit, tolerance_pct=float(tolerance))


def coverage(name="Covers the atmosphere", requirement="The deliverable covers the atmosphere."):
    return dict(name=name, kind=COVERAGE, requirement=requirement)


MARS_TASK = ("Write a short brief on Mars covering its diameter, its distance from the Sun, "
             "and the length of its day.")
VENUS_TASK = "Write a fact sheet about Venus."
BRIEF = (
    "**Mars brief**\n\n"
    "Mars has a diameter of approx. 6,779 km (4,212 miles), about half of Earth's 12,742 km. "
    "It orbits the Sun at an average distance of 227.9 million km (1.52 AU). "
    "A day on Mars lasts 24 hours 37 minutes. "
    "That is the solar day, sunrise to sunrise, not the rotation period. "
    "A Martian year lasts 687 Earth days, or 1.88 Earth years.\n"
    "- Mean temperature: −63 °C\n"
    "- Moons: 2\n")

# --------------------------------------------------------------------------
print("Correctness a: the test maker's answer is read defensively")
GOOD = json.dumps({"checks": [
    {"name": "Mars diameter", "kind": "value", "keywords": ["Mars", "diameter"],
     "expected": "6,779", "unit": "km", "tolerance_pct": 1},
    {"name": "Uses the solar day", "kind": "coverage",
     "requirement": "The brief gives the length of the solar day, not the sidereal day."},
]})
checks, dropped, problem = parse_checks("Here are the checks:\n```json\n" + GOOD + "\n```")
check("well-formed checks are read, even with prose and a code fence around the JSON",
      problem == "" and dropped == [] and checks == [
          dict(name="Mars diameter", kind="value", keywords=["Mars", "diameter"],
               expected=6779.0, unit="km", tolerance_pct=1.0),
          dict(name="Uses the solar day", kind="coverage",
               requirement="The brief gives the length of the solar day, not the sidereal day.")],
      str(checks))
no_tol, _d, _p = parse_checks(json.dumps({"checks": [
    {"name": "A", "kind": "value", "keywords": "diameter, size", "expected": 5, "unit": "km"},
    {"name": "B", "kind": "value", "keywords": ["x"], "expected": 5, "tolerance_pct": "wide"},
    {"name": "C", "kind": "value", "keywords": ["x"], "expected": 5, "tolerance_pct": -3}]}))
check("a value check with no usable tolerance gets the default 2 percent",
      DEFAULT_TOLERANCE_PCT == 2.0 and [c["tolerance_pct"] for c in no_tol] == [2.0, 2.0, 2.0]
      and no_tol[0]["keywords"] == ["diameter", "size"] and no_tol[1]["unit"] == "")
bad = json.dumps({"checks": [
    {"name": "No number", "kind": "value", "keywords": ["x"], "expected": "about six", "unit": "km"},
    {"name": "No keywords", "kind": "value", "expected": 5, "unit": "km"},
    {"name": "No requirement", "kind": "coverage"},
    {"name": "Odd kind", "kind": "style", "requirement": "Reads well."},
    {"kind": "coverage", "requirement": "Has no name."},
    "not a check",
    {"name": "Keeper", "kind": "coverage", "requirement": "It is kept."},
    {"name": "keeper", "kind": "coverage", "requirement": "A second one by that name."},
]})
kept, dropped, problem = parse_checks(bad)
check("a malformed check is dropped and the good one beside it is kept",
      problem == "" and [c["name"] for c in kept] == ["Keeper"] and len(dropped) == 7)
check("each dropped check has its reason",
      dropped == ["'No number': its expected value is not a number.",
                  "'No keywords': it has no keywords to locate the quantity.",
                  "'No requirement': it has no requirement.",
                  "'Odd kind': its kind is not 'value' or 'coverage'.",
                  "Check 5: it has no name.",
                  "Check 6: it is not a check.",
                  "'keeper': there is already a check with that name."], str(dropped))
many = json.dumps({"checks": [{"name": f"Check {i}", "kind": "coverage",
                               "requirement": f"Requirement {i}."} for i in range(1, 12)]})
kept, dropped, problem = parse_checks(many)
check("at most 8 checks are kept, and the rest are dropped with that reason",
      MAX_CHECKS == 8 and len(kept) == 8 and [c["name"] for c in kept][-1] == "Check 8"
      and len(dropped) == 3 and all("at most 8 checks are kept" in d for d in dropped))
check("an unreadable answer yields no checks and a plain reason",
      parse_checks("I could not think of any.") == (
          [], [], "The test maker's answer was not in the expected format.")
      and parse_checks("") == ([], [], "The test maker returned an empty answer.")
      and parse_checks(None)[2] == "The test maker returned an empty answer."
      and parse_checks('{"checks": "none"}')[2]
      == "The test maker's answer did not contain a list of checks."
      and parse_checks("{broken json")[0] == [])

# --------------------------------------------------------------------------
print("Correctness b: the test maker step")
asked = []
record = make_checks(MARS_TASK, lambda prompt: (asked.append(prompt), GOOD)[1], "task as typed")
check("the test maker is given the task and nothing else",
      asked == [f"Task: {MARS_TASK}"] and maker_prompt(MARS_TASK) == f"Task: {MARS_TASK}")
check("its instructions ask for verifiable checks and for ambiguous terms to be pinned",
      "verify against a reference source" in " ".join(correctness.TEST_MAKER_SYSTEM.split())
      and "at most 8 checks" in correctness.TEST_MAKER_SYSTEM
      and "You never see the deliverable" in correctness.TEST_MAKER_SYSTEM
      and '"kind": "value"' in correctness.TEST_MAKER_SYSTEM
      and '"kind": "coverage"' in correctness.TEST_MAKER_SYSTEM)
MAKER = " ".join(correctness.TEST_MAKER_SYSTEM.split())
check("the test maker must add a definition check for a quantity with more than one definition",
      ("- Definitions: when the task asks for a quantity that is commonly measured or defined "
       "in more than one standard way, you MUST include a coverage check requiring the "
       "deliverable to state which definition it used for that quantity.") in MAKER
      and "That check's requirement must name the quantity and require the deliverable to "
          "name its definition." in MAKER)
check("the rule is general, with examples of the kind and no planet named",
      "a day can be a rotation period or a sunrise-to-sunrise solar day" in MAKER
      and "a distance can be a mean orbital distance or a current distance" in MAKER
      and "a diameter can be mean or equatorial" in MAKER
      and "Venus" not in MAKER and "Mars" not in MAKER
      and "could mean more than one thing" not in MAKER)
check("it is told the task's explicit elements are mandatory and added if omitted",
      ("- Coverage checks for the elements the task explicitly asks for (the items it lists, "
       "and anything it says to list or include) are mandatory and will be added by the "
       "system if you omit them, so spend your own choices on value and definition checks.")
      in MAKER)
PICNIC = "Plan a picnic for six people"
plain = make_checks(PICNIC, lambda prompt: GOOD, "task as typed")
check("the record keeps the checks, what was dropped, and where they were written from",
      [c["name"] for c in plain["checks"]] == ["Mars diameter", "Uses the solar day"]
      and plain["dropped"] == [] and plain["added"] == [] and plain["note"] == ""
      and plain["source"] == "task as typed")
partly = make_checks(PICNIC, lambda prompt: bad)
check("dropped checks stay in the record with their reasons",
      len(partly["checks"]) == 1 and len(partly["dropped"]) == 7 and partly["note"] == "")


def boom(prompt):
    raise RuntimeError("Error code: 402 - requires more credits")


failed = make_checks(MARS_TASK, boom)
garbled = make_checks(MARS_TASK, lambda prompt: "Sorry, no.")
check("a failed model call returns no checks and a plain reason, and does not raise",
      failed["checks"] == [] and failed["note"].startswith("The test maker's model call failed:")
      and "402" in failed["note"])
check("so does an unreadable answer, an empty task, and an answer with no checks",
      garbled["checks"] == []
      and garbled["note"] == "The test maker's answer was not in the expected format."
      and make_checks("   ")["note"] == "There was no task to write checks from."
      and make_checks(PICNIC, lambda p: '{"checks": []}')["note"]
      == "The test maker wrote no checks for this task."
      and make_checks(MARS_TASK, lambda p: 12345)["checks"] == [])

# --------------------------------------------------------------------------
print("Correctness b2: the task's explicit elements are guaranteed in code")
VENUS_LIST_TASK = ("Write a short brief on Venus covering its diameter and how long a day lasts. "
                   "Then list the facts a reader should double-check.")
LIST_NAME = "Includes a list of the facts a reader should double-check"
check("the task is read for the elements it lists and the things it says to list",
      task_elements(VENUS_LIST_TASK) == [
          dict(text="its diameter", verb="covers"),
          dict(text="how long a day lasts", verb="covers"),
          dict(text="a list of the facts a reader should double-check", verb="includes")]
      and task_elements("Write a short brief on Mars with three data points and then list "
                        "those same points as claims to verify.")
      == [dict(text="a list of those same points as claims to verify", verb="includes")]
      and task_elements("Summarise the report, including dates and figures, followed by a "
                        "list of open questions. End with a one-line verdict.")
      == [dict(text="dates", verb="covers"), dict(text="figures", verb="covers"),
          dict(text="a list of open questions", verb="includes"),
          dict(text="a one-line verdict", verb="includes")])
check("a task that names no element has none, and a cover letter is not a list",
      task_elements(PICNIC) == [] and task_elements("Write a cover letter for a nursing job.")
      == [] and task_elements("In two or three sentences, explain why the sky is blue.") == []
      and task_elements("") == [])
check("the code-written check says the deliverable covers, or includes, that element",
      element_check(dict(text="its diameter", verb="covers"))
      == dict(name="Covers its diameter", kind=COVERAGE,
              requirement="The deliverable covers its diameter.")
      and element_check(task_elements(VENUS_LIST_TASK)[2])
      == dict(name=LIST_NAME, kind=COVERAGE,
              requirement="The deliverable includes a list of the facts a reader should "
                          "double-check."))
# The suite the second live Venus run wrote: values and a definition check,
# and nothing for the double-check list the task asks for.
MODEL_SUITE = json.dumps({"checks": [
    {"name": "Venus diameter", "kind": "value", "keywords": ["diameter"], "expected": 12104,
     "unit": "km"},
    {"name": "Venus rotation", "kind": "value", "keywords": ["rotation"], "expected": 243,
     "unit": "Earth days"},
    {"name": "Day definition", "kind": "coverage",
     "requirement": "The brief states which definition of a day it uses for how long a "
                    "day lasts."},
]})
omitted = make_checks(VENUS_LIST_TASK, lambda prompt: MODEL_SUITE)
check("a model's suite that omits an explicit element gets a coverage check for it",
      LIST_NAME in [c["name"] for c in omitted["checks"]]
      and LIST_NAME in omitted["added"]
      and omitted["dropped"] == [], str([c["name"] for c in omitted["checks"]]))
check("an element with neither a coverage check nor a value check gets the system's check",
      [c["name"] for c in omitted["checks"]]
      == ["Covers how long a day lasts", LIST_NAME,
          "Venus diameter", "Venus rotation", "Day definition"]
      and omitted["added"] == ["Covers how long a day lasts", LIST_NAME])
DIAMETER, DAY, LIST = task_elements(VENUS_LIST_TASK)
suite_checks = parse_checks(MODEL_SUITE)[0]
check("a value check on the same quantity counts as covering its element",
      targets_element(suite_checks[0], DIAMETER)
      and targets_element(suite_checks[0], DIAMETER, keywords_only=True)
      and targets_element(dict(name="Length of a Venus day", kind=VALUE, keywords=["Venus"]), DAY)
      and not targets_element(dict(name="Length of a Venus day", kind=VALUE,
                                   keywords=["Venus"]), DAY, keywords_only=True))
check("a value check for one quantity does not cover a different element",
      not targets_element(suite_checks[0], DAY) and not targets_element(suite_checks[0], LIST)
      and not targets_element(suite_checks[1], DIAMETER)
      and not targets_element(suite_checks[1], DAY)
      and not targets_element(suite_checks[2], DAY)
      and reconcile([suite_checks[0]], "Write a brief covering its diameter and its mass.")[2]
      == ["Covers its mass"])
check("a definition check never counts as covering an element",
      not covers_element(suite_checks[2], DAY) and not targets_element(suite_checks[2], DAY)
      and is_definition(suite_checks[2]) and not covers_element(suite_checks[0], DIAMETER)
      and not is_definition(element_check(DIAMETER)))
VENUS_FULL_TASK = ("Write a short brief on Venus covering its diameter, its distance from the "
                   "Sun, how long a day lasts, and its year. Then list the claims a reader "
                   "should double-check.")
CLAIMS_NAME = "Includes a list of the claims a reader should double-check"
# The third live run's shape: a value check per quantity, definition checks,
# and no coverage checks.
FOUR_VALUES = json.dumps({"checks": [
    {"name": "Venus diameter", "kind": "value", "keywords": ["diameter"], "expected": 12104,
     "unit": "km"},
    {"name": "Distance from the Sun", "kind": "value", "keywords": ["distance", "Sun"],
     "expected": 108.2, "unit": "million km"},
    {"name": "Length of a Venus day", "kind": "value", "keywords": ["day", "rotation"],
     "expected": 243, "unit": "Earth days"},
    {"name": "Venus year", "kind": "value", "keywords": ["year", "orbital period"],
     "expected": 224.7, "unit": "Earth days"},
    {"name": "Day definition", "kind": "coverage",
     "requirement": "The brief states which definition of a day it uses."},
    {"name": "Distance definition", "kind": "coverage",
     "requirement": "The brief states which definition of distance from the Sun it uses."},
    {"name": "Diameter definition", "kind": "coverage",
     "requirement": "The brief states which definition of diameter it uses."},
]})
four = make_checks(VENUS_FULL_TASK, lambda prompt: FOUR_VALUES)
check("a suite with a value check per quantity gains exactly one system check: the list",
      four["added"] == [CLAIMS_NAME]
      and [c["name"] for c in four["checks"]]
      == [CLAIMS_NAME, "Venus diameter", "Distance from the Sun", "Length of a Venus day",
          "Venus year", "Day definition", "Distance definition", "Diameter definition"],
      str(four["added"]))
check("and nothing is trimmed: all four value checks stay inside the cap",
      four["dropped"] == [] and len(four["checks"]) == 8
      and sum(c["kind"] == VALUE for c in four["checks"]) == 4)
crowded_values = json.loads(FOUR_VALUES)["checks"][:4] + [
    {"name": f"Extra {i}", "kind": "value", "keywords": ["x"], "expected": i, "unit": "km"}
    for i in range(1, 6)]
over = make_checks(VENUS_FULL_TASK, lambda prompt: json.dumps({"checks": crowded_values}))
check("over the cap, a value check that stands for an element is kept; the others go first",
      [c["name"] for c in over["checks"]]
      == [CLAIMS_NAME, "Venus diameter", "Distance from the Sun", "Length of a Venus day",
          "Venus year", "Extra 1", "Extra 2", "Extra 3"]
      and over["dropped"] == [
          "'Extra 4': at most 8 checks are kept, and value checks are trimmed first.",
          "'Extra 5': at most 8 checks are kept, and value checks are trimmed first."],
      str(over["dropped"]))
WITH_LIST = json.dumps({"checks": json.loads(MODEL_SUITE)["checks"] + [
    {"name": "Double-check list", "kind": "coverage",
     "requirement": "The brief ends with a list of facts the reader should double check."},
    {"name": "Diameter covered", "kind": "coverage",
     "requirement": "The brief gives Venus's diameter."}]})
written = make_checks(VENUS_LIST_TASK, lambda prompt: WITH_LIST)
check("no duplicate is added when the model already wrote that coverage check",
      written["added"] == ["Covers how long a day lasts"]
      and [c["name"] for c in written["checks"]]
      == ["Covers how long a day lasts", "Venus diameter", "Venus rotation",
          "Day definition", "Double-check list", "Diameter covered"]
      and sum("double" in c["name"].lower() for c in written["checks"]) == 1,
      str(written["added"]))


def model_check(name, kind="value"):
    return (dict(name=name, kind=VALUE, keywords=["x"], expected=1.0, unit="km",
                 tolerance_pct=2.0) if kind == "value" else
            dict(name=name, kind=COVERAGE, requirement=f"{name}."))


CROWDED = [model_check("Value 1"), model_check("Value 2"),
           model_check("States which definition of a day is used", "coverage"),
           model_check("Value 3"), model_check("Value 4"),
           model_check("Mentions the atmosphere", "coverage")]
FIVE = "Write a brief covering alpha, beta, gamma and delta. Then list the open questions."
suite, left_out, added = reconcile(CROWDED, FIVE)
check("over the cap, value checks are left out first, the last returned going first",
      len(suite) == 8 and len(added) == 5
      and [c["name"] for c in suite[5:]]
      == ["Value 1", "States which definition of a day is used", "Mentions the atmosphere"]
      and left_out == [
          "'Value 2': at most 8 checks are kept, and value checks are trimmed first.",
          "'Value 3': at most 8 checks are kept, and value checks are trimmed first.",
          "'Value 4': at most 8 checks are kept, and value checks are trimmed first."],
      str(left_out))
SEVEN = ("Write a brief covering alpha, beta, gamma, delta, epsilon and zeta. "
         "Then list the open questions.")
suite, left_out, added = reconcile(CROWDED, SEVEN)
check("a definition check outlasts every value check and the model's other coverage",
      [c["name"] for c in suite[7:]] == ["States which definition of a day is used"]
      and len(added) == 7 and len(left_out) == 5
      and "'Mentions the atmosphere': at most 8 checks are kept, and the elements the task "
          "asks for come first." in left_out)
EIGHT = ("Write a brief covering alpha, beta, gamma, delta, epsilon, zeta and eta. "
         "Then list the open questions.")
suite, left_out, added = reconcile(CROWDED, EIGHT)
check("a definition check goes only when the task's own elements fill the cap",
      len(suite) == 8 and added == [c["name"] for c in suite]
      and "'States which definition of a day is used': at most 8 checks are kept, and the "
          "elements the task asks for left no room." in left_out)
TEN = ("Write a brief covering one, two, three, four, five, six, seven, eight, nine and ten.")
suite, left_out, added = reconcile(CROWDED, TEN)
check("task-explicit coverage is never left out; past 8 elements the first 8 are kept",
      [c["name"] for c in suite] == [f"Covers {n}" for n in
                                     "one two three four five six seven eight".split()]
      and "'Covers nine': at most 8 checks are kept, and the task names more elements than "
          "that." in left_out and len(left_out) == 2 + len(CROWDED))
check("a suite inside the cap is left exactly as the model wrote it",
      reconcile(CROWDED, PICNIC) == (CROWDED, [], []))
venus_list = make_checks(VENUS_LIST_TASK)
check("the Venus task gets its double-check-list check in stub mode too",
      [c["name"] for c in venus_list["checks"]]
      == [LIST_NAME, "Venus diameter", "Venus rotation period",
          "States which definition of a Venus day is used"]
      and venus_list["added"] == [LIST_NAME])
venus_full = make_checks(VENUS_FULL_TASK)
check("the full Venus task in stub mode: four value checks, the list check, the definition",
      [(c["name"], c["kind"]) for c in venus_full["checks"]]
      == [(CLAIMS_NAME, COVERAGE), ("Venus diameter", VALUE),
          ("Venus distance from the Sun", VALUE), ("Venus rotation period", VALUE),
          ("Venus year", VALUE), ("States which definition of a Venus day is used", COVERAGE)]
      and venus_full["dropped"] == [] and venus_full["added"] == [CLAIMS_NAME],
      str([c["name"] for c in venus_full["checks"]]))
VENUS_BRIEF = ("Venus has a diameter of 12,104 km. A day on Venus, measured as its rotation "
               "period rather than the solar day from sunrise to sunrise, lasts 243 Earth days.")
kept_list = run_checks(venus_list["checks"], VENUS_BRIEF + "\n\nFacts a reader should "
                       "double-check: the diameter, and the rotation period.", None, "Expert")
lost_list = run_checks(venus_list["checks"], VENUS_BRIEF, None, "Expert")
by_name = {r["name"]: r["status"] for r in lost_list["results"]}
check("end to end, a brief that drops the list fails that check and only that check",
      score(kept_list) == (4, 4) and score(lost_list) == (3, 4)
      and by_name[LIST_NAME] == FAILED, str(by_name))

# --------------------------------------------------------------------------
print("Correctness c: figures and units")
figures = {f["text"]: (f["value"], f["unit"]) for f in find_figures(BRIEF)}
check("figures are read with their units, thousands separators, and scale words",
      figures["6,779 km"] == (6779.0, "km") and figures["4,212 miles"] == (4212.0, "miles")
      and figures["227.9 million km"] == (227900000.0, "km")
      and figures["1.52 AU"] == (1.52, "au")
      and figures["687 Earth days"] == (687.0, "earth days")
      and figures["1.88 Earth years"] == (1.88, "earth years"), str(figures))
check("hours and minutes written together are one figure",
      near(figures["24 hours 37 minutes"][0], 24 + 37 / 60, 1e-9)
      and figures["24 hours 37 minutes"][1] == "hours")
check("a negative temperature and a plain number are read too",
      figures["−63 °C"] == (-63.0, "°c") and figures["2"] == (2.0, ""))
odd = {f["text"]: (f["value"], f["unit"]) for f in find_figures(
    "It spans 2.279 × 10^8 km, a 24.6-hour day, 20-30 km wide, in 2 moons' time, at 300 K.")}
check("powers of ten, hyphenated units, ranges, and words that are not units",
      near(odd["2.279 × 10^8 km"][0], 2.279e8) and odd["24.6-hour"] == (24.6, "hour")
      and odd["30 km"] == (30.0, "km") and odd["2"] == (2.0, "") and odd["300 K"] == (300.0, "k"),
      str(odd))
check("km and miles convert both ways",
      near(convert(4212, "miles", "km"), 6778.556928) and near(convert(6779, "km", "miles"),
                                                              4212.275, 1e-5))
check("Earth days, hours, years, and Mars sols convert",
      convert(243, "Earth days", "hours") == 5832.0
      and near(convert(24.6, "hours", "Earth days"), 1.025)
      and near(convert(1.88, "Earth years", "Earth days"), 686.67)
      and near(convert(668.6, "sols", "Earth days"), 686.98, 1e-4))
check("a scale word in a unit is applied, and astronomical units convert to km",
      near(convert(227900000, "km", "million km"), 227.9)
      and near(convert(1.52, "AU", "million km"), 227.389, 1e-4))
check("temperatures convert with their offsets",
      near(convert(300, "K", "°C"), 26.85) and near(convert(-63, "°C", "°F"), -81.4)
      and near(convert(212, "fahrenheit", "celsius"), 100.0))
check("two different kinds of quantity do not convert",
      convert(5, "km", "hours") is None and convert(5, "kg", "km") is None
      and convert(5, "moons", "km") is None and convert(5, "moons", "moons") == 5)

# --------------------------------------------------------------------------
print("Correctness d: value checks compare inside the tolerance")
check("the tolerance is a percentage of the expected value",
      within_tolerance(6779, 6779, 0) and within_tolerance(6900, 6779, 2)
      and not within_tolerance(6950, 6779, 2) and within_tolerance(6644, 6779, 2)
      and not within_tolerance(6600, 6779, 2) and not within_tolerance(0.1, 0, 2))
ok = check_value(value(), BRIEF)
check("a figure beside the keywords, inside the tolerance, passes with its evidence",
      ok["status"] == PASSED and ok["expected"] == "6,779 km (within 2%)"
      and ok["found"] == "6,779 km"
      and ok["evidence"].startswith("Mars has a diameter of approx. 6,779 km (4,212 miles)")
      and ok["reason"] == "", str(ok))
wrong = check_value(value(), "Mars is small. Mars has a diameter of 7,500 km.")
check("a figure outside the tolerance fails, showing expected beside found",
      wrong["status"] == FAILED and wrong["found"] == "7,500 km"
      and wrong["expected"] == "6,779 km (within 2%)"
      and wrong["evidence"] == "Mars has a diameter of 7,500 km."
      and wrong["reason"] == "Off by 10.64%, outside the 2% tolerance.", str(wrong))
miles = check_value(value(), "The diameter of Mars is 4,212 miles.")
check("a figure in another unit is converted before it is compared",
      miles["status"] == PASSED and miles["found"] == "6,778.6 km (written as 4,212 miles)",
      miles["found"])
distance = check_value(value("Distance", ("Mars", "distance", "Sun"), 227.9, "million km"), BRIEF)
au = check_value(value("Distance", ("distance", "Sun"), 227.9, "million km"),
                 "Its distance from the Sun is 1.52 AU.")
check("a check in millions of km matches the figure as written, or in AU",
      distance["status"] == PASSED and distance["found"] == "227.9 million km"
      and au["status"] == PASSED and "written as 1.52 AU" in au["found"], au["found"])
day = check_value(value("Rotation", ("Mars", "rotation", "day"), 24.6, "hours"), BRIEF)
check("the keywords pick the right figure among several of the same kind",
      day["status"] == PASSED and day["found"] == "24.62 hours (written as 24 hours 37 minutes)"
      and day["evidence"] == "A day on Mars lasts 24 hours 37 minutes.", str(day))
year = check_value(value("Year", ("Mars", "year"), 687, "Earth days"),
                   "A year on Mars is 1.88 Earth years long.")
check("Earth years are compared with a check in Earth days",
      year["status"] == PASSED and year["found"].startswith("686.7 Earth days"), year["found"])
unit_word = check_value(value("Rotation", ("rotation", "day"), 24.6, "hours"),
                        "The year lasts 687 Earth days.")
check("a unit word inside a figure is not taken for a keyword",
      unit_word["status"] == FAILED and unit_word["found"] == "not found"
      and unit_word["reason"] == ("No figure was found for this quantity: no sentence of "
                                  "the deliverable mentions rotation or day."))
moons = check_value(value("Moons", ("moons",), 2, "moons", 0), BRIEF)
check("a unit the module does not know is matched by plain numbers",
      moons["status"] == PASSED and moons["evidence"] == "Moons: 2")
missing = check_value(value(), "Mars is the fourth planet and has two moons.")
no_figure = check_value(value(), "The diameter of Mars is about half that of Earth.")
check("no figure beside the keywords is a failure with the reason, never a pass",
      missing["status"] == no_figure["status"] == FAILED
      and no_figure["found"] == "not found"
      and no_figure["reason"] == ("No figure was found for this quantity: the deliverable "
                                  "mentions mars, diameter but states no figure in km (or a "
                                  "unit that converts to it) in the same sentence.")
      and check_value(value(keywords=("Venus",)), "Mars is red.")["reason"]
      == "No figure was found for this quantity: no sentence of the deliverable mentions venus.")
table = check_value(value(), "| Quantity | Value |\n| Diameter | 6,779 km |\n| Mass | 6.42 × 10^23 kg |")
check("a figure in a table row or a bullet is found",
      table["status"] == PASSED and "Diameter" in table["evidence"])

# --------------------------------------------------------------------------
print("Correctness d2: a value check grades only a figure stated for its own quantity")
check("distinctive keywords leave out units and general words, and keep the quantity words",
      distinctive_keywords(value(keywords=("orbital period", "year", "Earth days", "km",
                                           "approximately", "hours", "miles")))
      == ["orbital", "year"]
      and distinctive_keywords(value(keywords=("rotation", "day", "days", "diameter",
                                               "distance"))) == ["rotation", "day", "diameter",
                                                                 "distance"]
      and distinctive_keywords(value(keywords=("Earth days", "period", "km"))) == [])
ROTATION = value("Venus rotation period", ("Venus", "rotation", "rotates", "day"), 243,
                 "Earth days")
YEAR = value("Venus year", ("Venus", "year", "orbital period", "orbit"), 224.7, "Earth days")
ORBITAL = value("Venus orbital period", ("Venus", "orbital period", "Earth days"), 225,
                "Earth days")
check("a word every value check shares, such as the subject's name, is not distinctive",
      shared_keywords([ROTATION, YEAR, ORBITAL, coverage()]) == {"venus"}
      and distinctive_keywords(ORBITAL, {"venus"}) == ["orbital"]
      and distinctive_keywords(YEAR, {"venus"}) == ["year", "orbital", "orbit"]
      and shared_keywords([ROTATION]) == set()
      and distinctive_keywords(value(keywords=("Venus",)), {"venus"}) == ["venus"])
TWO_FIGURES = ("A day on Venus, which is its rotation period, lasts about 243 Earth days. "
               "Oddly, its year, the time it takes to orbit the Sun, is about 225 Earth days.")
graded = {r["name"]: r for r in run_checks([ROTATION, YEAR, ORBITAL], TWO_FIGURES)["results"]}
check("the year check finds 225 in the sentence about the year, and passes",
      graded["Venus year"]["status"] == PASSED
      and graded["Venus year"]["found"] == "225 Earth days"
      and graded["Venus year"]["evidence"].startswith("Oddly, its year"),
      str(graded["Venus year"]))
check("the rotation check finds 243 in the sentence about the day, and passes",
      graded["Venus rotation period"]["status"] == PASSED
      and graded["Venus rotation period"]["found"] == "243 Earth days"
      and graded["Venus rotation period"]["evidence"].startswith("A day on Venus"))
check("an orbital period check whose keywords say 'orbital period' finds 225, not 243",
      graded["Venus orbital period"]["status"] == PASSED
      and graded["Venus orbital period"]["found"] == "225 Earth days",
      str(graded["Venus orbital period"]))
ONLY_ROTATION = "A day on Venus, which is its rotation period, lasts about 243 Earth days."
never = {r["name"]: r for r in run_checks([ROTATION, YEAR, ORBITAL], ONLY_ROTATION)["results"]}
check("a quantity the deliverable never states records that no figure was found",
      never["Venus rotation period"]["status"] == PASSED
      and never["Venus year"]["status"] == never["Venus orbital period"]["status"] == FAILED
      and never["Venus year"]["found"] == never["Venus orbital period"]["found"] == "not found"
      and never["Venus orbital period"]["reason"]
      == "No figure was found for this quantity: no sentence of the deliverable mentions orbital."
      and never["Venus year"]["evidence"] == "", str(never["Venus orbital period"]))
check("it never grades another quantity's number, even with the same unit beside it",
      "243" not in never["Venus year"]["found"] + never["Venus orbital period"]["found"]
      and check_value(value("Year", ("year", "orbital period"), 225, "Earth days"),
                      ONLY_ROTATION)["found"] == "not found")
units_only = check_value(value("Year", ("Earth days", "period"), 225, "Earth days"), TWO_FIGURES)
check("a check whose keywords are only units and general words abstains",
      units_only["status"] == FAILED and units_only["found"] == "not found"
      and "are only units or general words" in units_only["reason"])
first = check_value(value("Diameter", ("diameter",), 100, "km"),
                    "The diameter is 100 km. Earth's diameter is 12,742 km.")
second = check_value(value("Diameter", ("diameter",), 12742, "km"),
                     "The diameter is 100 km. Earth's diameter is 12,742 km.")
check("on a tie the first qualifying sentence is graded",
      first["status"] == PASSED and second["status"] == FAILED
      and second["found"] == "100 km" and second["evidence"] == "The diameter is 100 km.")
no_unit_here = check_value(value("Year", ("year",), 225, "Earth days"),
                           "Its year is long. It is 108.2 million km from the Sun and a day "
                           "lasts 243 Earth days.")
check("a sentence about the quantity with no figure does not send the check elsewhere",
      no_unit_here["found"] == "not found"
      and no_unit_here["reason"] == ("No figure was found for this quantity: the deliverable "
                                     "mentions year but states no figure in Earth days (or a "
                                     "unit that converts to it) in the same sentence."))

# --------------------------------------------------------------------------
print("Correctness e: coverage checks are judged, with evidence")
ATMOSPHERE = "Mars is cold. Its thin atmosphere is mostly carbon dioxide. It has two moons."


def judge_says(**answer):
    return lambda prompt: json.dumps(answer)


prompts = []
passed = check_coverage(coverage(), ATMOSPHERE, lambda prompt: (prompts.append(prompt), json.dumps(
    dict(verdict="pass", evidence="Its thin atmosphere is mostly carbon dioxide.",
         reason="States the composition.")))[1])
check("the judge is given the requirement and the deliverable",
      len(prompts) == 1 and "Requirement: The deliverable covers the atmosphere." in prompts[0]
      and ATMOSPHERE in prompts[0]
      and "Judge only what the text says" in correctness.JUDGE_SYSTEM)
check("a pass with a sentence from the deliverable passes, and keeps that sentence",
      passed["status"] == PASSED and passed["found"] == "satisfied"
      and passed["expected"] == "The deliverable covers the atmosphere."
      and passed["evidence"] == "Its thin atmosphere is mostly carbon dioxide.", str(passed))
failed_cov = check_coverage(coverage(), ATMOSPHERE, judge_says(
    verdict="fail", evidence="", reason="Nothing about the atmosphere's pressure."))
check("a fail is recorded with the judge's reason",
      failed_cov["status"] == FAILED and failed_cov["found"] == "not satisfied"
      and failed_cov["reason"] == "Nothing about the atmosphere's pressure.")
invented = check_coverage(coverage(), ATMOSPHERE, judge_says(
    verdict="pass", evidence="The atmosphere is rich in oxygen and nitrogen.", reason="Covered."))
check("a pass that quotes a sentence not in the deliverable is not counted as passed",
      invented["status"] == FAILED and invented["found"] == "not shown"
      and "quoted no sentence that is in the deliverable" in invented["reason"])
check("a near quote is matched to the deliverable's own sentence; a made-up one is not",
      locate_quote(ATMOSPHERE, "its thin atmosphere is mostly  carbon dioxide")
      == "its thin atmosphere is mostly carbon dioxide"
      and locate_quote(ATMOSPHERE, "Its thin atmosphere is mostly carbon dioxide gas")
      == "Its thin atmosphere is mostly carbon dioxide."
      and locate_quote(ATMOSPHERE, "Mars has oceans of liquid water.") == ""
      and locate_quote(ATMOSPHERE, "") == "")
call_failed = check_coverage(coverage(), ATMOSPHERE, boom)
unreadable = check_coverage(coverage(), ATMOSPHERE, lambda prompt: "It looks fine to me.")
no_verdict = check_coverage(coverage(), ATMOSPHERE, judge_says(verdict="maybe"))
check("a judge call that fails, or cannot be read, is a failure with the reason",
      call_failed["status"] == unreadable["status"] == no_verdict["status"] == FAILED
      and call_failed["found"] == "not judged"
      and call_failed["reason"].startswith("The judge's model call failed:")
      and unreadable["reason"] == "The judge's answer was not in the expected format."
      and no_verdict["reason"] == "The judge's answer did not say pass or fail.")

# --------------------------------------------------------------------------
print("Correctness f: checking a deliverable")
transcript = [("System", "Session started."), ("Task Owner", "Please write the brief."),
              ("Expert Assistant", "First draft: Mars is 7,000 km wide."),
              ("Fact Checker", "The diameter is 6,779 km."),
              ("Task Owner", "Send the complete final version."),
              ("Expert Assistant", BRIEF), ("Fact Checker", "Verified."),
              ("Task Owner", "CAMEL_TASK_DONE"), ("Narrator", "Done.")]
check("the deliverable under test is the working agent's final message",
      final_deliverable(transcript, ["Task Owner", "Expert Assistant", "Fact Checker"])
      == ("Expert Assistant", BRIEF)
      and final_deliverable(transcript[:2], ["Task Owner", "Expert Assistant"])
      == ("Expert Assistant", "")
      and final_deliverable([("Solo", "My answer.")], ["Solo"]) == ("Solo", "My answer.")
      and final_deliverable(transcript, []) == ("", ""))
suite = [value(), value("Mars year", ("Mars", "year"), 700, "Earth days", 1),
         coverage("Covers the moons", "The deliverable says how many moons Mars has.")]
calls = []
results = run_checks(suite, BRIEF, lambda prompt: (calls.append(prompt), json.dumps(
    dict(verdict="pass", evidence="Moons: 2", reason="States two.")))[1], "Expert Assistant")
rows = results["results"]
check("value checks are done by code and each coverage check takes one judge call",
      len(calls) == 1 and [r["status"] for r in rows] == [PASSED, FAILED, PASSED])
check("each result stores its status, expected, found, and evidence",
      all(set(r) == {"name", "kind", "status", "expected", "found", "evidence", "reason"}
          for r in rows)
      and rows[1]["expected"] == "700 Earth days (within 1%)"
      and rows[1]["found"] == "687 Earth days"
      and rows[1]["evidence"].startswith("A Martian year lasts 687 Earth days")
      and results["author"] == "Expert Assistant" and len(results["checked_at"]) == 19)
check("the summary counts the checks that passed",
      score(results) == (2, 3) and score_text(results) == "2/3"
      and summary_line(results) == "Correctness: 2 of 3 checks passed"
      and score_text({}) == "" and summary_line({}) == "" and score(None) == (0, 0))
empty = run_checks(suite, "  ", None, "Expert Assistant")
check("with no deliverable every check fails with that reason",
      [r["status"] for r in empty["results"]] == [FAILED] * 3
      and all(r["found"] == "no deliverable" and
              r["reason"] == "Expert Assistant produced no deliverable to check."
              for r in empty["results"]))
broken = run_checks([dict(name="Broken", kind=VALUE)], BRIEF)
check("a check that cannot be evaluated is recorded as failed, and nothing raises",
      broken["results"][0]["status"] == FAILED
      and broken["results"][0]["reason"].startswith("The check could not be evaluated:"))

# --------------------------------------------------------------------------
print("Correctness g: the offline stand-ins")
check("the stub reads the items a task lists after 'covering' and similar phrases",
      stub_items(MARS_TASK) == ["its diameter", "its distance from the Sun",
                                "the length of its day"]
      and stub_items("Write a guide that includes setup, usage and troubleshooting. Be brief.")
      == ["setup", "usage", "troubleshooting"]
      and stub_items(VENUS_TASK) == [])
mars = make_checks(MARS_TASK)
check("a Mars task whose listed items all have value checks needs no coverage check for them",
      [c["name"] for c in mars["checks"] if c["kind"] == COVERAGE]
      == ["States which definition of a Mars day is used"] and mars["added"] == [])
check("and value checks with reference figures for the quantities the task names",
      [(c["name"], c["expected"], c["unit"], c["tolerance_pct"])
       for c in mars["checks"] if c["kind"] == VALUE]
      == [("Mars diameter", 6779.0, "km", 2.0),
          ("Mars distance from the Sun", 227.9, "million km", 2.0),
          ("Mars rotation period", 24.6, "hours", 2.0)]
      and mars["dropped"] == [] and mars["note"] == "", str(mars["checks"]))
venus = make_checks(VENUS_TASK)
check("a Venus task that lists nothing gets one coverage check and all four figures",
      [(c["name"], c.get("expected"), c.get("unit")) for c in venus["checks"]]
      == [("Addresses the task", None, None), ("Venus diameter", 12104.0, "km"),
          ("Venus distance from the Sun", 108.2, "million km"),
          ("Venus rotation period", 243.0, "Earth days"), ("Venus year", 224.7, "Earth days")]
      and venus["checks"][0]["requirement"]
      == "The deliverable does what the task asks: Write a fact sheet about Venus.")
VENUS_DAY_TASK = "How long does a day on Venus last? Give its diameter too."
venus_day = make_checks(VENUS_DAY_TASK)
check("a Venus day task also gets the definition check, alongside its value checks",
      [(c["name"], c["kind"]) for c in venus_day["checks"]]
      == [("Addresses the task", COVERAGE), ("Venus diameter", VALUE),
          ("Venus rotation period", VALUE),
          ("States which definition of a Venus day is used", COVERAGE)]
      and venus_day["checks"][-1]["requirement"]
      == ("The deliverable states which definition of a day it uses for the length of "
          "Venus's day: the rotation period or the sunrise-to-sunrise solar day.")
      and venus_day["dropped"] == [], str(venus_day["checks"]))
check("a task that does not ask about the day gets no definition check",
      not any("definition" in c["name"] for c in venus["checks"])
      and not any("definition" in c["name"]
                  for c in make_checks("Give the diameter of Mars.")["checks"])
      and any("definition" in c["name"]
              for c in make_checks("State the day length of Mars.")["checks"]))
definition = venus_day["checks"][-1]
named = run_checks([definition], "A solar day on Venus, sunrise to sunrise, lasts about 117 "
                   "Earth days; its rotation period is 243 Earth days.", None, "Expert")
unnamed = run_checks([definition], "A day on Venus lasts 243 Earth days.", None, "Expert")
check("offline, a brief that names its definition passes it and one that does not fails",
      score(named) == (1, 1) and score(unnamed) == (0, 1)
      and unnamed["results"][0]["found"] == "not satisfied")
both = make_checks("Compare Mars and Venus.")
check("a task naming both planets stays inside the cap, with the overflow recorded",
      len(both["checks"]) == 8 and len(both["dropped"]) == 1
      and "at most 8 checks are kept" in both["dropped"][0])
check("a task about neither planet gets coverage checks only",
      [c["kind"] for c in make_checks("Plan a picnic for six people")["checks"]] == [COVERAGE]
      and stub_checks(MARS_TASK) == stub_checks(MARS_TASK))
stub_run = run_checks(mars["checks"], BRIEF, None, "Expert Assistant")
check("the stub flow checks a deliverable end to end with no model call",
      score(stub_run) == (4, 4) and stub_run["results"][2]["evidence"]
      == "A day on Mars lasts 24 hours 37 minutes.", summary_line(stub_run))
canned = run_checks(mars["checks"], "Lorem ipsum dolor sit amet.", None, "Expert Assistant")
check("the stub judge fails a deliverable that says nothing about the requirement",
      score(canned) == (0, 4)
      and json.loads(stub_judge("The deliverable covers its diameter.", "Lorem ipsum."))
      == dict(verdict="fail", evidence="", reason="No mention of diameter."))

# --------------------------------------------------------------------------
print("Correctness h: storage")
from session_store import SessionStore  # noqa: E402

tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
db = os.path.join(tmp.name, "correctness.db")
store = SessionStore(db)
sid = store.create_session(task_original=MARS_TASK, specified_task="", assistant_role="Expert",
                           user_role="Owner", platform="stub", model_name="STUB", mode="stub",
                           concise=True)
fresh = store.get_session(sid)
check("a new session has no checks and no results",
      fresh["correctness_checks"] == "" and fresh["correctness_results"] == ""
      and record_from_json(fresh["correctness_checks"])["checks"] == []
      and results_from_json(fresh["correctness_results"])["results"] == [])
store.set_correctness(sid, checks=record_to_json(mars))
only_checks = store.get_session(sid)
store.set_correctness(sid, results=results_to_json(stub_run))
store.close()
store = SessionStore(db)
saved = store.get_session(sid)
check("checks and results come back from the store exactly as saved",
      record_from_json(saved["correctness_checks"]) == mars
      and results_from_json(saved["correctness_results"]) == stub_run
      and only_checks["correctness_results"] == "")
store.set_correctness(sid, results="")
check("results can be cleared without touching the checks",
      store.get_session(sid)["correctness_results"] == ""
      and record_from_json(store.get_session(sid)["correctness_checks"]) == mars)
store.close()
check("unreadable stored text reads as no checks, not an error",
      record_from_json("{not json")["checks"] == [] and record_from_json(None)["note"] == ""
      and results_from_json("[1, 2]")["results"] == [] and record_to_json({}) == ""
      and results_to_json({}) == "" and record_to_json(failed) != "")

old = os.path.join(tmp.name, "before.db")
con = sqlite3.connect(old)
con.executescript("""
CREATE TABLE sessions (
    session_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL, task_original TEXT NOT NULL,
    specified_task TEXT NOT NULL DEFAULT '', assistant_role TEXT NOT NULL,
    user_role TEXT NOT NULL, platform TEXT NOT NULL DEFAULT '',
    model_name TEXT NOT NULL DEFAULT '', mode TEXT NOT NULL DEFAULT '',
    concise INTEGER NOT NULL DEFAULT 1, turn INTEGER NOT NULL DEFAULT 0,
    max_turns INTEGER NOT NULL DEFAULT 12, status TEXT NOT NULL DEFAULT 'in_progress',
    team_config TEXT NOT NULL DEFAULT '', run_group TEXT NOT NULL DEFAULT '');
CREATE TABLE messages (session_id INTEGER NOT NULL, seq INTEGER NOT NULL,
    speaker TEXT NOT NULL, text TEXT NOT NULL, PRIMARY KEY (session_id, seq));
CREATE TABLE guidance (session_id INTEGER NOT NULL, seq INTEGER NOT NULL,
    turn INTEGER NOT NULL, text TEXT NOT NULL, PRIMARY KEY (session_id, seq));
INSERT INTO sessions (created_at, updated_at, task_original, assistant_role, user_role,
    platform, model_name, status, turn)
  VALUES ('2026-12-06T09:00:00', '2026-12-06T09:05:00', 'An older session', 'Expert Assistant',
          'Task Owner', 'stub', 'STUB', 'done', 2);
INSERT INTO messages VALUES (1, 0, 'Expert Assistant', 'An older answer.');
""")
con.commit()
con.close()
first, second = SessionStore(old), SessionStore(old)     # the sidebar and the dashboard
columns = [r[1] for r in first.db.execute("PRAGMA table_info(sessions)")]
before = first.get_session(1)
check("a database from before the change gains both columns in place",
      columns[-2:] == ["correctness_checks", "correctness_results"]
      and before["task_original"] == "An older session" and before["turn"] == 2
      and before["messages"] == [("Expert Assistant", "An older answer.")])
check("a session saved before the change has no checks and shows none",
      before["correctness_checks"] == "" and before["correctness_results"] == ""
      and panel_html(record_from_json(before["correctness_checks"]),
                     results_from_json(before["correctness_results"])) == "")
first.set_correctness(1, checks=record_to_json(mars))
check("the migrated database then stores checks like a new one",
      record_from_json(second.get_session(1)["correctness_checks"]) == mars)
first.close()
second.close()
third = SessionStore(old)
check("opening the migrated database again changes nothing",
      [r[1] for r in third.db.execute("PRAGMA table_info(sessions)")] == columns
      and third._add_column("correctness_checks", "TEXT") is None)
third.close()

# --------------------------------------------------------------------------
print("Correctness i: the report")
pending = panel_html(mars, {})
check("before the run ends the checks are listed as pending, with what each expects",
      "4 checks written from the task before the run. Pending until the run ends."
      in pending and pending.count("<i>pending</i>") == 4
      and "6,779 km (within 2%)" in pending and "correctness-pass" not in pending
      and "pg-error" not in pending)
report = panel_html(dict(checks=suite, dropped=[], note="", source="sharpened goal"), results)
check("afterwards a summary line and one row per check, with a green mark or a red X",
      "<b>Correctness: 2 of 3 checks passed</b>" in report
      and report.count('class="correctness-pass" style="color:#16a34a"') == 2
      and report.count('class="pg-error correctness-fail" style="color:#dc2626"') == 1
      and "✓" in report and "✗" in report and "pending" not in report)
check("expected sits beside found, and the evidence is under the row",
      "<td>700 Earth days (within 1%)</td><td><span class=\"pg-error\" style=\"color:#dc2626\">"
      "687 Earth days</span></td>" in report
      and "Evidence: “A Martian year lasts 687 Earth days, or 1.88 Earth years.”" in report
      and "Off by 1.857%, outside the 1% tolerance." in report)
check("a passing report has nothing in red",
      "pg-error" not in panel_html(mars, stub_run)
      and "Correctness: 4 of 4 checks passed" in panel_html(mars, stub_run))
no_checks = panel_html(failed, {})
check("a run whose checks could not be written says so, in red",
      'class="pg-error"' in no_checks and "no checks were written for this run" in no_checks
      and "402" in no_checks and "<table" not in no_checks)
check("the report names the checks the system wrote from the task",
      f"Written by the system because the task asks for them: {LIST_NAME}."
      in panel_html(venus_list, {}) and "Written by the system" not in pending
      and "Written by the system" not in panel_html(plain, {}))
check("checks that were left out are listed, and the report says what the checks are",
      "Left out when the checks were written:" in panel_html(partly, {})
      and "carry the model's beliefs" in report
      and "Read the expected value before trusting a red X" in report)
check("the report escapes what it shows",
      "&lt;script&gt;" in panel_html(
          dict(checks=[coverage("<script>x</script>")], dropped=[], note="", source="task"), {})
      and "<script>" not in panel_html(
          dict(checks=[coverage("<script>x</script>")], dropped=[], note="", source="task"), {}))
check("correctness.py imports neither Gradio nor CAMEL",
      not any(line.strip().startswith(("import gradio", "from gradio", "import camel",
                                       "from camel"))
              for line in Path(correctness.__file__).read_text(encoding="utf-8").splitlines()))

# --------------------------------------------------------------------------
print("Correctness j: the session screen")
os.environ["PLAYGROUND_DB"] = os.path.join(tmp.name, "screen.db")
import gradio as gr  # noqa: E402

import playground  # noqa: E402
from evaluation import session_metrics, session_table  # noqa: E402
from model_config import STUB_MODEL  # noqa: E402
from playground import Playground  # noqa: E402
from team_config import AgentSpec, LEAD_ROLE, WORKER_ROLE  # noqa: E402

ui = playground.build_ui(default_stub=True)
fns, wiring = {}, {}
for f in ui.fns.values() if isinstance(ui.fns, dict) else ui.fns:
    name = getattr(f, "api_name", None) or f.name
    fns.setdefault(name, f.fn)
    wiring.setdefault(name, f)
ROWS = [dict(name="Task Owner", role=LEAD_ROLE, model=STUB_MODEL),
        dict(name="Expert Assistant", role=WORKER_ROLE, model=STUB_MODEL)]


def say(text):
    return lambda prompt: types.SimpleNamespace(
        terminated=False, info={}, msgs=[types.SimpleNamespace(content=text)])


def started(task=MARS_TASK, turns="3"):
    steps = list(fns["start"](Playground(), task, ROWS, False, True, turns, False))
    return steps, steps[-1][0]


steps, run = started()
check("Start writes the checks from the task before any agent has spoken",
      [c["name"] for c in run.checks["checks"]] == [c["name"] for c in mars["checks"]]
      and run.checks["source"] == "task as typed" and run.check_results == {}
      and not any(who in ("Task Owner", "Expert Assistant") for who, _t in run.transcript)
      and any("Writing this run&#x27;s correctness checks" in step[3]
              or "Writing this run's correctness checks" in step[3] for step in steps))
panel = fns["correctness_panel"](run)
check("after Start the panel lists the checks as pending",
      isinstance(panel, str) and "Pending until the run ends" in panel
      and panel.count("<i>pending</i>") == 4)
again = fns["correctness_panel"](run)
check("an unchanged panel is not redrawn on the next tick",
      not isinstance(again, str))
stored = SessionStore(os.environ["PLAYGROUND_DB"])
row = stored.get_session(run.session_id)
stored.close()
check("the checks are saved on the session record at Start",
      record_from_json(row["correctness_checks"]) == run.checks
      and row["correctness_results"] == "")

owner_lines = iter(["Please write the brief.", "Thank you. CAMEL_TASK_DONE"])
run.session.agents["Task Owner"].step = lambda prompt: say(next(owner_lines))(prompt)
run.session.agents["Expert Assistant"].step = say(BRIEF)
views = list(fns["runall"](run))
check("when the run is declared done the deliverable is checked automatically",
      run.done and score(run.check_results) == (4, 4)
      and run.check_results["author"] == "Expert Assistant"
      and any("Checking the deliverable against the run" in view[1] for view in views)
      and run.busy == "")
panel = fns["correctness_panel"](run)
check("the panel then shows the summary line and a row per check",
      "Correctness: 4 of 4 checks passed" in panel and panel.count("correctness-pass") == 4
      and "Evidence: “A day on Mars lasts 24 hours 37 minutes.”" in panel)
stored = SessionStore(os.environ["PLAYGROUND_DB"])
row = stored.get_session(run.session_id)
stored.close()
check("the results are saved on the session record",
      results_from_json(row["correctness_results"]) == run.check_results)
check("no line about correctness is added to the transcript",
      not any("Correctness" in text for _who, text in run.transcript))

_steps, limited = started(turns="1")
list(fns["runall"](limited))
check("a run that stops at its turn limit is checked too, and the stub's canned text fails",
      limited.terminated.startswith("Turn limit") and score(limited.check_results)[1] == 4
      and score(limited.check_results)[0] < 4
      and 'correctness-fail' in fns["correctness_panel"](limited))
_steps, stopped = started()
stopped.session.agents["Expert Assistant"].step = lambda prompt: types.SimpleNamespace(
    terminated=False, msgs=[], info={"termination_reasons": ["length"]})
list(fns["runall"](stopped))
check("a run stopped by an agent is checked, and with no deliverable every check fails",
      "stopped" in stopped.terminated and score(stopped.check_results) == (0, 4)
      and all(r["found"] == "no deliverable" for r in stopped.check_results["results"]))

reopened = Playground.reopen(run.session_id, os.environ["PLAYGROUND_DB"])
check("a reopened session has its checks and results back",
      reopened.checks == run.checks and reopened.check_results == run.check_results
      and "Correctness: 4 of 4 checks passed" in fns["correctness_panel"](reopened))
reopened.check_results = {}
pressed = list(fns["check_correctness"](reopened))
check("the Check correctness button checks a saved session again",
      score(reopened.check_results) == (4, 4) and "4 of 4 checks passed" in pressed[-1]
      and "Pending" in pressed[0] and reopened.busy == "")
blocks = list(ui.blocks.values())
buttons = [b for b in blocks if type(b).__name__ == "Button" and b.value == "Check correctness"]
panels = [b for b in blocks if type(b).__name__ == "Accordion"
          and str(b.label).startswith("Correctness")]
check("the session screen has a Correctness panel with a Check correctness button",
      len(buttons) == 1 and len(panels) == 1
      and [type(o).__name__ for o in wiring["check_correctness"].outputs] == ["HTML"]
      and [type(o).__name__ for o in wiring["correctness_panel"].outputs] == ["HTML"]
      and wiring["check_correctness"].outputs == wiring["correctness_panel"].outputs)
check("the panel is re-read by the same timer as the activity indicator",
      [b.value for b in blocks if type(b).__name__ == "Timer"] == [playground.activity.TICK_SECONDS])

legacy = Playground()
legacy.start("Plan a picnic", team=[AgentSpec("Task Owner", LEAD_ROLE, STUB_MODEL),
                                    AgentSpec("Expert Assistant", WORKER_ROLE, STUB_MODEL)],
             max_turns=2, specify=False)
check("a session with no checks shows no panel and is not checked",
      legacy.checks == {} and fns["correctness_panel"](legacy) == ""
      and legacy.check_correctness() == {} and legacy.check_results == {})
legacy.run_turns(1)
check("the button on such a session changes nothing",
      list(fns["check_correctness"](legacy)) == [""] and legacy.check_results == {})
_steps, early = started()
check("the button before any deliverable exists leaves the checks pending",
      "Pending" in list(fns["check_correctness"](early))[-1] and early.check_results == {})


def no_answer(prompt):
    raise RuntimeError("provider down")


live = Playground()
live.start("Plan a picnic", team=[AgentSpec("Task Owner", LEAD_ROLE, STUB_MODEL),
                                  AgentSpec("Expert Assistant", WORKER_ROLE, STUB_MODEL)],
           max_turns=2, specify=False)
live._on_stub = lambda: False
live._ask_with = lambda system: no_answer
record = live.make_checks()
check("when the test maker's call fails the run has no checks and goes on as before",
      record["checks"] == [] and "provider down" in record["note"]
      and len(live.run_turns(1)) >= 2 and live.check_correctness() == {}
      and "no checks were written for this run" in fns["correctness_panel"](live))
asked_with = []
live._ask_with = lambda system: (asked_with.append(system), lambda prompt: GOOD)[1]
live.make_checks()
live.transcript.append(("Expert Assistant", BRIEF))
live._ask_with = lambda system: (asked_with.append(system), lambda prompt: json.dumps(
    dict(verdict="pass", evidence="A day on Mars lasts 24 hours 37 minutes.", reason="Solar.")))[1]
live.check_correctness()
check("on a real model the test maker and the judge each get their own instructions",
      asked_with == [correctness.TEST_MAKER_SYSTEM, correctness.JUDGE_SYSTEM]
      and score(live.check_results) == (2, 2))

# --------------------------------------------------------------------------
print("Correctness k: the Evaluation tab")
stored = SessionStore(os.environ["PLAYGROUND_DB"])
sessions = stored.all_sessions()
stored.close()
metrics = [session_metrics(data) for data in sessions]
headers, table_rows = session_table(metrics)
by_id = {m.session_id: row for m, row in zip(metrics, table_rows)}
check("the sessions table has a Correctness column with passed / total",
      headers[-1] == "Correctness" and by_id[run.session_id][-1] == "4/4"
      and by_id[stopped.session_id][-1] == "0/4")
check("a session with no results shows nothing there",
      by_id[legacy.session_id][-1] == "" and by_id[early.session_id][-1] == ""
      and session_metrics(before).correctness == "")
config = playground.RunConfig(playground.CORE_TEAM, STUB_MODEL)
compared = playground.run_configuration(MARS_TASK, config, playground.known_models(
    playground.PLATFORMS), os.environ["PLAYGROUND_DB"], 2, "cmp-test")
stored = SessionStore(os.environ["PLAYGROUND_DB"])
cmp_row = stored.get_session(compared)
stored.close()
check("a comparison run writes no checks in this build",
      cmp_row["correctness_checks"] == "" and cmp_row["correctness_results"] == ""
      and session_metrics(cmp_row).correctness == "")

# --------------------------------------------------------------------------
print("Stress-test fixes: the done signal is not a deliverable; the default stub run")
SOLO_ANSWER = "Mars has a diameter of 6,779 km."
check("a one-agent team's done signal is skipped; its answer is the deliverable",
      final_deliverable([("Solo", SOLO_ANSWER), ("Solo", "CAMEL_TASK_DONE")], ["Solo"])
      == ("Solo", SOLO_ANSWER)
      and final_deliverable([("Solo", SOLO_ANSWER), ("Solo", " **CAMEL_TASK_DONE.** ")], ["Solo"])
      == ("Solo", SOLO_ANSWER))
check("an answer that ends with the done word is still the deliverable",
      final_deliverable([("Solo", "draft"), ("Solo", SOLO_ANSWER + " CAMEL_TASK_DONE")], ["Solo"])
      == ("Solo", SOLO_ANSWER + " CAMEL_TASK_DONE"))
check("a team that only ever said the done word has no deliverable",
      final_deliverable([("Solo", "CAMEL_TASK_DONE")], ["Solo"]) == ("Solo", ""))
default_steps = list(fns["start"](Playground(), MARS_TASK, ROWS, True, True, "2", True))
default_run = default_steps[-1][0]
check("a default stub run (sharpening ticked) keeps the typed task as its goal",
      default_run.specified_task == "" and default_run.checks["source"] == "task as typed"
      and "Lorem Ipsum" not in default_steps[-1][3].split("**Team:**")[0]
      and [c["name"] for c in default_run.checks["checks"]] == [c["name"] for c in mars["checks"]])
default_passed, default_total = correctness.score(default_run.check_results)
check("... and its canned replies fail the checks: no pass on Lorem Ipsum",
      default_total == len(mars["checks"]) and default_passed == 0
      and "Lorem Ipsum" not in str(fns["correctness_panel"](default_run)).split("Evidence")[0],
      f"{default_passed}/{default_total}")

# --------------------------------------------------------------------------
print("Audit fixes: key-shaped text in a test-maker or judge failure is hidden")
from camel.agents import ChatAgent  # noqa: E402

QUOTED_KEY = "sk-or-v1-FAKEFAKE0000000000000000000000000000"


def quotes_key(self, prompt, *args, **kwargs):
    raise RuntimeError("Error code: 401 - {'error': {'message': 'Incorrect API key provided: "
                       + QUOTED_KEY + ". You can find your key at the dashboard.'}}")


_steps, leaky_run = started(turns="2")
leaky_run.run_turns(1)
leaky_run._on_stub = lambda: False        # as on a real model whose provider rejects the key
real_step = ChatAgent.step
ChatAgent.step = quotes_key
try:
    made = leaky_run.make_checks()
    maker_panel = str(fns["correctness_panel"](leaky_run))
    leaky_run.checks = correctness.make_checks(leaky_run.task_original, None, "task as typed")
    judged = leaky_run.check_correctness()
    judge_panel = str(fns["correctness_panel"](leaky_run))
finally:
    ChatAgent.step = real_step
stored = SessionStore(os.environ["PLAYGROUND_DB"])
leaky_row = stored.get_session(leaky_run.session_id)
stored.close()
check("a test-maker failure that quotes an API key is shown and saved with the key hidden",
      made["checks"] == [] and "The test maker's model call failed" in made["note"]
      and "sk-[hidden]" in made["note"] and "FAKEFAKE" not in made["note"]
      and "FAKEFAKE" not in maker_panel, made["note"][:150])
judge_reasons = [r["reason"] for r in judged.get("results", []) if "judge's model call failed" in r["reason"]]
check("a judge failure that quotes an API key is shown and saved with the key hidden",
      judge_reasons and all("sk-[hidden]" in r and "FAKEFAKE" not in r for r in judge_reasons)
      and "FAKEFAKE" not in judge_panel
      and "FAKEFAKE" not in str(leaky_row["correctness_checks"]) + str(leaky_row["correctness_results"]),
      judge_reasons[0][:150] if judge_reasons else "no judge failure recorded")

# --------------------------------------------------------------------------
print()
if FAILURES:
    print(f"RESULT: {len(FAILURES)} check(s) failed: {FAILURES}")
    sys.exit(1)
print("RESULT: all checks passed")
