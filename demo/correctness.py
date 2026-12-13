"""The correctness screen for the CAMEL Playground (SENG 691 Phase 3,
Feature 2): spec-first checks written from the task before a run, checked
against the run's deliverable when it ends, and shown like a unit test report.

The design is spec-first. The checks are written from the task text alone
(the sharpened goal when sharpening ran, otherwise the task as typed), before
the first agent speaks. They never see the transcript or any answer, so they
cannot be fitted to what the team happened to produce.

This module has no Gradio and no CAMEL in it, so it can be unit tested on its
own. The Playground supplies the model calls as plain functions.

  * `make_checks`: the test maker. One model call, asked for strict JSON,
    read defensively in the orchestrator's pattern. A malformed check is
    dropped and the reason kept in the record; a total failure returns no
    checks and a plain reason, and the run goes on as it would have. It never
    raises. At most MAX_CHECKS checks. Coverage of what the task explicitly
    asks for is not left to the model: `task_elements` reads those elements
    from the task and `reconcile` adds a coverage check for any element that
    has neither a coverage check nor a value check on the same quantity,
    then trims to the cap in a fixed priority. Two kinds:
      - value: a quantity the deliverable should state, with the expected
        number, its unit, and a tolerance in percent (DEFAULT_TOLERANCE_PCT
        when the model gives none), plus keywords that locate the quantity.
      - coverage: a requirement from the task's wording, judged in words.
  * `run_checks`: checks a deliverable. Value checks are done by code:
    `find_figures` reads the numbers and their units, `convert` brings common
    unit pairs together (km and miles, hours and Earth days, and so on), and
    the figure stated in a sentence about the check's own quantity is
    compared inside the tolerance. When no sentence is about that quantity
    the check says no figure was found; it never grades another quantity's
    number. Coverage checks take one judge call each, which must answer
    pass or fail and quote the sentence it relied on. A check that cannot be
    evaluated (no figure found, the judge call failed, a pass with no quote
    from the deliverable) is recorded as failed with the reason, never passed.
  * `final_deliverable`: the text under test, the expert's last message.
  * `record_to_json` / `record_from_json`, `results_to_json` /
    `results_from_json`: what the session store keeps, in two columns.
  * `summary_line`, `score`, `panel_html`: the report.
  * `stub_checks` and `stub_judge`: the offline stand-ins, deterministic and
    documented, so the whole flow works with no API key.

The limit of all this: a generated check carries the beliefs of the model
that wrote it. A wrong expected value fails a correct deliverable in red.
The expected value is always shown beside what was found so a person can
spot a bad test. This is a verification harness, not ground truth.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from html import escape

MAX_CHECKS = 8
DEFAULT_TOLERANCE_PCT = 2.0
VALUE, COVERAGE = "value", "coverage"
PASSED, FAILED = "passed", "failed"
PASS_COLOR = "#16a34a"

TEST_MAKER_SYSTEM = """You write the acceptance checks for a task before any work \
on it begins. You are given only the task. A team will later produce a written \
deliverable for it, and your checks will be run against that deliverable like unit \
tests. You never see the deliverable.

Write at most 8 checks, of two kinds:
- "value": a quantity the deliverable should state. Give the expected number, its \
unit, a tolerance in percent, and 1 to 4 keywords that would appear beside that \
quantity in the text. Use it only for a figure a reader could verify against a \
reference source (an encyclopedia, a standards body, an official data sheet).
- "coverage": a requirement taken from the task's own wording that the deliverable \
must satisfy, written as one sentence a reader can judge true or false of the text.

Rules:
- Every check must be one a reader could verify against the task or a reference \
source. No checks on style or quality.
- Definitions: when the task asks for a quantity that is commonly measured or \
defined in more than one standard way, you MUST include a coverage check requiring \
the deliverable to state which definition it used for that quantity. Examples of the \
kind: a day can be a rotation period or a sunrise-to-sunrise solar day; a distance \
can be a mean orbital distance or a current distance; a diameter can be mean or \
equatorial. That check's requirement must name the quantity and require the \
deliverable to name its definition.
- Only check what this task asks for. Do not add figures the task does not call for.
- Coverage checks for the elements the task explicitly asks for (the items it lists, \
and anything it says to list or include) are mandatory and will be added by the system \
if you omit them, so spend your own choices on value and definition checks.
- If you are not sure of a figure, leave that value check out.

Reply with one JSON object and nothing else, in exactly this shape:
{"checks": [
 {"name": "<short name>", "kind": "value", "keywords": ["<word>", "<word>"], \
"expected": <number>, "unit": "<unit>", "tolerance_pct": <number>},
 {"name": "<short name>", "kind": "coverage", "requirement": "<one sentence>"}
]}"""

JUDGE_SYSTEM = """You judge whether a written deliverable satisfies one requirement. \
Judge only what the text says. Do not use outside knowledge to fill gaps, and do not \
give credit for something the text does not state.

Reply with one JSON object and nothing else, in exactly this shape:
{"verdict": "<pass|fail>", "evidence": "<the one sentence copied word for word from \
the deliverable that your verdict rests on, or empty if there is none>", \
"reason": "<one short line>"}"""


def maker_prompt(task: str) -> str:
    """The test maker's input: the task, and nothing else."""
    return f"Task: {(task or '').strip()}"


def judge_prompt(requirement: str, deliverable: str) -> str:
    return (f"Requirement: {requirement.strip()}\n\n"
            f"Deliverable:\n\"\"\"\n{deliverable.strip()}\n\"\"\"")


# ----- reading the test maker's answer ----------------------------------------
def _one_line(value, limit: int | None = None) -> str:
    text = " ".join(str(value).split()) if isinstance(value, (str, int, float)) \
        and not isinstance(value, bool) else ""
    if limit is None or len(text) <= limit:
        return text
    return text[:limit - 1].rstrip() + "…"


def _load_json(text):
    """The JSON object or list inside a model's answer, or None."""
    if not isinstance(text, str) or not text.strip():
        return None
    body = text.strip()
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end <= start:
        start, end = body.find("["), body.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(body[start:end + 1])
    except ValueError:
        return None


def to_number(value):
    """A number from what a model wrote: 6779, "6,779", "227.9". None if it
    is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        text = value.strip().replace(",", "").replace("−", "-")
        try:
            number = float(text)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def parse_checks(text, cap: int | None = MAX_CHECKS) -> tuple[list, list, str]:
    """Read the test maker's answer defensively.

    Returns (checks, dropped, problem). `checks` are the well-formed checks,
    at most `cap` (None for no cap: `make_checks` reads them all and lets
    `reconcile` trim by priority); `dropped` says why each other one was
    left out; `problem` is '' when the answer was read, otherwise a plain
    sentence saying why it could not be (and then there are no checks)."""
    if not isinstance(text, str) or not text.strip():
        return [], [], "The test maker returned an empty answer."
    data = _load_json(text)
    if data is None:
        return [], [], "The test maker's answer was not in the expected format."
    if isinstance(data, dict):
        data = data.get("checks")
    if not isinstance(data, list):
        return [], [], "The test maker's answer did not contain a list of checks."
    checks, dropped, names = [], [], set()
    for position, item in enumerate(data, 1):
        if not isinstance(item, dict):
            dropped.append(f"Check {position}: it is not a check.")
            continue
        name = _one_line(item.get("name", ""), 80)
        label = f"'{name}'" if name else f"Check {position}"
        kind = _one_line(item.get("kind", ""), 20).lower()
        if not name:
            dropped.append(f"{label}: it has no name.")
            continue
        if name.lower() in names:
            dropped.append(f"{label}: there is already a check with that name.")
            continue
        if kind == VALUE:
            expected = to_number(item.get("expected"))
            if expected is None:
                dropped.append(f"{label}: its expected value is not a number.")
                continue
            keywords = item.get("keywords")
            if isinstance(keywords, str):
                keywords = keywords.split(",")
            keywords = [_one_line(k, 40) for k in keywords] if isinstance(keywords, list) else []
            keywords = list(dict.fromkeys(k for k in keywords if k))[:6]
            if not keywords:
                dropped.append(f"{label}: it has no keywords to locate the quantity.")
                continue
            tolerance = to_number(item.get("tolerance_pct"))
            if tolerance is None or not 0 <= tolerance <= 100:
                tolerance = DEFAULT_TOLERANCE_PCT
            check = dict(name=name, kind=VALUE, keywords=keywords, expected=expected,
                         unit=_one_line(item.get("unit", ""), 40), tolerance_pct=tolerance)
        elif kind == COVERAGE:
            requirement = _one_line(item.get("requirement", ""))
            if not requirement:
                dropped.append(f"{label}: it has no requirement.")
                continue
            check = dict(name=name, kind=COVERAGE, requirement=requirement)
        else:
            dropped.append(f"{label}: its kind is not 'value' or 'coverage'.")
            continue
        if cap is not None and len(checks) >= cap:
            dropped.append(f"{label}: at most {cap} checks are kept.")
            continue
        checks.append(check)
        names.add(name.lower())
    return checks, dropped, ""


def make_checks(task: str, ask=None, source: str = "task") -> dict:
    """The test maker step: the run's checks, written from the task alone.

    `task` is the effective task text; `ask` a function prompt -> answer text
    for the live call (it holds TEST_MAKER_SYSTEM), or None to use the
    offline stand-in; `source` says which text the checks were written from.
    Returns the record the session keeps: {"checks", "dropped", "added",
    "note", "source"}; `added` names the coverage checks the code wrote
    because the task asks for those elements and the answer had no check for
    them. Never raises: a failure is a record with no checks and a note."""
    record = dict(checks=[], dropped=[], added=[], note="", source=source)
    try:
        task = (task or "").strip()
        if not task:
            record["note"] = "There was no task to write checks from."
            return record
        try:
            answer = stub_checks(task) if ask is None else ask(maker_prompt(task))
        except Exception as exc:
            record["note"] = f"The test maker's model call failed: {_one_line(str(exc), 160)}"
            return record
        checks, dropped, problem = parse_checks(answer, cap=None)
        if problem:
            record["note"] = problem
            return record
        # The guarantee: whatever the answer held, every element the task
        # explicitly asks for has a coverage check, and the cap is applied
        # in a fixed priority.
        checks, trimmed, added = reconcile(checks, task)
        record.update(checks=checks, dropped=dropped + trimmed, added=added)
        if not checks:
            record["note"] = ("None of the test maker's checks were well formed."
                              if dropped else "The test maker wrote no checks for this task.")
        return record
    except Exception as exc:   # the test maker never raises into the UI
        return dict(checks=[], dropped=[], added=[], source=source,
                    note=f"The test maker hit an unexpected problem: {_one_line(str(exc), 160)}")


# ----- the task's explicit elements: a guarantee in code ------------------------
# The phrases after which a task lists what the deliverable should contain.
LIST_PHRASES = ("covering", "that covers", "which covers", "covers", "cover",
                "including", "that includes", "includes", "include",
                "with sections on", "listing", "describing", "explaining",
                "discussing", "addressing")
# "cover letter" and the like name a thing; they do not start a list.
_NOT_A_LIST = r"(?!\s+(?:letter|page|art|image|photo|story|sheet)s?\b)"
_LISTING = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in sorted(LIST_PHRASES, key=len, reverse=True))
    + r")\b" + _NOT_A_LIST + r":?\s+(?P<items>.+)", re.IGNORECASE)
# An imperative ask for one more element: "then list ...", "List ...",
# "end with ...", "followed by ...".
_ASK = re.compile(
    r"(?:\b(?:and then|then|and|also|finally|lastly)\s+|^\s*)(?:list|enumerate)\b:?\s+(?P<list>.+)"
    r"|\b(?:end|finish|close|conclude)\s+with\s+(?P<end>.+)"
    r"|\bfollowed\s+by\s+(?P<after>.+)", re.IGNORECASE)
_STOPWORDS = frozenset(
    "a an the and or of to in on for with from by at as is are be it its this that "
    "these those their his her your our deliverable covers cover covering task asks "
    "does what which how why when where who each every any all both into about "
    "you would should could will them includes include".split())


def task_elements(task: str) -> list:
    """The elements a task explicitly asks the deliverable to contain, in
    the order the task names them: dicts with `text` and `verb`.

    Two readings, sentence by sentence. A listing: the items after a phrase
    like "covering" or "including", split on commas and "and" (verb
    "covers"). An imperative ask: "then list ...", a sentence that starts
    "List ...", "end with ...", "followed by ..." (verb "includes"; a list
    reads "a list of ..."). [] when the task names no such element."""
    text = " ".join((task or "").split())
    elements, seen = [], set()

    def add(item: str, verb: str) -> None:
        item = item.strip(" .:,;")
        if item and item.lower() not in seen and element_keywords(item):
            seen.add(item.lower())
            elements.append(dict(text=item, verb=verb))

    for sentence in re.split(r"(?<=[.;!?])\s+", text):
        sentence = sentence.strip().rstrip(".;!?")
        ask = _ASK.search(sentence)
        listing = _LISTING.search(sentence[:ask.start()] if ask else sentence)
        if listing:
            for part in re.split(r",|\band\b|\bas well as\b|&", listing.group("items")):
                if len(part.split()) <= 8:
                    add(part, "covers")
        if ask:
            if ask.group("list"):
                add("a list of " + re.sub(r"^(?:of|out|down)\s+", "", ask.group("list").strip(),
                                          flags=re.IGNORECASE), "includes")
            else:
                add(ask.group("end") or ask.group("after"), "includes")
    return elements


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


# Words that ask for a quantity without naming it: "how long a day lasts"
# and "the length of its day" are both about the day.
_QUANTITY_WORDS = frozenset("long last lasts length take takes many much big large far".split())


def element_keywords(text: str) -> list:
    """The words that identify an element: its content words, plurals
    folded, without the words that only ask how much."""
    return list(dict.fromkeys(_stem(w) for w in _words(text)
                              if w not in _STOPWORDS and w not in _QUANTITY_WORDS
                              and len(w) > 2))


def _overlap(keys: list, text: str) -> float:
    """The share of an element's keywords found among the words of `text`."""
    if not keys:
        return 0.0
    have = {_stem(w) for w in _words(text)}
    hits = sum(1 for k in keys if k in have or any(
        len(k) >= 4 and len(h) >= 4 and (h.startswith(k) or k.startswith(h)) for h in have))
    return hits / len(keys)


def element_check(element: dict) -> dict:
    """The code-written coverage check for one element of the task."""
    verb, text = element["verb"], element["text"]
    return dict(name=_one_line(f"{verb.capitalize()} {text}", 80), kind=COVERAGE,
                requirement=f"The deliverable {verb} {text}.")


def is_definition(check: dict) -> bool:
    """Is this a definition check: a coverage check that the deliverable
    states which definition of a quantity it used?"""
    return check.get("kind") == COVERAGE and bool(re.search(
        r"\bdefin", f"{check.get('name', '')} {check.get('requirement', '')}".lower()))


MATCH_SHARE = 0.6


def covers_element(check: dict, element: dict) -> bool:
    """Is this a coverage check for the element? It is when at least 60
    percent of the element's keywords appear in its name or requirement. A
    definition check never counts: it tests a definition, not the element."""
    if check.get("kind") != COVERAGE or is_definition(check):
        return False
    return _overlap(element_keywords(element["text"]),
                    f"{check.get('name', '')} {check.get('requirement', '')}") >= MATCH_SHARE


def targets_element(check: dict, element: dict, keywords_only: bool = False) -> bool:
    """Is this a value check on the element's quantity? It is when at least
    60 percent of the element's keywords appear in the check's keywords or
    name (the same overlap rule as for coverage checks). A value check that
    finds its figure shows the deliverable covers that quantity, so the
    element needs no coverage check of its own."""
    if check.get("kind") != VALUE:
        return False
    text = " ".join(str(k) for k in check.get("keywords") or [])
    if not keywords_only:
        text += f" {check.get('name', '')}"
    return _overlap(element_keywords(element["text"]), text) >= MATCH_SHARE


def reconcile(checks: list, task: str) -> tuple[list, list, list]:
    """Make the suite cover what the task explicitly asks for, and fit the cap.

    An element of the task (`task_elements`) counts as covered when either
    a coverage check matches it or a value check targets the same quantity
    (each check stands for one element at most). Only for an element with
    neither is a code-written coverage check added. Then, if there are more
    than MAX_CHECKS, checks are left out in this fixed priority:
      1. value checks first, the last the model returned going first. A
         value check that stands for an element of the task is kept: leaving
         it out would only put a coverage check in the same slot;
      2. then coverage checks the model wrote that match no element of the
         task and are not definition checks;
      3. then definition checks, only if still over the cap;
      4. task-explicit coverage checks are never left out. If the task names
         more than MAX_CHECKS elements, the first MAX_CHECKS are kept.
    Returns (checks, dropped, added): the suite (the added checks first, in
    the task's order, then the model's in the order it returned them), why
    each left-out check went, and the names of the added checks."""
    checks = list(checks or [])
    elements = task_elements(task)
    dropped = []
    for element in elements[MAX_CHECKS:]:
        dropped.append(f"'{element_check(element)['name']}': at most {MAX_CHECKS} checks are "
                       "kept, and the task names more elements than that.")
    required, added = set(), []       # `required`: checks that stand for an element
    names = {c.get("name", "").lower() for c in checks}

    def first(test):
        return next((i for i, c in enumerate(checks) if i not in required and test(c)), None)

    for element in elements[:MAX_CHECKS]:
        # A coverage check first; else a value check on the same quantity,
        # preferring one whose own keywords name it over one matched by name.
        match = first(lambda c: covers_element(c, element))
        if match is None:
            match = first(lambda c: targets_element(c, element, keywords_only=True))
        if match is None:
            match = first(lambda c: targets_element(c, element))
        if match is not None:
            required.add(match)
            continue
        new = element_check(element)
        if new["name"].lower() in names:
            new["name"] = _one_line(new["name"], 64) + " (from the task)"
        names.add(new["name"].lower())
        added.append(new)
    over = len(added) + len(checks) - MAX_CHECKS
    out = set()
    if over > 0:
        tiers = (
            ([i for i, c in enumerate(checks) if c.get("kind") == VALUE and i not in required],
             "and value checks are trimmed first."),
            ([i for i, c in enumerate(checks) if c.get("kind") != VALUE
              and i not in required and not is_definition(c)],
             "and the elements the task asks for come first."),
            ([i for i, c in enumerate(checks) if i not in required and is_definition(c)],
             "and the elements the task asks for left no room."),
        )
        reasons = {}
        for indexes, why in tiers:
            for i in reversed(indexes):
                if len(out) >= over:
                    break
                out.add(i)
                reasons[i] = why
        dropped += [f"'{checks[i].get('name', '')}': at most {MAX_CHECKS} checks are kept, "
                    f"{reasons[i]}" for i in sorted(out)]
    kept = [c for i, c in enumerate(checks) if i not in out]
    return added + kept, dropped, [c["name"] for c in added]


# ----- figures and units ------------------------------------------------------
# Each unit: (dimension, factor to the dimension's base unit, offset). The
# bases are km, hours, kg, degrees Celsius, and percent. Temperatures are the
# only units with an offset.
SOL_HOURS = 24.6597          # one Mars solar day
YEAR_HOURS = 365.25 * 24
_UNITS = (
    (("kilometers", "kilometres", "kilometer", "kilometre", "km"), ("length", 1.0, 0.0)),
    (("meters", "metres", "meter", "metre", "m"), ("length", 0.001, 0.0)),
    (("miles", "mile", "mi"), ("length", 1.609344, 0.0)),
    (("astronomical units", "astronomical unit", "au"), ("length", 149597870.7, 0.0)),
    (("earth years", "earth year", "years", "year", "yr"), ("time", YEAR_HOURS, 0.0)),
    (("earth days", "earth day", "days", "day", "d"), ("time", 24.0, 0.0)),
    (("sols", "sol"), ("time", SOL_HOURS, 0.0)),
    (("hours", "hour", "hrs", "hr", "h"), ("time", 1.0, 0.0)),
    (("minutes", "minute", "mins", "min"), ("time", 1 / 60, 0.0)),
    (("seconds", "second", "secs", "sec", "s"), ("time", 1 / 3600, 0.0)),
    (("kilograms", "kilogram", "kg"), ("mass", 1.0, 0.0)),
    (("grams", "gram", "g"), ("mass", 0.001, 0.0)),
    (("tonnes", "tonne", "metric tons", "metric ton"), ("mass", 1000.0, 0.0)),
    (("pounds", "pound", "lbs", "lb"), ("mass", 0.45359237, 0.0)),
    (("degrees celsius", "degree celsius", "°c", "celsius"), ("temperature", 1.0, 0.0)),
    (("degrees fahrenheit", "degree fahrenheit", "°f", "fahrenheit"),
     ("temperature", 5 / 9, -32 * 5 / 9)),
    (("kelvins", "kelvin", "k"), ("temperature", 1.0, -273.15)),
    (("percent", "per cent", "%"), ("percent", 1.0, 0.0)),
)
UNITS = {alias: spec for aliases, spec in _UNITS for alias in aliases}
SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
# Longest alias first, so "earth days" wins over "d" and "km" over "k".
_ALIASES = sorted(UNITS, key=len, reverse=True)
_UNIT_RE = "|".join(re.escape(a) for a in _ALIASES)
_FIGURE = re.compile(
    r"(?<![\w.,])(?P<sign>[-−])?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?"
    r"(?:\s*[×x]\s*10\s*\^?\s*(?P<exp>\d{1,2}))?"
    r"(?:[\s-]*(?P<scale>thousand|million|billion|trillion)\b)?"
    rf"(?:[\s-]*(?P<unit>{_UNIT_RE})(?![A-Za-z]))?",
    re.IGNORECASE)


def parse_unit(unit: str):
    """A check's unit as (dimension, factor, offset, label), reading a scale
    word in it ("million km"). An unknown unit is its own dimension, so it
    only matches a figure written with the same word."""
    words = " ".join((unit or "").lower().replace("-", " ").split())
    scale = 1.0
    for word, factor in SCALES.items():
        if words.startswith(word + " ") or words == word:
            scale, words = factor, words[len(word):].strip()
            break
    if words in UNITS:
        dimension, factor, offset = UNITS[words]
        return dimension, factor * scale, offset, words
    if not words:
        return "", scale, 0.0, ""
    return "unit:" + words.rstrip("s"), scale, 0.0, words


def convert(value: float, from_unit: str, to_unit: str):
    """`value` in `from_unit`, expressed in `to_unit`; None when the two are
    not the same kind of quantity. convert(4212, "miles", "km") is about 6779."""
    dim_a, factor_a, offset_a, _ = parse_unit(from_unit)
    dim_b, factor_b, offset_b, _ = parse_unit(to_unit)
    if dim_a != dim_b:
        return None
    return (value * factor_a + offset_a - offset_b) / factor_b


def find_figures(text: str) -> list:
    """Every figure in the text, in order: dicts with `value` (in the unit as
    written, scale words applied), `unit` (the alias as written, lower case,
    or ''), `start`, `end`, and `text`. "227.9 million km" is one figure of
    227,900,000 km; "24 hours 37 minutes" is one figure of 24.62 hours."""
    figures = []
    for m in _FIGURE.finditer(text or ""):
        value = float(m.group("int").replace(",", "") + (m.group("frac") or ""))
        if m.group("exp"):
            value *= 10 ** int(m.group("exp"))
        if m.group("scale"):
            value *= SCALES[m.group("scale").lower()]
        if m.group("sign"):
            value = -value
        unit = (m.group("unit") or "").lower()
        # A single letter is only a unit when written as one: "5 m", "300 K".
        if len(unit) == 1 and unit != "%":
            written = m.group("unit")
            if (unit == "k" and written != "K") or (unit != "k" and written != written.lower()):
                unit = ""
        end = m.end("unit") if unit else (m.end("scale") if m.group("scale") else
                                          m.end("exp") if m.group("exp") else
                                          m.end("frac") if m.group("frac") else m.end("int"))
        figures.append(dict(value=value, unit=unit, start=m.start(), end=end,
                            text=text[m.start():end]))
    # "24 hours 37 minutes": a time followed at once by a smaller time is one figure.
    merged, i = [], 0
    while i < len(figures):
        fig = figures[i]
        while i + 1 < len(figures):
            nxt = figures[i + 1]
            a, b = UNITS.get(fig["unit"]), UNITS.get(nxt["unit"])
            gap = text[fig["end"]:nxt["start"]]
            if not (a and b and a[0] == b[0] == "time" and b[1] < a[1]
                    and re.fullmatch(r"\s*(?:,|and|,\s*and)?\s*", gap)):
                break
            fig = dict(value=fig["value"] + nxt["value"] * b[1] / a[1], unit=fig["unit"],
                       start=fig["start"], end=nxt["end"],
                       text=text[fig["start"]:nxt["end"]])
            i += 1
        merged.append(fig)
        i += 1
    return merged


def split_sentences(text: str) -> list:
    """(start, sentence) pairs. Lines and bullet points are their own
    sentences; a full stop inside a number, before a number, or after a
    common abbreviation ("approx.") does not end one."""
    out = []
    for line in re.finditer(r"[^\n]+", text or ""):
        offset, body = line.start(), line.group()
        for piece in re.finditer(
                r".+?(?:(?<!approx)(?<!e\.g)(?<!i\.e)(?<!vs)(?<!ca)(?<!est)[.!?]"
                r"(?=\s+[\"'A-Z(*_\[])|$)", body):
            sentence = piece.group().strip()
            if sentence:
                out.append((offset + piece.start() + len(piece.group()) - len(piece.group().lstrip()),
                            sentence))
    return out


def _clean(sentence: str) -> str:
    """A sentence as evidence: markdown marks and list bullets removed."""
    text = re.sub(r"[*_`#]+", "", sentence)
    return re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", text).strip()


def _format(value: float) -> str:
    if value != value or value in (float("inf"), float("-inf")):
        return str(value)
    if abs(value) >= 1000:
        return f"{value:,.0f}" if abs(value - round(value)) < 0.05 else f"{value:,.1f}"
    return f"{value:.4g}"


def expected_text(check: dict) -> str:
    """A check's expectation as the report shows it."""
    if check.get("kind") == VALUE:
        unit = f" {check['unit']}" if check.get("unit") else ""
        return f"{_format(check['expected'])}{unit} (within {_format(check['tolerance_pct'])}%)"
    return check.get("requirement", "")


def within_tolerance(found: float, expected: float, tolerance_pct: float) -> bool:
    """Is `found` within `tolerance_pct` percent of `expected`? An expected
    value of zero allows no difference at all."""
    return abs(found - expected) <= abs(expected) * tolerance_pct / 100 + 1e-12


# Words in a check's keywords that never tell one quantity from another:
# units (taken from the unit table, except "day" and "year", which also name
# quantities) and general words. A sentence is about a check's quantity only
# when it has one of the check's other, distinctive, keywords.
_QUANTITY_NOUNS = frozenset(("day", "year"))
_UNIT_WORDS = frozenset(w for alias in UNITS for w in re.findall(r"[a-z]+", alias)) \
    - _QUANTITY_NOUNS
_GENERIC_WORDS = frozenset(
    "earth approximately approx about roughly around nearly almost average mean typical "
    "period time length long value number figure amount total measure measured planet "
    "per the and for from with its".split()) | frozenset(SCALES)


def _key(word: str) -> str:
    """A word as it is compared: lower case, a plural "s" folded."""
    word = word.lower()
    return word[:-1] if len(word) > 3 and word.endswith("s") \
        and not word.endswith(("ss", "us", "is")) else word


def _same_word(key: str, word: str) -> bool:
    """Is `word` the keyword `key`, or a form of it (orbit, orbital, orbits)?"""
    key, word = _key(key), _key(word)
    return key == word or (len(key) >= 4 and len(word) >= 4
                           and (word.startswith(key) or key.startswith(word)))


def distinctive_keywords(check: dict, shared=()) -> list:
    """The words of a check's keywords that name its quantity: unit words
    (km, miles, days, hours) and general words (Earth, approximately,
    period) are removed. `shared` are words every value check of the suite
    uses, such as the subject's name; they are removed too, unless nothing
    else is left."""
    words = []
    for keyword in check.get("keywords") or []:
        for word in re.findall(r"[a-z0-9]+", str(keyword).lower()):
            if len(word) < 3 or word in _UNIT_WORDS or word in _GENERIC_WORDS:
                continue
            if _key(word) not in (_key(w) for w in words):
                words.append(word)
    narrowed = [w for w in words if _key(w) not in set(shared)]
    return narrowed or words


def shared_keywords(checks) -> set:
    """The distinctive words every value check of a suite has in common
    (with two or more value checks): the subject, not a quantity."""
    sets = [{_key(w) for w in distinctive_keywords(c)} for c in checks or []
            if isinstance(c, dict) and c.get("kind") == VALUE]
    return set.intersection(*sets) if len(sets) >= 2 else set()


def check_value(check: dict, deliverable: str, shared=()) -> dict:
    """One value check, done by code.

    The deliverable is read sentence by sentence. A sentence is about the
    check's quantity only when it has at least one of the check's
    distinctive keywords (`distinctive_keywords`); a word that is part of a
    figure ("687 Earth days") is that figure's unit and does not count. Of
    the sentences that qualify and state a figure of the right kind, the one
    with the most distinctive keywords is graded, the first on a tie. If a
    figure there, converted to the check's unit, is within the tolerance,
    the check passes on that figure; otherwise it fails on the figure there
    closest to the expected value.

    The check abstains rather than grade another quantity's number: when no
    sentence has a distinctive keyword, or none of those states a figure of
    the right kind, it is recorded as failed with the reason that no figure
    was found for this quantity.

    The limit of this: it reads words and numbers, not grammar. When one
    sentence states two figures of the same kind, it cannot tell which one
    belongs to the quantity, and it passes if either is right. The evidence
    sentence is shown so a person can see what the check rested on."""
    result = dict(name=check["name"], kind=VALUE, status=FAILED,
                  expected=expected_text(check), found="", evidence="", reason="")
    dimension, factor, _offset, _label = parse_unit(check.get("unit", ""))
    # A unit this module does not know ("moons") is matched by plain numbers.
    plain = dimension == "" or dimension.startswith("unit:")
    keys = distinctive_keywords(check, shared)
    if not keys:
        result["found"] = "not found"
        result["reason"] = ("No figure was found for this quantity: the check's keywords ("
                            + ", ".join(str(k) for k in check.get("keywords") or [])
                            + ") are only units or general words, so no sentence can be "
                            "tied to it.")
        return result
    figures = find_figures(deliverable)
    best_score, candidates, mentioned = 0, [], False
    for start, sentence in split_sentences(deliverable):
        inside = [f for f in figures if start <= f["start"] < start + len(sentence)]
        hit, spots = set(), []
        for m in re.finditer(r"[a-z0-9]+", sentence.lower()):
            if any(f["start"] <= start + m.start() < f["end"] for f in inside):
                continue      # part of a figure: its unit, not a keyword
            word = m.group()
            for key in keys:
                if _same_word(key, word):
                    hit.add(key)
                    spots.append(m.start())
        if not hit:
            continue          # not about this quantity: never graded
        mentioned = True
        here = []
        for fig in inside:
            if plain:
                if fig["unit"]:
                    continue
                value = fig["value"] / factor
            else:
                if parse_unit(fig["unit"])[0] != dimension:
                    continue
                value = convert(fig["value"], fig["unit"], check.get("unit", ""))
                if value is None:
                    continue
            distance = min(abs(fig["start"] - start - spot) for spot in spots)
            here.append((distance, value, fig, sentence))
        if here and len(hit) > best_score:     # a tie keeps the first sentence
            best_score, candidates = len(hit), here
    if not candidates:
        result["found"] = "not found"
        result["reason"] = (
            "No figure was found for this quantity: the deliverable mentions "
            + ", ".join(keys) + " but states no figure in "
            + (check.get("unit") or "plain numbers") + " (or a unit that converts to it) "
            "in the same sentence." if mentioned else
            "No figure was found for this quantity: no sentence of the deliverable mentions "
            + " or ".join(keys) + ".")
        return result
    passing = [c for c in candidates if within_tolerance(c[1], check["expected"],
                                                         check["tolerance_pct"])]
    # Among figures that pass, the one nearest a keyword; among figures that
    # all fail, the one closest to the expected value.
    distance, value, fig, sentence = (
        min(passing, key=lambda c: c[0]) if passing else
        min(candidates, key=lambda c: (abs(c[1] - check["expected"]), c[0])))
    unit = f" {check['unit']}" if check.get("unit") else ""
    result["found"] = f"{_format(value)}{unit}"
    if fig["text"].strip().lower() != result["found"].lower():
        result["found"] += f" (written as {fig['text'].strip()})"
    result["evidence"] = _clean(sentence)
    if passing:
        result["status"] = PASSED
    else:
        off = (abs(value - check["expected"]) / abs(check["expected"]) * 100
               if check["expected"] else float("inf"))
        result["reason"] = (f"Off by {_format(off)}%, outside the {_format(check['tolerance_pct'])}% "
                            "tolerance." if off != float("inf") else "Not the expected value.")
    return result


# ----- coverage ---------------------------------------------------------------
def _words(text: str) -> list:
    return re.findall(r"[a-z0-9]+", (text or "").lower().replace("’", "'"))


def locate_quote(deliverable: str, quote: str) -> str:
    """The sentence of the deliverable a judge's quote comes from, or '' when
    the quote is not in the deliverable. An exact quote (ignoring spacing,
    case, and markdown marks) is returned as the judge gave it; a near quote
    (at least 80 percent of its words in one sentence) returns that sentence
    as the deliverable has it."""
    quote = _clean(" ".join((quote or "").split()).strip("\"'“”‘’ "))
    wanted = _words(quote)
    if len(wanted) < 2:
        return ""
    if " ".join(wanted) in " ".join(_words(deliverable)):
        return quote
    best, best_share = "", 0.0
    for _start, sentence in split_sentences(deliverable):
        have = set(_words(sentence))
        share = sum(1 for w in wanted if w in have) / len(wanted)
        if share > best_share:
            best, best_share = sentence, share
    return _clean(best) if best_share >= 0.8 else ""


def parse_verdict(text) -> tuple[str, str, str, str]:
    """Read a judge's answer: (verdict, evidence, reason, problem). `verdict`
    is 'pass', 'fail', or '' with a `problem` saying why it could not be read."""
    data = _load_json(text)
    if not isinstance(data, dict):
        return "", "", "", "The judge's answer was not in the expected format."
    verdict = _one_line(data.get("verdict", ""), 20).lower()
    if verdict in ("pass", "passed", "true", "yes"):
        verdict = "pass"
    elif verdict in ("fail", "failed", "false", "no"):
        verdict = "fail"
    else:
        return "", "", "", "The judge's answer did not say pass or fail."
    return verdict, _one_line(data.get("evidence", "")), _one_line(data.get("reason", ""), 300), ""


def check_coverage(check: dict, deliverable: str, judge=None) -> dict:
    """One coverage check: one judge call (`judge` is a function
    prompt -> answer text holding JUDGE_SYSTEM, or None for the offline
    stand-in). A pass counts only with a sentence quoted from the
    deliverable; anything else is a failure with the reason."""
    result = dict(name=check["name"], kind=COVERAGE, status=FAILED,
                  expected=check["requirement"], found="", evidence="", reason="")
    try:
        answer = (stub_judge(check["requirement"], deliverable) if judge is None
                  else judge(judge_prompt(check["requirement"], deliverable)))
    except Exception as exc:
        result["found"] = "not judged"
        result["reason"] = f"The judge's model call failed: {_one_line(str(exc), 160)}"
        return result
    verdict, evidence, reason, problem = parse_verdict(answer)
    if problem:
        result["found"], result["reason"] = "not judged", problem
        return result
    quote = locate_quote(deliverable, evidence)
    result["evidence"] = quote
    if verdict == "pass" and quote:
        result["status"], result["found"] = PASSED, "satisfied"
        result["reason"] = reason
    elif verdict == "pass":
        result["found"] = "not shown"
        result["reason"] = ("The judge passed it but quoted no sentence that is in the "
                            "deliverable, so it is not counted as passed.")
    else:
        result["found"] = "not satisfied"
        result["reason"] = reason or "The judge found the requirement not met."
    return result


DONE_TOKEN = "CAMEL_TASK_DONE"          # the same word as team_config.DONE_TOKEN
_DONE_ONLY_TRIM = " \t\r\n.!*_`\"'"


def final_deliverable(transcript, team_names) -> tuple[str, str]:
    """(author, text) of the deliverable under test: the last message of the
    agent that does the work (the second agent in run order, the Expert
    Assistant of the core pair; the only agent of a one-agent team). When the
    owner asked for the complete final version, that is this message."""
    names = list(team_names or [])
    if not names:
        return "", ""
    author = names[1] if len(names) > 1 else names[0]
    for who, text in reversed(list(transcript or [])):
        # A message that is only the done signal is not a deliverable (a
        # one-agent team answers, then says the done word on its own).
        if who == author and (text or "").strip(_DONE_ONLY_TRIM) not in ("", DONE_TOKEN):
            return author, text
    return author, ""


def run_checks(checks, deliverable: str, judge=None, author: str = "") -> dict:
    """Check a deliverable against the run's checks. Returns the results
    record the session keeps: {"results", "checked_at", "author"}. Never
    raises; a check that cannot be evaluated is a failure with the reason."""
    results = []
    try:      # the words every value check shares name the subject, not a quantity
        shared = shared_keywords(checks)
    except Exception:
        shared = set()
    for check in list(checks or []):
        try:
            if not (deliverable or "").strip():
                results.append(dict(
                    name=check.get("name", ""), kind=check.get("kind", ""), status=FAILED,
                    expected=expected_text(check), found="no deliverable", evidence="",
                    reason=f"{author or 'The expert'} produced no deliverable to check."))
            elif check.get("kind") == VALUE:
                results.append(check_value(check, deliverable, shared))
            else:
                results.append(check_coverage(check, deliverable, judge))
        except Exception as exc:
            results.append(dict(
                name=str(check.get("name", "")) if isinstance(check, dict) else "",
                kind=str(check.get("kind", "")) if isinstance(check, dict) else "",
                status=FAILED, expected="", found="not evaluated", evidence="",
                reason=f"The check could not be evaluated: {_one_line(str(exc), 160)}"))
    return dict(results=results, author=author,
                checked_at=datetime.now().isoformat(timespec="seconds"))


# ----- what the session keeps -------------------------------------------------
def record_to_json(record) -> str:
    """The checks record as the session store keeps it; '' for none."""
    if not record or not (record.get("checks") or record.get("dropped") or record.get("note")):
        return ""
    return json.dumps(dict(checks=record.get("checks", []), dropped=record.get("dropped", []),
                           added=record.get("added", []),
                           note=record.get("note", ""), source=record.get("source", "")))


def record_from_json(text) -> dict:
    """The checks record from the store; an empty record for '' or anything
    unreadable (a session saved before checks existed has none)."""
    empty = dict(checks=[], dropped=[], added=[], note="", source="")
    try:
        data = json.loads(text) if isinstance(text, str) and text.strip() else None
    except ValueError:
        return empty
    if not isinstance(data, dict):
        return empty
    return dict(checks=[c for c in data.get("checks") or [] if isinstance(c, dict)],
                dropped=[str(d) for d in data.get("dropped") or []],
                added=[str(a) for a in data.get("added") or []],
                note=str(data.get("note") or ""), source=str(data.get("source") or ""))


def results_to_json(results) -> str:
    if not results or not results.get("results"):
        return ""
    return json.dumps(results)


def results_from_json(text) -> dict:
    empty = dict(results=[], checked_at="", author="")
    try:
        data = json.loads(text) if isinstance(text, str) and text.strip() else None
    except ValueError:
        return empty
    if not isinstance(data, dict):
        return empty
    return dict(results=[r for r in data.get("results") or [] if isinstance(r, dict)],
                checked_at=str(data.get("checked_at") or ""), author=str(data.get("author") or ""))


# ----- the report -------------------------------------------------------------
def score(results) -> tuple[int, int]:
    """(passed, total) of a results record."""
    rows = (results or {}).get("results") or []
    return sum(1 for r in rows if r.get("status") == PASSED), len(rows)


def score_text(results) -> str:
    """"7/8" for a session with results, '' for one without."""
    passed, total = score(results)
    return f"{passed}/{total}" if total else ""


def summary_line(results) -> str:
    passed, total = score(results)
    if not total:
        return ""
    return f"Correctness: {passed} of {total} check{'s' if total != 1 else ''} passed"


def panel_html(record, results, error_color: str = "#dc2626",
               error_class: str = "pg-error") -> str:
    """The Correctness panel, as a unit test report. '' for a session with
    no checks and no note (one saved before checks existed). Before the run
    ends the checks are listed as pending; afterwards there is a summary line
    and one row per check: a green check mark or a red X, the expected value
    beside what was found, and the evidence under the row."""
    record = record or {}
    checks, dropped, note = (record.get("checks") or [], record.get("dropped") or [],
                             record.get("note") or "")
    rows = (results or {}).get("results") or []
    if not (checks or dropped or note or rows):
        return ""
    source = record.get("source") or "task"
    out = ['<div class="correctness">']
    if not checks and not rows:
        out.append(f'<p><span class="{error_class}" style="color:{error_color}"><b>Correctness:'
                   f'</b> no checks were written for this run. {escape(note)}</span></p>')
    elif not rows:
        out.append(f'<p><b>Correctness:</b> {len(checks)} check{"s" if len(checks) != 1 else ""} '
                   f'written from the {escape(source)} before the run. Pending until the run '
                   'ends.</p>')
    else:
        author = (results or {}).get("author") or "the expert"
        when = ((results or {}).get("checked_at") or "")[:16].replace("T", " ")
        out.append(f'<p><b>{escape(summary_line(results))}</b> <small>· checks written from '
                   f'the {escape(source)} before the run · checked against {escape(author)}\'s '
                   f'final message{" · " + escape(when) if when else ""}</small></p>')
    if checks or rows:
        out.append('<table class="correctness-table"><thead><tr><th></th><th>Check</th>'
                   '<th>Expected</th><th>Found</th></tr></thead><tbody>')
        if rows:
            for r in rows:
                ok = r.get("status") == PASSED
                mark = (f'<span class="correctness-pass" style="color:{PASS_COLOR}" '
                        'title="passed">✓</span>' if ok else
                        f'<span class="{error_class} correctness-fail" '
                        f'style="color:{error_color}" title="failed">✗</span>')
                found = escape(r.get("found") or "")
                if not ok:
                    found = f'<span class="{error_class}" style="color:{error_color}">{found}</span>'
                out.append(f'<tr><td>{mark}</td><td>{escape(r.get("name") or "")}</td>'
                           f'<td>{escape(r.get("expected") or "")}</td><td>{found}</td></tr>')
                under = []
                if r.get("evidence"):
                    under.append(f'Evidence: “{escape(r["evidence"])}”')
                if r.get("reason"):
                    reason = escape(r["reason"])
                    under.append(reason if ok else
                                 f'<span class="{error_class}" style="color:{error_color}">'
                                 f'{reason}</span>')
                if under:
                    out.append('<tr class="correctness-under"><td></td><td colspan="3"><small>'
                               + "<br>".join(under) + '</small></td></tr>')
        else:
            for c in checks:
                out.append('<tr><td><span class="correctness-pending" title="pending">○</span>'
                           f'</td><td>{escape(c.get("name") or "")}</td>'
                           f'<td>{escape(expected_text(c))}</td><td><i>pending</i></td></tr>')
        out.append('</tbody></table>')
    if dropped:
        out.append('<p><small>Left out when the checks were written: '
                   + escape(" ".join(dropped)) + '</small></p>')
    if record.get("added"):
        out.append('<p><small>Written by the system because the task asks for them: '
                   + escape("; ".join(record["added"])) + '.</small></p>')
    if (checks or rows):
        out.append('<p><small>These checks were generated from the task and carry the '
                   'model\'s beliefs. Read the expected value before trusting a red X.'
                   '</small></p>')
    out.append('</div>')
    return "".join(out)


# ----- the offline stand-ins --------------------------------------------------
# Reference figures for the stub's value checks: planet -> quantity ->
# (check name, keywords, expected, unit, the task words that name the quantity).
STUB_REFERENCE = {
    "mars": {
        "diameter": ("Mars diameter", ["Mars", "diameter"], 6779, "km",
                     ("diameter", "size", "radius", "how big", "how large")),
        "distance": ("Mars distance from the Sun", ["Mars", "distance", "Sun", "orbits"],
                     227.9, "million km", ("distance", "how far", "far from")),
        "rotation": ("Mars rotation period", ["Mars", "rotation", "rotates", "day"],
                     24.6, "hours", ("rotation", "rotates", "day", "spin")),
        "year": ("Mars year", ["Mars", "year", "orbital period", "orbit"], 687, "Earth days",
                 ("year", "orbital period", "orbit the sun", "orbits the sun")),
    },
    "venus": {
        "diameter": ("Venus diameter", ["Venus", "diameter"], 12104, "km",
                     ("diameter", "size", "radius", "how big", "how large")),
        "distance": ("Venus distance from the Sun", ["Venus", "distance", "Sun", "orbits"],
                     108.2, "million km", ("distance", "how far", "far from")),
        "rotation": ("Venus rotation period", ["Venus", "rotation", "rotates", "day"],
                     243, "Earth days", ("rotation", "rotates", "day", "spin")),
        "year": ("Venus year", ["Venus", "year", "orbital period", "orbit"], 224.7,
                 "Earth days", ("year", "orbital period", "orbit the sun", "orbits the sun")),
    },
}
def stub_items(task: str) -> list:
    """The items a task lists after a phrase like "covering": the listing
    half of `task_elements`. [] when the task lists nothing."""
    return [e["text"] for e in task_elements(task) if e["verb"] == "covers"]


STUB_DAY = re.compile(r"\bdays?\b|\bday[- ]?length\b")


def stub_definition_check(planet: str) -> dict:
    """The definition check for a planet's day: the deliverable must say
    which day it means."""
    return dict(
        name=f"States which definition of a {planet} day is used", kind=COVERAGE,
        requirement=(f"The deliverable states which definition of a day it uses for the "
                     f"length of {planet}'s day: the rotation period or the "
                     "sunrise-to-sunrise solar day."))


def stub_checks(task: str) -> str:
    """The stand-in for the test maker when the run is on the offline stub:
    the JSON a model would return, built by a documented rule. It goes
    through the same parsing as a real answer.

    Coverage: the checks for the elements the task explicitly asks for are
    not written here; `reconcile` adds them, as it does for a model's
    answer. The stub writes one coverage check for the whole task only when
    the task names no such element. Value: when the task names Mars or Venus, a
    check with a reference figure for each of diameter, distance from the
    Sun, rotation period, and year that the task's wording names, or for all
    four when it names none of them. Definition: when such a task asks about
    the planet's day (how long a day lasts, the day length), one more
    coverage check that the deliverable states which definition of a day it
    uses."""
    text = " ".join((task or "").split())
    low = text.lower()
    checks = []
    if not task_elements(text):
        checks.append(dict(name="Addresses the task", kind=COVERAGE,
                           requirement=f"The deliverable does what the task asks: {text}"))
    for planet, quantities in STUB_REFERENCE.items():
        if not re.search(rf"\b{planet}\b", low):
            continue
        named = [q for q, spec in quantities.items()
                 if any(re.search(rf"\b{re.escape(w)}", low) for w in spec[4])]
        for quantity in named or list(quantities):
            name, keywords, expected, unit, _ = quantities[quantity]
            checks.append(dict(name=name, kind=VALUE, keywords=keywords, expected=expected,
                               unit=unit, tolerance_pct=DEFAULT_TOLERANCE_PCT))
        # A day has more than one standard definition, so a task that asks
        # about the planet's day also gets the definition check the test
        # maker's instructions require.
        if STUB_DAY.search(low):
            checks.append(stub_definition_check(planet.capitalize()))
    return json.dumps({"checks": checks})


def stub_judge(requirement: str, deliverable: str) -> str:
    """The stand-in for the judge on the offline stub: the JSON a judge
    would return. It passes a requirement when at least half of its content
    words appear in the deliverable, and quotes the sentence that has the
    most of them. A word match, not a judgement; it exists so the flow can
    be tested offline."""
    wanted = [w for w in dict.fromkeys(_words(requirement)) if w not in _STOPWORDS and len(w) > 2]
    if not wanted:
        return json.dumps(dict(verdict="fail", evidence="",
                               reason="The requirement has no words to look for."))
    have = set(_words(deliverable))
    hits = [w for w in wanted if w in have]
    best, best_count = "", 0
    for _start, sentence in split_sentences(deliverable):
        words = set(_words(sentence))
        count = sum(1 for w in wanted if w in words)
        if count > best_count:
            best, best_count = sentence, count
    if len(hits) * 2 >= len(wanted) and best:
        return json.dumps(dict(verdict="pass", evidence=best,
                               reason=f"Mentions {', '.join(hits)}."))
    missing = [w for w in wanted if w not in have]
    return json.dumps(dict(verdict="fail", evidence="",
                           reason=f"No mention of {', '.join(missing)}."))
