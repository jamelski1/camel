"""Verification for the orchestrator (SENG 691 Phase 3, Feature 1 extension).

Runs fully offline; no API key is needed. The model's answer is either the
orchestrator's own stub stand-in or a scripted string, so each rule can be
checked on an exact input. It covers:

  The stub stand-in: a factual task yields a specialist that passes validation
  with the core pair; a simple task yields no additions, with the reason.
  The rules enforced in code: at most two additions, the team within
  MAX_AGENTS, the core pair always present and never duplicated, no second
  generalist, one specialist per specialty, and only the four distinct skills.
  Failure behaviour: malformed output, a failing model call, an unknown model,
  a reserved or duplicate name, and an empty role each drop the proposal (or
  the whole answer) with a recorded reason, and nothing raises.
  Role text: every surviving specialist's role states its specialty duty, that
  it speaks after the Expert Assistant, what it hands back, and that it must
  not redo the expert's work.
  The panel: "Suggest a team for this task" fills the rows with the core pair
  plus the surviving specialists and shows the reasons; an empty task box gets
  a message; the panel still loads with the core pair only; and the proposed
  team is the team that runs and is saved.

Run:  python demo/test_orchestrator.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Offline by construction: no provider key reaches these checks, whether it
# sits in the shell or in a .env file (CAMEL loads one when it is imported,
# and a variable that is already set, even to nothing, is not overridden).
# The names are the key variables of the PLATFORMS table, plus its defaults.
for _name in ("OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY",
              "CEREBRAS_API_KEY", "ANTHROPIC_API_KEY", "MODEL_PLATFORM", "MODEL_NAME"):
    os.environ[_name] = ""

import playground  # noqa: E402
from model_config import LARGER_MODELS, STUB_MODEL, known_models, model_key  # noqa: E402
from orchestrator import (MAX_SPECIALISTS, ORCHESTRATOR_SYSTEM, SPECIALTIES,  # noqa: E402
                          build_prompt, chat_agent_ask, parse_proposals, propose_team,
                          stub_answer, tells_to_redo)
from playground import PLATFORMS, Playground  # noqa: E402
from team_config import MAX_AGENTS, default_team, validate_team  # noqa: E402

FAILURES = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(label)


KNOWN = known_models(PLATFORMS, env={})
CORE = default_team("Expert Assistant", "Task Owner", STUB_MODEL)
FACTUAL = ("Write a short report on the causes of the 1929 stock market crash, "
           "with dates and figures")
SIMPLE = "Say hello in French"
CODE = "Write a Python function that parses ISO dates and handles bad input"


def scripted(answer):
    """A model stand-in that returns a fixed answer."""
    return lambda prompt: answer


def specialist(name="Fact Checker", specialty="verification",
               role="You check the factual claims in the latest result.",
               model=STUB_MODEL, reason="the task makes factual claims", **extra):
    return dict(name=name, specialty=specialty, role=role, model=model, reason=reason, **extra)


def answer(*specialists, reason="these skills are needed"):
    return json.dumps({"specialists": list(specialists), "reason": reason})


# --------------------------------------------------------------------------
print("Orchestrator a: the offline stand-in")
factual = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL)
names = [s.name for s in factual.specialists]
check("a factual task yields a Fact Checker", "Fact Checker" in names and factual.ok,
      ", ".join(names))
specs, _ = validate_team(factual.team, 12, KNOWN)
check("the proposed team passes validation with the core pair",
      [s.name for s in specs][:2] == ["Task Owner", "Expert Assistant"]
      and len(specs) == 2 + len(factual.specialists))
check("each addition comes with a reason for the user",
      len(factual.reasons) == len(factual.specialists)
      and any(r.startswith("Fact Checker was added because") for r in factual.reasons),
      "; ".join(factual.reasons))
simple = propose_team(SIMPLE, CORE, KNOWN, STUB_MODEL)
check("a simple task yields no additions, and says why",
      simple.ok and simple.specialists == [] and simple.team == CORE
      and "core team was kept" in simple.message() and "single step" in simple.message(),
      simple.message())
code = propose_team(CODE, CORE, KNOWN, STUB_MODEL)
check("a code task yields a tester", [s.name for s in code.specialists] == ["Code Tester"])
check("the stand-in is deterministic",
      stub_answer(FACTUAL, STUB_MODEL) == stub_answer(FACTUAL, STUB_MODEL)
      and propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL).team == factual.team)

# --------------------------------------------------------------------------
print("Orchestrator b: the conservative rules are in the instructions and in code")
check("the instructions state the rules",
      all(phrase in ORCHESTRATOR_SYSTEM for phrase in (
          "Be conservative", "Never change, rename, or duplicate the core pair",
          "only when the task clearly calls for", "verification", "critique", "planning",
          "testing", "A simple or single-step task gets no additions",
          "Never more than two specialists", "Never a second generalist",
          "speaks after the Expert Assistant", "Never tell a specialist to redo",
          "Reply with one JSON object and nothing else")))
check("the prompt carries the task and the models it may assign",
      "Task: " + FACTUAL in build_prompt(FACTUAL, KNOWN, STUB_MODEL)
      and f'Default model: "{STUB_MODEL}"' in build_prompt(FACTUAL, KNOWN, STUB_MODEL))
STRONG = [model_key(p, m) for p, m, _ in LARGER_MODELS]
check("the instructions carry the stronger-model rule, and the prompt names those models",
      "For a demanding task you may assign one of the stronger models" in " ".join(
          ORCHESTRATOR_SYSTEM.split())
      and "that specialist's reason must say so" in " ".join(ORCHESTRATOR_SYSTEM.split())
      and "Stronger models (they use paid credits): " + ", ".join(STRONG)
      in build_prompt(FACTUAL, KNOWN, STUB_MODEL)
      and "no stronger models" in build_prompt(FACTUAL, {STUB_MODEL: KNOWN[STUB_MODEL]}, STUB_MODEL))
strong = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL, scripted(answer(
    specialist("Fact Checker", model=STRONG[0], reason="the report's figures must be right"),
    specialist("Writing Critic", "critique", model=STRONG[1]))))
check("a specialist can be given a stronger model from the known list, and the reason says so",
      strong.specialists[0].model == STRONG[0]
      and "It is assigned the stronger model anthropic/claude-sonnet-5.5 via openrouter, "
          "which uses paid API credits." in strong.reasons[0], strong.reasons[0])
check("only one specialist carries a stronger model; the other gets the default",
      strong.specialists[1].model == STUB_MODEL and "stronger model" not in strong.reasons[1])
check("the stand-in and ordinary proposals stay on the default model",
      all(s.model == STUB_MODEL for s in factual.specialists)
      and not any("stronger model" in r for r in factual.reasons))
limited = propose_team(FACTUAL, CORE, {STUB_MODEL: KNOWN[STUB_MODEL]}, STUB_MODEL, scripted(answer(
    specialist("Fact Checker", model=STRONG[0]))))
check("a stronger model that is not offered here is refused like any unknown model",
      limited.specialists == [] and "is not one the model configuration knows" in limited.dropped[0])
four = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL, scripted(answer(
    specialist("Fact Checker", "verification"), specialist("Writing Critic", "critique"),
    specialist("Planner", "planning"), specialist("Code Tester", "testing"))))
check("never more than two additions",
      len(four.specialists) == MAX_SPECIALISTS == 2 and len(four.dropped) == 2
      and all("at most 2" in d for d in four.dropped), "; ".join(four.dropped))
check("the team stays within MAX_AGENTS and the core pair leads it",
      len(four.team) <= MAX_AGENTS and four.team[:2] == CORE)
rules = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL, scripted(answer(
    specialist("Expert Assistant", "verification"),            # duplicates the core
    specialist("Helper", "verification"),                      # a second generalist
    specialist("Researcher", "research"),                      # not a distinct skill
    specialist("Fact Checker", "verification"),                # survives
    specialist("Second Checker", "verification"))))            # same specialty again
check("the core pair is never duplicated, and no second generalist is added",
      [s.name for s in rules.specialists] == ["Fact Checker"]
      and any("already has an agent with that name" in d for d in rules.dropped)
      and any("second generalist" in d for d in rules.dropped)
      and any("not one of the distinct skills" in d for d in rules.dropped)
      and any("already has that specialty" in d for d in rules.dropped),
      "; ".join(rules.dropped))

# --------------------------------------------------------------------------
print("Orchestrator c: failures drop the proposal with a reason and never raise")
malformed = ["Lorem Ipsum", "", None, "{not json", '{"specialists": "two"}', "42",
             '{"specialists": [1, "x", null]}']
results = [propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL, scripted(text)) for text in malformed]
check("malformed output yields an empty proposal and no crash",
      all(r.specialists == [] and r.team == CORE and r.note for r in results)
      and all(not r.ok for r in results[:6]),
      "; ".join(dict.fromkeys(r.note for r in results)))


def boom(prompt):
    raise RuntimeError("429 Too Many Requests")


failed = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL, boom)
check("a failing model call yields an empty proposal with a plain reason",
      not failed.ok and failed.team == CORE and "model call failed" in failed.note
      and "no proposal could be made" in failed.message(), failed.note)
from model_config import error_text, is_error_text  # noqa: E402
check("the failure message is red, and it is the whole sentence the user reads",
      failed.message() == error_text("**Orchestrator:** no proposal could be made, so the "
                                     f"core team was kept. {failed.note}"), failed.message())
check("a proposal and a 'core team was kept' answer are not red",
      not is_error_text(factual.message())
      and not is_error_text(propose_team(SIMPLE, CORE, KNOWN, STUB_MODEL).message()))
drops = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL, scripted(answer(
    specialist("Fact Checker", model="openai:gpt-9-imaginary"),
    specialist("Narrator", "critique"),
    specialist("Writing Critic", "critique", role="   "),
    specialist("", "planning"),
    specialist("Code Tester", "testing"))))
check("an unknown model, a reserved name, an empty role, and a missing name are each dropped",
      [s.name for s in drops.specialists] == ["Code Tester"] and len(drops.dropped) == 4
      and any("is not one the model configuration knows" in d for d in drops.dropped)
      and any("chat already uses that name" in d for d in drops.dropped)
      and any("its role is empty" in d for d in drops.dropped)
      and any("has no name" in d for d in drops.dropped), "; ".join(drops.dropped))
check("what was dropped is shown to the user",
      all(f"- Not added: {d}" in drops.message() for d in drops.dropped))
dupes = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL, scripted(answer(
    specialist("Checker", "verification"), specialist("checker", "critique"))))
check("a duplicate name among the proposals is dropped",
      [s.name for s in dupes.specialists] == ["Checker"] and len(dupes.dropped) == 1)
none = propose_team(SIMPLE, CORE, KNOWN, STUB_MODEL, scripted(
    '```json\n{"specialists": [], "reason": "it is a one-line translation"}\n```'))
check("an answer of no additions is accepted, with the orchestrator's reason",
      none.ok and none.specialists == [] and "It is a one-line translation." in none.message(),
      none.message())
check("a fenced or wrapped JSON answer is still read",
      parse_proposals('Here you go:\n```json\n' + answer(specialist()) + '\n```')[2] == ""
      and len(parse_proposals(answer(specialist()))[0]) == 1)
check("an empty task and a missing core pair are refused without raising",
      not propose_team("  ", CORE, KNOWN, STUB_MODEL).ok
      and not propose_team(FACTUAL, CORE[:1], KNOWN, STUB_MODEL).ok
      and not propose_team(FACTUAL, None, None, None, scripted(answer(specialist()))).ok)
live = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL,
                    chat_agent_ask(playground.make_model(None, None, stub=True)[0]))
check("the live ChatAgent call path works, and its unusable stub answer is handled",
      not live.ok and live.team == CORE and "expected format" in live.note, live.note)

# --------------------------------------------------------------------------
print("Orchestrator d: specialist role text")
for spec in four.specialists + code.specialists:
    kind = next(k for k, v in SPECIALTIES.items() if v["label"] in spec.role)
    check(f"{spec.name}'s role states its specialty duty and what it hands back",
          "You speak after Expert Assistant and address only your specialty, "
          + SPECIALTIES[kind]["label"] in spec.role
          and SPECIALTIES[kind]["handback"] in spec.role
          and spec.role.endswith("Do not redo, rewrite, or replace Expert Assistant's work."),
          spec.role[:110] + "…")
checker = next(s for s in factual.specialists if s.name == "Fact Checker")
critic = next(s for s in four.specialists if s.name == "Writing Critic")
check("a checker hands back claims verified and not verified; a critic, the changes it recommends",
      "claims you verified and any claim you could not verify" in checker.role
      and "specific changes you recommend" in critic.role)
check("the orchestrator's own wording is kept at the start of the role",
      checker.role.startswith("You check the factual claims in the Expert Assistant's latest "
                              "result: test each one against what you know, and say which hold."))
redo = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL, scripted(answer(
    specialist("Fact Checker", role="You rewrite the expert's answer from scratch with the facts fixed."),
    specialist("Writing Critic", "critique",
               role="You list edits. You never rewrite the draft yourself."))))
check("a role that tells the specialist to redo the expert's work is dropped",
      [s.name for s in redo.specialists] == ["Writing Critic"]
      and any("redo Expert Assistant's work" in d for d in redo.dropped)
      and tells_to_redo("Start over and do it properly.")
      and not tells_to_redo("Do not redo the work."), "; ".join(redo.dropped))

# --------------------------------------------------------------------------
print("Orchestrator d2: an explicit request to check facts gets a Fact Checker")
RULES = " ".join(ORCHESTRATOR_SYSTEM.split())
check("the instructions pin the explicit-verification rule",
      "One case always counts as a verification need, however short the task: when the "
      "task explicitly asks for facts to be checked, verified, fact-checked, or "
      "double-checked, or asks for a list of claims to verify. Such a task gets a "
      '"verification" specialist (a Fact Checker) whose job is to actually check the claims '
      "in the Expert Assistant's result, not merely list them." in RULES)
check("the other conservative rules are still in the instructions",
      all(rule in RULES for rule in (
          "A simple or single-step task gets no additions.",
          "Never more than two specialists, and never two with the same specialty.",
          "Never a second generalist: no extra assistant, expert, or helper.",
          "Never change, rename, or duplicate the core pair.")))
MARS = ("Write a short brief on Mars with three specific data points, then list "
        "those same points as claims to verify")
mars = propose_team(MARS, CORE, KNOWN, STUB_MODEL)
check("a task that asks for claims to verify gets a Fact Checker",
      [s.name for s in mars.specialists] == ["Fact Checker"]
      and "explicitly asks for its facts to be checked" in mars.reasons[0], mars.reasons[0])
short = propose_team("Name France's capital and double-check it", CORE, KNOWN, STUB_MODEL)
check("an explicit double-check request counts even in a short task",
      len("Name France's capital and double-check it".split()) < 8
      and [s.name for s in short.specialists] == ["Fact Checker"])
for phrase in ("fact-check", "verify", "double check", "check the facts"):
    task = f"Summarise the moon landing and {phrase} before you finish"
    got = propose_team(task, CORE, KNOWN, STUB_MODEL)
    check(f"the stand-in recognises '{phrase}'",
          "Fact Checker" in [s.name for s in got.specialists])
check("the Fact Checker's job is to check the claims, not merely list them",
      "test each one against what you know" in mars.specialists[0].role
      and "Check each claim yourself; do not merely list the claims." in mars.specialists[0].role
      and "claims you verified and any claim you could not verify" in mars.specialists[0].role)
check("a genuinely simple task still gets no additions",
      propose_team(SIMPLE, CORE, KNOWN, STUB_MODEL).specialists == []
      and propose_team("Translate this sentence into Spanish", CORE, KNOWN, STUB_MODEL).specialists == [])
check("the caps still hold with the new rule: one Fact Checker, at most two additions",
      [s.name for s in propose_team(FACTUAL + ", and verify every figure", CORE, KNOWN,
                                    STUB_MODEL).specialists] == ["Fact Checker", "Writing Critic"])
check("in a code task 'verify' still means testing",
      [s.name for s in propose_team("Write a Python function and verify it handles bad input",
                                    CORE, KNOWN, STUB_MODEL).specialists] == ["Code Tester"])

# --------------------------------------------------------------------------
print("Orchestrator d3: the orchestrator's explanation reaches the panel in full")
LONG = ("The task is a simple, single-step factual writing job: produce a short brief with "
        "three specific data points and then list those same points as claims to verify. "
        "The Expert Assistant can handle both parts in one pass, so a separate specialist "
        "would only repeat its work, and adding one would cost extra turns without changing "
        "the result the Task Owner receives at the end of the session.")
long_none = propose_team(SIMPLE, CORE, KNOWN, STUB_MODEL,
                         scripted(json.dumps({"specialists": [], "reason": LONG})))
check("a long no-additions explanation is not cut",
      len(LONG) > 300 and long_none.note == LONG   # the old cap was 200 characters
      and long_none.message() == "**Orchestrator:** the core team was kept. " + LONG
      and "…" not in long_none.message(), f"{len(LONG)} characters")
long_reason = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL, scripted(answer(
    specialist(reason=LONG, role="You check the claims. " + LONG))))
check("a long reason and a long role for a specialist are kept in full too",
      LONG.rstrip(".") in long_reason.reasons[0] and LONG in long_reason.specialists[0].role
      and "…" not in long_reason.reasons[0] + long_reason.specialists[0].role)

# --------------------------------------------------------------------------
print("Orchestrator e: the Settings panel")
db = Path(tempfile.mkdtemp()) / "sessions.db"
os.environ["PLAYGROUND_DB"] = str(db)
ui = playground.build_ui(default_stub=True)
fns = {}
for f in ui.fns.values() if isinstance(ui.fns, dict) else ui.fns:
    fns.setdefault(getattr(f, "api_name", None) or f.name, f.fn)
blocks = list(ui.blocks.values())


def inside_settings(block) -> bool:
    parent = getattr(block, "parent", None)
    while parent is not None:
        if type(parent).__name__ == "Accordion" and str(parent.label).startswith("Settings"):
            return True
        parent = getattr(parent, "parent", None)
    return False


buttons = [b for b in blocks if type(b).__name__ == "Button"
           and b.value == "Suggest a team for this task"]
check("the Settings fold has the 'Suggest a team for this task' button",
      len(buttons) == 1 and inside_settings(buttons[0]) and "team_suggest" in fns)
name_boxes = sorted((b for b in blocks if str(getattr(b, "label", "")).endswith(" name")),
                    key=lambda b: b.label)
check("on load the panel starts with the core pair only",
      [b.value for b in name_boxes] == ["Task Owner", "Expert Assistant"] + [""] * (MAX_AGENTS - 2))


def rows(agents):
    pad = agents + [{"name": "", "role": "", "model": ""}] * (MAX_AGENTS - len(agents))
    return [a["name"] for a in pad] + [a["role"] for a in pad] + [a["model"] for a in pad]


def value(update):
    return update.get("value") if isinstance(update, dict) else update


core_rows = [dict(name=s.name, role=s.role, model=s.model) for s in CORE]
out = fns["team_suggest"](FACTUAL, 2, *rows(core_rows))
n, message = out[0], out[-1]
filled = [value(u) for u in out[1 + MAX_AGENTS:1 + 2 * MAX_AGENTS]]
roles = [value(u) for u in out[1 + 2 * MAX_AGENTS:1 + 3 * MAX_AGENTS]]
check("applying a proposal fills the rows with the core pair plus the specialists",
      n == len(factual.team) and filled[:n] == [s.name for s in factual.team]
      and roles[:n] == [s.role for s in factual.team]
      and [u.get("visible") for u in out[1:1 + MAX_AGENTS]] == [True] * n + [False] * (MAX_AGENTS - n),
      ", ".join(filled[:n]))
check("the orchestrator's reasons show as the panel message",
      "Fact Checker was added because" in message and "nothing runs until you press Start" in message,
      message.replace("\n", " | "))
svg, verdict = fns["draw"](n, *[value(u) for u in out[1 + MAX_AGENTS:-1]], "4")
check("the diagram and summary line follow the proposed rows",
      svg.count('class="agent-box"') == n and "Fact Checker" in svg
      and verdict.startswith("**Team ready:**") and "Fact Checker" in verdict, verdict)
kept = fns["team_suggest"](SIMPLE, 2, *rows(core_rows))
check("a simple task keeps the core pair and says why",
      kept[0] == 2 and "core team was kept" in kept[-1] and "single step" in kept[-1], kept[-1])
empty = fns["team_suggest"]("   ", 2, *rows(core_rows))
check("an empty task box gets a message asking for the task first",
      empty[0] == 2 and "type the task" in empty[-1]
      and [value(u) for u in empty[1 + MAX_AGENTS:1 + MAX_AGENTS + 2]] == ["Task Owner", "Expert Assistant"],
      empty[-1])
long_ui = playground.build_ui(default_platform="openrouter", default_model="openrouter/free")
long_fns = {}
for f in long_ui.fns.values() if isinstance(long_ui.fns, dict) else long_ui.fns:
    long_fns.setdefault(getattr(f, "api_name", None) or f.name, f.fn)
real_make, real_ask = playground.make_model, playground.chat_agent_ask
playground.make_model = lambda platform, model_name, stub=False: (object(), "scripted")
playground.chat_agent_ask = lambda model: scripted(json.dumps({"specialists": [], "reason": LONG}))
try:
    shown = long_fns["team_suggest"](SIMPLE, 2, *rows(
        [dict(a, model="openrouter:openrouter/free") for a in core_rows]))[-1]
finally:
    playground.make_model, playground.chat_agent_ask = real_make, real_ask
check("the panel message shows a long explanation from a live-style call intact",
      shown == "**Orchestrator:** the core team was kept. " + LONG, f"{len(shown)} characters")
edited = fns["team_suggest"](SIMPLE, 3, *rows(core_rows + [dict(name="Mine", role="r", model=STUB_MODEL)]))
check("suggesting again replaces the rows with the new proposal", edited[0] == 2)

# The user removes a proposed row, then starts: the team that ran is the team saved.
proposed = [dict(name=s.name, role=s.role, model=s.model) for s in factual.team]
kept_rows = [a for a in proposed if a["name"] != "Writing Critic"]
steps = list(fns["start"](Playground(), FACTUAL, kept_rows, False, True, "3"))
pg = steps[-1][0]
new = pg.run_turns(1)
check("Start runs the team as the user left it, specialists after the Expert Assistant",
      [w for w, _ in new if w in pg.session.names] == [a["name"] for a in kept_rows]
      and pg.session.names[:2] == ["Task Owner", "Expert Assistant"], ", ".join(pg.session.names))
again = Playground.reopen(pg.session_id, str(db))
check("the session saves the team that ran and reopens with it",
      again.team == pg.team and [s.name for s in again.team] == [a["name"] for a in kept_rows]
      and again.max_turns == 3)

# --------------------------------------------------------------------------
print("Stress-test fixes: key-shaped text in the orchestrator's failure message is hidden")


def quotes_key(prompt):
    raise RuntimeError("Error code: 401 - Incorrect API key provided: sk-or-v1-FAKEFAKE00000000")


leaky = propose_team("Write a report on Mars", CORE, KNOWN, STUB_MODEL, quotes_key)
check("a provider error that quotes an API key is reported with the key hidden",
      not leaky.ok and "FAKEFAKE" not in leaky.message() and "sk-[hidden]" in leaky.note, leaky.note)
stub_rows = fns["team_suggest"](FACTUAL, 2, *rows(kept_rows[:2]))
check("on the stub, the orchestrator's message says a keyword stand-in proposed the team",
      playground.STUB_ORCHESTRATOR_NOTE in str(stub_rows[-1])
      and "keyword stand-in, not from a model" in playground.STUB_ORCHESTRATOR_NOTE)

# --------------------------------------------------------------------------
print("Audit fixes: an empty reply from the orchestrator's model is reported in plain words")
import types  # noqa: E402

from camel.agents import ChatAgent  # noqa: E402
from orchestrator import NO_REPLY  # noqa: E402

stub_backend = playground.make_model(None, None, stub=True)[0]
real_step = ChatAgent.step
shown_empty = []
try:
    ChatAgent.step = lambda self, prompt, *a, **k: types.SimpleNamespace(
        terminated=False, msgs=[], info={"termination_reasons": ["length"]})
    no_message = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL, chat_agent_ask(stub_backend))
    ChatAgent.step = lambda self, prompt, *a, **k: types.SimpleNamespace(
        terminated=False, msgs=[types.SimpleNamespace(content="   ")], info={})
    blank = propose_team(FACTUAL, CORE, KNOWN, STUB_MODEL, chat_agent_ask(stub_backend))
    real_make = playground.make_model
    playground.make_model = lambda platform, model_name, stub=False: (stub_backend, "scripted")
    try:
        shown_empty.append(str(long_fns["team_suggest"](FACTUAL, 2, *rows(
            [dict(a, model="openrouter:openrouter/free") for a in core_rows]))[-1]))
    finally:
        playground.make_model = real_make
finally:
    ChatAgent.step = real_step
check("a reply with no message keeps the core team and says why, with no internal error text",
      not no_message.ok and no_message.team == CORE and no_message.note == NO_REPLY
      and "index" not in no_message.message() and "empty reply" in no_message.message(),
      no_message.note)
check("a reply with only blank text is handled the same way",
      not blank.ok and blank.team == CORE and blank.note == NO_REPLY)
check("the Settings panel shows that message, not 'list index out of range'",
      len(shown_empty) == 1 and NO_REPLY in shown_empty[0] and "index out of range" not in shown_empty[0]
      and "core team was kept" in shown_empty[0], shown_empty[0][:160] if shown_empty else "")

# --------------------------------------------------------------------------
print()
if FAILURES:
    print(f"RESULT: {len(FAILURES)} check(s) failed: {FAILURES}")
    sys.exit(1)
print("RESULT: all checks passed")
