"""Phase 2 verification and evidence runs for the CAMEL Playground.

Runs fully offline against the stub model and scripted transcripts; no API key
is needed. It checks the three Phase 2 enhancements and prints the numbers the
Phase 2 report's evidence table is built from:

  Enhancement 1 (persistent session history): start a session, run it, reopen
  it from the store in a fresh Playground, and count how many of the saved
  fields come back exactly, plus the restore time.
  Enhancement 2 (progress and termination controls): a scripted transcript in
  which the assistant repeats itself, and the turn at which the monitor flags
  the repetition and the stall; the configurable turn limit (on an unpaused
  run); and pause/resume on a live run, with a turn taken after the resume.
  Enhancement 3 (model configuration and error recovery): preflight catching
  bad configurations before a run starts, and retry recovering from simulated
  transient provider failures while failing fast on a rejected key.

Run:  python demo/test_phase2.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Offline by construction: no provider key reaches these checks, whether it
# sits in the shell or in a .env file (CAMEL loads one when it is imported,
# and a variable that is already set, even to nothing, is not overridden).
# The names are the key variables of the PLATFORMS table, plus its defaults.
for _name in ("OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY",
              "CEREBRAS_API_KEY", "ANTHROPIC_API_KEY", "MODEL_PLATFORM", "MODEL_NAME"):
    os.environ[_name] = ""

from model_config import call_with_retry, classify_error, preflight  # noqa: E402
from progress_monitor import ProgressMonitor  # noqa: E402
from session_store import RESTORED_FIELDS, SessionStore  # noqa: E402

FAILURES = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(label)


# --------------------------------------------------------------------------
print("Enhancement 2a: scripted stall, repetition, drift, completion")
mon = ProgressMonitor(task_text="Write a haiku about autumn leaves falling")
A, U = "Poet", "Editor"
haiku = "Autumn leaves drift down softly over the quiet garden path"
mon.observe(1, [(U, "Write a haiku about autumn leaves"),
                (A, haiku)], A, U)
rep = mon.observe(2, [(U, "Try another version please"), (A, haiku)], A, U)
check("repetition flagged at turn 2", any(f.kind == "repetition" for f in rep),
      "; ".join(f.detail for f in rep))
mon.observe(3, [(U, "Try another version please"), (A, haiku)], A, U)
stall = mon.observe(4, [(U, "Try another version please"), (A, haiku)], A, U)
check("stall flagged at turn 4", any(f.kind == "stall" for f in stall),
      "; ".join(f.detail for f in stall))
first_stall_turn = min(f.turn for f in mon.flags if f.kind == "stall")

drift = ProgressMonitor(task_text="Plan a weekend trip to Montreal on a student budget")
drift.observe(1, [(U, "Plan the Montreal weekend trip"),
                  (A, "We can budget the train and a hostel in Montreal")], A, U)
drift.observe(2, [(U, "What about food costs for the weekend"),
                  (A, "Street food keeps the Montreal budget low")], A, U)
d3 = drift.observe(3, [(U, "Explain quantum entanglement instead"),
                       (A, "Quantum particles share correlated states instantly")], A, U)
check("drift flagged at turn 3", any(f.kind == "drift" for f in d3),
      "; ".join(f.detail for f in d3))
comp = drift.observe(4, [(U, "Great, that completes the task, all done"),
                         (A, "Quantum tunnelling affects semiconductor design")], A, U)
check("possible completion flagged", any(f.kind == "possible_completion" for f in comp))

# --------------------------------------------------------------------------
print("Enhancement 3a: preflight catches bad configurations before a run")
from role_playing_demo import PLATFORMS  # noqa: E402

cases = [
    ("offline stub", preflight(PLATFORMS, None, None, stub=True), True),
    ("openai with no key set", preflight(PLATFORMS, "openai", None, env={}), False),
    ("openai with a key set",
     preflight(PLATFORMS, "openai", None, env={"OPENAI_API_KEY": "sk-test"}), True),
    ("ollama needs no key", preflight(PLATFORMS, "ollama", None, env={}), True),
    ("unknown provider, no model",
     preflight(PLATFORMS, "nosuchprovider", None, env={}), False),
]
caught = passed = 0
for label, result, expected_ok in cases:
    check(f"preflight: {label}", result.ok == expected_ok,
          "ok" if result.ok else "; ".join(
              f"{c.name}: {c.detail}" for c in result.checks if not c.ok))
    if not expected_ok and not result.ok:
        caught += 1
    if expected_ok and result.ok:
        passed += 1
bad_total = sum(1 for _, _, ok in cases if not ok)
good_total = sum(1 for _, _, ok in cases if ok)


def _boom(platform, model):
    raise RuntimeError("429 Too Many Requests")


create_fail = preflight(PLATFORMS, "openai", None,
                        env={"OPENAI_API_KEY": "sk-test"}, create=_boom)
check("preflight: model construction failure is reported, not raised",
      not create_fail.ok and classify_error(RuntimeError("429")) == "rate_limit")


def _quotes_key(platform, model):
    raise ValueError("Could not build the model with api_key=sk-proj-FAKEFAKE00000000fake")


from model_config import mask_secrets  # noqa: E402

leaky = preflight(PLATFORMS, "openai", None,
                  env={"OPENAI_API_KEY": "sk-proj-FAKEFAKE00000000fake"}, create=_quotes_key)
check("preflight: a construction error that quotes the API key is shown with the key hidden",
      not leaky.ok and "FAKEFAKE" not in leaky.render() and "sk-[hidden]" in leaky.render())
check("mask_secrets hides key-shaped text and leaves ordinary text alone",
      mask_secrets("key gsk_abcdefgh12345678 and Bearer abcdefgh.ijklmnop") == "key gsk_[hidden] and Bearer [hidden]"
      and mask_secrets("a task-list desk-top, error code 401") == "a task-list desk-top, error code 401")

print("Enhancement 3b: retry recovers transient failures, fails fast on auth")
retry_events = []


def flaky(failures: int, message: str):
    state = {"calls": 0}

    def fn():
        state["calls"] += 1
        if state["calls"] <= failures:
            raise RuntimeError(message)
        return "recovered"

    return fn, state


recovered = 0
scenarios = [(1, "429 Too Many Requests"), (2, "request timed out"),
             (1, "connection reset by peer")]
for fails, message in scenarios:
    fn, _ = flaky(fails, message)
    out = call_with_retry(fn, sleep=lambda s: None,
                          on_retry=lambda a, c, e: retry_events.append(c))
    if out == "recovered":
        recovered += 1
check("simulated transient failures recovered by retry",
      recovered == len(scenarios), f"{recovered}/{len(scenarios)}")

auth_fn, auth_state = flaky(5, "401 invalid api key")
try:
    call_with_retry(auth_fn, sleep=lambda s: None)
    check("rejected key fails fast", False, "no exception raised")
except RuntimeError:
    check("rejected key fails fast", auth_state["calls"] == 1,
          f"attempts made: {auth_state['calls']}")

# --------------------------------------------------------------------------
print("Enhancements 1+2b: live stub session, save, reopen, limits, pause")
from playground import Playground  # noqa: E402

db = Path(tempfile.mkdtemp()) / "sessions.db"
pg = Playground(db_path=str(db))
pg.start("Write a small trading bot in Python", "Python Programmer", "Stock Trader",
         None, None, True, True, max_turns=9)
check("session saved at start", pg.session_id is not None, f"id {pg.session_id}")
pg.run_turns(2)
pg.guide("Focus on risk checks next")
pg.instruct("Add a function that computes a moving average")
snapshot = {
    "task_original": pg.task_original, "specified_task": pg.specified_task,
    "assistant_role": pg.assistant_role, "user_role": pg.user_role,
    "platform": pg.platform_name, "model_name": pg.model_label,
    "mode": pg.mode, "concise": pg.concise, "turn": pg.turn,
    "max_turns": pg.max_turns,
    "status": "in_progress",
}
transcript_before = list(pg.transcript)
turn_before = pg.turn

store = SessionStore(db)
row = store.get_session(pg.session_id)
store.close()
check("guidance note persisted", bool(row["guidance"]) and
      row["guidance"][0]["text"] == "Focus on risk checks next")

t0 = time.perf_counter()
pg2 = Playground.reopen(pg.session_id, str(db))
restore_seconds = time.perf_counter() - t0
restored = {
    "task_original": pg2.task_original, "specified_task": pg2.specified_task,
    "assistant_role": pg2.assistant_role, "user_role": pg2.user_role,
    "platform": pg2.platform_name, "model_name": pg2.model_label,
    "mode": pg2.mode, "concise": pg2.concise, "turn": pg2.turn,
    "max_turns": pg2.max_turns,
    "status": "done" if pg2.done else "in_progress",
}
matched = sum(1 for f in RESTORED_FIELDS if restored[f] == snapshot[f])
check(f"reopened fields match ({matched}/{len(RESTORED_FIELDS)})",
      matched == len(RESTORED_FIELDS),
      "; ".join(f"{f}: {restored[f]!r} != {snapshot[f]!r}"
                for f in RESTORED_FIELDS if restored[f] != snapshot[f]))
check("transcript restored exactly", pg2.transcript == transcript_before,
      f"{len(pg2.transcript)} entries")
pg2.run_turns(1)
check("reopened session continues", pg2.turn == turn_before + 1,
      f"turn {turn_before} -> {pg2.turn}")

pg3 = Playground(db_path=str(db))
pg3.start("Plan a weekend in Montreal", "Travel Planner", "Student",
          None, None, True, False, max_turns=2)
pg3.run_turns(5)
check("turn limit stops the run", pg3.turn == 2 and
      pg3.terminated.startswith("Turn limit"), f"turn {pg3.turn}, {pg3.terminated!r}")
check("a run stopped by the turn limit takes no further turn",
      pg3.run_turns(1) == [] and pg3.turn == 2 and not pg3.paused)

# Pause and resume, on a live run: a generous limit, so the run is neither
# done nor stopped when it is paused, and a turn is run after the resume.
pg4 = Playground(db_path=str(db))
pg4.start("Plan a weekend in Montreal", "Travel Planner", "Student",
          None, None, True, False, max_turns=10)
pg4.run_turns(1)
check("the run is live before the pause: one turn taken, not done, not stopped",
      pg4.turn == 1 and not pg4.done and not pg4.terminated and not pg4.paused,
      f"turn {pg4.turn}, terminated {pg4.terminated!r}")
pg4.set_paused(True)
paused_at, entries_at_pause = pg4.turn, len(pg4.transcript)
held = pg4.run_turns(1)
check("a paused live run takes no turn: nothing returned, turn count unchanged",
      held == [] and pg4.turn == paused_at and len(pg4.transcript) == entries_at_pause
      and pg4.paused and not pg4.terminated,
      f"turn {pg4.turn}, {len(held)} new entries")
pg4.set_paused(False)
entries_at_resume = len(pg4.transcript)
after = pg4.run_turns(1)
speakers_after = [who for who, _text in after]
check("after resume the next turn runs: the turn count advances",
      not pg4.paused and pg4.turn == paused_at + 1, f"turn {paused_at} -> {pg4.turn}")
check("after resume both agents speak and their messages join the transcript",
      "Student" in speakers_after and "Travel Planner" in speakers_after
      and len(pg4.transcript) == entries_at_resume + len(after)
      and pg4.transcript[-len(after):] == after,
      f"{len(after)} new entries from {speakers_after}")
check("the pause and the resume are both noted in the transcript, in order",
      [text for who, text in pg4.transcript if who == "System" and "human supervisor" in text]
      == ["Run paused by the human supervisor.", "Run resumed by the human supervisor."])
pause_held_turn, resumed_turn = paused_at, pg4.turn

# --------------------------------------------------------------------------
print()
print("EVIDENCE SUMMARY")
print(f"  E1 fields restored on reopen: {matched}/{len(RESTORED_FIELDS)} "
      f"(baseline: 0/{len(RESTORED_FIELDS)}; Phase 1 kept sessions in memory only)")
print(f"  E1 restore time: {restore_seconds:.3f} s for a {len(transcript_before)}-entry transcript")
print(f"  E2 scripted stall: repetition flagged at turn 2, stall flagged at turn "
      f"{first_stall_turn} (baseline: never detected)")
print("  E2 turn limit: an unpaused run stopped at 2 of 2 turns")
print(f"  E2 pause/resume: on a live run with a 10-turn limit, pause held the run at turn "
      f"{pause_held_turn}; after resume it ran turn {resumed_turn} "
      f"({len(after)} new transcript entries)")
print(f"  E3 preflight: {caught}/{bad_total} bad configurations caught before start; "
      f"{passed}/{good_total} good configurations passed")
print(f"  E3 retry: {recovered}/{len(scenarios)} simulated transient failures recovered; "
      "a rejected key failed on the first attempt with no retries")
print()
if FAILURES:
    print(f"RESULT: {len(FAILURES)} check(s) failed: {FAILURES}")
    sys.exit(1)
print("RESULT: all checks passed")
