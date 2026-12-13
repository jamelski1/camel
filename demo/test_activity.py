"""Verification for the live activity indicator (SENG 691 Phase 3).

Runs fully offline; no API key is needed. It covers:

  The state mapping in activity.py: an activity in flight is the only thing
  that reads as working; each end of a run (declared done, stopped by an
  agent, stopped at the limit, paused, failed) has its own state; and a run
  with nothing in flight is idle.
  The verbs and their cycling, the mm:ss timer, and the stall wording.
  The rendered indicator, and the page script that moves it.
  The engine and the session screen: the activity names the agent that is
  replying, its clock restarts with each activity, a run that ends leaves
  nothing marked as working, and a failed step shows as failed, in red.

Run:  python demo/test_activity.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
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

import activity  # noqa: E402
from activity import (DONE, FAILED, IDLE, NONE, PAUSED, STALL_SECONDS, STOPPED, VERBS,  # noqa: E402
                      VERB_SECONDS, WORKING, agent_replying, describe, format_elapsed,
                      indicator_html, run_state, verb_at, verb_offset)

FAILURES = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(label)


REPLY = agent_replying("Expert Assistant", 2)
AGENT_STOP = "Mars Fact Checker stopped: ['length']"
LIMIT = "Turn limit reached (6 turns)"

# --------------------------------------------------------------------------
print("Activity a: the state comes from the run's real flags")
check("an activity in flight is working",
      run_state(busy=REPLY, has_session=True) == WORKING)
check("each end of a run has its own state, none of them working",
      run_state(has_session=True, done=True) == DONE
      and run_state(has_session=True, terminated=AGENT_STOP) == STOPPED
      and run_state(has_session=True, terminated=LIMIT) == STOPPED
      and run_state(has_session=True, paused=True) == PAUSED
      and run_state(has_session=True, failure="The provider refused the call.") == FAILED)
check("a run with nothing in flight is idle, and no run at all shows nothing",
      run_state(has_session=True) == IDLE and run_state() == NONE
      and indicator_html() == "")
check("with nothing in flight, no combination of flags reads as working",
      all(run_state(has_session=True, done=d, terminated=t, paused=p, failure=f) != WORKING
          for d in (False, True) for t in ("", AGENT_STOP) for p in (False, True)
          for f in ("", "boom")))
check("a failed step outranks the run's other flags, and done outranks stopped and paused",
      run_state(has_session=True, failure="boom", paused=True, terminated=LIMIT) == FAILED
      and run_state(has_session=True, done=True, terminated=LIMIT, paused=True) == DONE
      and run_state(has_session=True, terminated=LIMIT, paused=True) == STOPPED)
check("a call still in flight after the run ended is working, and says the run has ended",
      run_state(busy=activity.NARRATOR, has_session=True, terminated=AGENT_STOP) == WORKING
      and describe(WORKING, busy=activity.NARRATOR, terminated=AGENT_STOP)["note"]
      == "The run itself has stopped."
      and describe(WORKING, busy=activity.NARRATOR, done=True)["note"] == "The run itself is done.")
check("setting up is working even before the session exists",
      run_state(busy=activity.SETTING_UP, has_session=False) == WORKING)

# --------------------------------------------------------------------------
print("Activity b: what each state says")
working = describe(WORKING, busy=REPLY + ".", elapsed=7)
check("working names the activity concretely, with a verb and a timer",
      working == dict(headline=verb_at(7, REPLY), detail="Expert Assistant is replying (turn 2)",
                      timer="00:07", note=""), str(working))
check("the concrete activities are worded in one place",
      agent_replying("Task Owner", 1) == "Task Owner is replying (turn 1)"
      and activity.NARRATOR == "The Narrator is summing up"
      and activity.ORCHESTRATOR == "The orchestrator is reading the task and proposing a team"
      and activity.MODEL_CHECK == "Checking the team and its models"
      and activity.comparison_run("A", "Core pair", "openrouter/free via openrouter")
      == "Run A of the comparison is running: Core pair, every agent on "
         "openrouter/free via openrouter")
check("done, stopped by an agent, and stopped at the limit each say so",
      describe(DONE) == dict(headline="Done", detail="The task was declared complete.",
                             note="Nothing is running.")
      and describe(STOPPED, terminated=AGENT_STOP)["detail"]
      == "The run stopped: Mars Fact Checker stopped: ['length']."
      and describe(STOPPED, terminated=LIMIT)["detail"] == "The run stopped at its turn limit."
      and describe(STOPPED, terminated=LIMIT)["note"] == "Nothing is running.")
paused = describe(PAUSED, turn=3)
check("paused says paused, with the timer marked as stopped",
      paused["headline"] == "Paused"
      and paused["detail"] == "Paused by you after turn 3. Press Resume to continue."
      and paused["note"] == "Nothing is running; the timer is stopped."
      and "timer" not in paused)
check("failed carries the reason; idle says nothing is running",
      describe(FAILED, failure="The provider refused the call.")
      == dict(headline="Failed", detail="The last step failed: The provider refused the call.",
              note="Nothing is running now.")
      and describe(IDLE)["detail"] == "Waiting for you. Nothing is running.")
check("only the working state has a verb or a timer",
      all("timer" not in describe(s, terminated=LIMIT, failure="x")
          and describe(s, terminated=LIMIT, failure="x")["headline"] not in VERBS
          for s in (FAILED, DONE, STOPPED, PAUSED, IDLE)))
check("a pause asked for mid-step is shown beside the step still in flight",
      describe(WORKING, busy=REPLY, paused=True)["note"]
      == "Pause requested: the run will hold when this step ends.")

# --------------------------------------------------------------------------
print("Activity c: the verbs, the timer, and a stall")
check("the verb list is pinned, playful, and starts with the plain ones",
      VERBS[:4] == ("Working", "Thinking", "Germinating", "Contemplating")
      and len(VERBS) == 16 and len(set(VERBS)) == 16
      and all(v.istitle() and v.endswith("ing") for v in VERBS), ", ".join(VERBS))
check("a verb shows for a few seconds, then the next one",
      VERB_SECONDS == 3
      and [verb_at(s) for s in (0, 1, 2, 3, 5, 6)] == ["Working"] * 3 + ["Thinking"] * 2
      + ["Germinating"])
check("the cycle goes through every verb in order and comes round again",
      [verb_at(i * VERB_SECONDS) for i in range(len(VERBS))] == list(VERBS)
      and verb_at(len(VERBS) * VERB_SECONDS) == VERBS[0])
check("a new activity restarts the cycle at its own place, the same every time",
      verb_at(0, REPLY) == VERBS[verb_offset(REPLY)]
      and verb_at(VERB_SECONDS, REPLY) == VERBS[(verb_offset(REPLY) + 1) % len(VERBS)]
      and verb_offset(REPLY) != verb_offset(activity.NARRATOR)
      and verb_offset(REPLY) == verb_offset(REPLY))
check("elapsed time is mm:ss, and minutes keep counting past the hour",
      [format_elapsed(s) for s in (0, 7, 59, 60, 125, 3599, 4503, 7.9, -3, None)]
      == ["00:00", "00:07", "00:59", "01:00", "02:05", "59:59", "75:03", "00:07", "00:00",
          "00:00"])
check("a long call is not hidden: after a generous wait the wording says so",
      STALL_SECONDS == 90
      and describe(WORKING, busy=REPLY, elapsed=STALL_SECONDS - 1)["note"] == ""
      and describe(WORKING, busy=REPLY, elapsed=STALL_SECONDS)["note"]
      == "Still waiting on the model."
      and describe(WORKING, busy=REPLY, elapsed=400)["timer"] == "06:40")

# --------------------------------------------------------------------------
print("Activity d: the rendered indicator and the page script")
html = indicator_html(busy=REPLY, elapsed=7.4, has_session=True, live=True)
check("a working indicator carries its state, verb place, activity, and seconds",
      html.startswith(f'<div class="activity activity-working activity-live '
                      f'activity-offset-{verb_offset(REPLY)}">')
      and f'<span class="activity-verb">{verb_at(7, REPLY)}</span>' in html
      and '<span class="activity-what">Expert Assistant is replying (turn 2)</span>' in html
      and '<span class="activity-timer">00:07</span>' in html, html)
check("it uses class names only, which the page's sanitizer keeps",
      "data-" not in html and "<script" not in html and "style=" not in html)
check("a one-off indicator is not marked live",
      "activity-live" not in indicator_html(busy=activity.ORCHESTRATOR)
      and "activity-working" in indicator_html(busy=activity.ORCHESTRATOR))
ended = {state: indicator_html(has_session=True, **flags) for state, flags in (
    (DONE, dict(done=True)), (STOPPED, dict(terminated=AGENT_STOP)),
    (PAUSED, dict(paused=True, turn=1)), (FAILED, dict(failure="boom")), (IDLE, {}))}
check("no ended state is drawn as working, with a verb, or with a timer",
      all(f"activity-{state}" in text and "activity-working" not in text
          and "activity-verb" not in text and "activity-timer" not in text
          for state, text in ended.items()))
check("a failure is drawn in the app's red error style, and only a failure",
      'class="pg-error" style="color:#dc2626"' in ended[FAILED]
      and not any("pg-error" in text for state, text in ended.items() if state != FAILED))
check("what the indicator shows is escaped",
      "&lt;b&gt;" in indicator_html(busy="<b>x</b> is replying", has_session=True))
script = activity.INDICATOR_JS
check("the page script moves only working indicators, and never sets a state",
      '.activity.activity-working' in script and "setInterval" in script
      and "activity-done" not in script and "activity-stopped" not in script
      and "classList.add" not in script and "classList.remove" not in script)
check("the script carries the same verbs, pace, and stall wording as the server",
      all(f'"{verb}"' in script for verb in VERBS)
      and f"VERB_SECONDS = {VERB_SECONDS}" in script and f"STALL = {STALL_SECONDS}" in script
      and '"Still waiting on the model."' in script)
check("if the server goes quiet, a live indicator says so instead of claiming work",
      f"SILENT = {activity.SILENT_SECONDS}" in script and "activity-live" in script
      and "No word from the server for" in script and activity.SILENT_SECONDS == 30
      and activity.TICK_SECONDS * 3 < activity.SILENT_SECONDS)

# --------------------------------------------------------------------------
print("Activity e: the engine names what is in flight")
import playground  # noqa: E402
from model_config import STUB_MODEL  # noqa: E402
from playground import Playground  # noqa: E402
from team_config import AgentSpec, LEAD_ROLE, WORKER_ROLE  # noqa: E402

tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
db = os.path.join(tmp.name, "activity.db")
os.environ["PLAYGROUND_DB"] = db
TEAM = [AgentSpec("Task Owner", LEAD_ROLE, STUB_MODEL),
        AgentSpec("Expert Assistant", WORKER_ROLE, STUB_MODEL)]
pg = Playground(db_path=db)
pg.start("Plan a picnic", team=TEAM, max_turns=5, specify=False)
seen = []
for name, agent in pg.session.agents.items():
    real = agent.step
    agent.step = (lambda prompt, real=real: (seen.append((pg.busy, pg.busy_seconds())),
                                             real(prompt))[1])
pg.busy = "The team is taking turn 1"
pg.run_turns(1)
check("while each agent's call is in flight the activity names that agent and the turn",
      [text for text, _secs in seen] == ["Task Owner is replying (turn 1)",
                                         "Expert Assistant is replying (turn 1)"], str(seen))
check("each agent's activity starts its own clock",
      all(0 <= secs < 1 for _text, secs in seen))
check("when the call returns the activity goes back to what it was",
      pg.busy == "The team is taking turn 1")
pg.busy = ""
check("with nothing in flight there is no activity and no time on the clock",
      pg.busy == "" and pg.busy_seconds() == 0.0)
pg.busy = "Slow step"
pg.busy_since -= 125
check("the clock is the time since the current activity began",
      format_elapsed(pg.busy_seconds()) == "02:05")
pg.busy = "Slow step"
kept = pg.busy_seconds()
pg.busy = "Next step"
check("the clock keeps running for the same activity and restarts for a new one",
      kept >= 125 and pg.busy_seconds() < 1)
pg.busy = ""
pg.last_error = "The provider refused the call."
pg.busy = "Trying again"
check("starting a new activity clears the last failure", pg.last_error == "")
pg.busy = ""
broken = pg.session.agents["Expert Assistant"]
broken.step = lambda prompt: (_ for _ in ()).throw(RuntimeError("Error code: 402"))
try:
    pg.run_turns(1)
    raised = False
except Exception:
    raised = True
check("a call that fails leaves nothing marked as in flight", raised and pg.busy == "")

# --------------------------------------------------------------------------
print("Activity f: the session screen's indicator")
ui = playground.build_ui(default_stub=True)
fns = {}
for f in ui.fns.values() if isinstance(ui.fns, dict) else ui.fns:
    fns.setdefault(getattr(f, "api_name", None) or f.name, f.fn)
rows = [dict(name=s.name, role=s.role, model=s.model) for s in TEAM]
steps = list(fns["start"](Playground(), "Plan a picnic", rows, False, True, "2", False))
check("starting shows the setting-up activity, then leaves the run idle",
      "activity-working" in steps[0][3] and "Setting up: checking the models" in steps[0][3]
      and "activity-idle" in steps[-1][3] and "activity-working" not in steps[-1][3]
      and steps[-1][0].busy == "")
check("the old static line is gone from the status strip",
      not any("**Working:**" in step[3] for step in steps))
run = steps[-1][0]
views = list(fns["runall"](run))
statuses = [view[1] for view in views]
check("during a run the indicator is working and names the turn, then the Narrator",
      "activity-working" in statuses[0] and "The team is taking turn 1" in statuses[0]
      and any("The Narrator is summing up" in s for s in statuses))
check("a run that reaches its turn limit ends on the stopped state, not working",
      run.terminated.startswith("Turn limit") and "activity-stopped" in statuses[-1]
      and "The run stopped at its turn limit." in statuses[-1]
      and "activity-working" not in statuses[-1] and run.busy == "")
import gradio as gr  # noqa: E402

tick = fns["activity"](run)
check("the page's periodic check reports the same real state",
      "activity-stopped" in tick and "activity-working" not in tick)
skipped = fns["activity"](Playground())
check("with no session the periodic check changes nothing",
      skipped != "" and not isinstance(skipped, str))
check("the session screen is re-read every few seconds by a timer",
      [b.value for b in ui.blocks.values() if type(b).__name__ == "Timer"]
      == [activity.TICK_SECONDS])

live = list(fns["start"](Playground(), "Plan a picnic", rows, False, True, "6", False))[-1][0]
live.run_turns(1)
paused_view = fns["pause"](live)[1]
check("a paused run shows paused, with nothing working",
      "activity-paused" in paused_view and "Paused by you after turn 1" in paused_view
      and "the timer is stopped" in paused_view and "activity-working" not in paused_view)
check("resuming leaves the paused state",
      "activity-idle" in fns["resume"](live)[1])
live.session.agents["Expert Assistant"].step = lambda prompt: types.SimpleNamespace(
    terminated=False, msgs=[], info={"termination_reasons": ["length"]})
stopped_views = [view[1] for view in fns["runall"](live)]
check("a run stopped by an agent ends on the stopped state with the reason",
      "activity-stopped" in stopped_views[-1]
      and "The run stopped: Expert Assistant stopped: the model reached its length limit" in stopped_views[-1]
      and "[&#x27;length" not in stopped_views[-1] and "['length" not in stopped_views[-1]
      and "activity-working" not in stopped_views[-1] and live.busy == "")

failing = list(fns["start"](Playground(), "Plan a picnic", rows, False, True, "6", False))[-1][0]
failing.session.agents["Task Owner"].step = lambda prompt: (_ for _ in ()).throw(
    RuntimeError("Error code: 402 - This request requires more credits"))
try:
    list(fns["runall"](failing))
    failed_raised = False
except gr.Error:
    failed_raised = True
after_failure = fns["activity"](failing)
check("a failed step shows as failed, in red, with nothing left working",
      failed_raised and failing.busy == "" and "activity-failed" in after_failure
      and "The last step failed:" in after_failure and "pg-error" in after_failure
      and "activity-working" not in after_failure)

done_run = list(fns["start"](Playground(), "Plan a picnic", rows, False, True, "6", False))[-1][0]
done_run.session.agents["Task Owner"].step = lambda prompt: types.SimpleNamespace(
    terminated=False, info={}, msgs=[types.SimpleNamespace(content="Good. CAMEL_TASK_DONE")])
done_views = [view[1] for view in fns["runall"](done_run)]
check("a run declared done ends on the done state",
      done_run.done and "activity-done" in done_views[-1]
      and "The task was declared complete." in done_views[-1]
      and "activity-working" not in done_views[-1])


def cut_off(handler_steps):
    """Take a handler's first step, then close it, as a dropped page does."""
    next(handler_steps)
    handler_steps.close()


dropped = list(fns["start"](Playground(), "Plan a picnic", rows, False, True, "6", False))[-1][0]
cut_off(fns["runall"](dropped))
check("a run whose page went away part-way is not left marked as working",
      dropped.busy == "" and "activity-working" not in fns["activity"](dropped))
check("the page loads the indicator's script alongside the sidebar's",
      activity.INDICATOR_JS.strip() in playground.PAGE_JS
      and playground.SIDEBAR_JS.strip() in playground.PAGE_JS
      and playground.PAGE_JS.startswith("() => {"))

# --------------------------------------------------------------------------
print()
if FAILURES:
    print(f"RESULT: {len(FAILURES)} check(s) failed: {FAILURES}")
    sys.exit(1)
print("RESULT: all checks passed")
