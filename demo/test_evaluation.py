"""Verification for session evaluation and model comparison (SENG 691 Phase 3,
Feature 2).

Runs fully offline; no API key is needed. The metrics are checked on synthetic
saved sessions (plain dictionaries shaped like session_store.get_session's),
and the comparison runner on the offline stub model. It covers:

  Metrics per session: each outcome (declared done, the turn limit, stopped
  by the user, ended in error, and the two the data also has), turns against
  the limit, messages per agent, team shape and models, a verification
  specialist's messages, and transcript size in words.
  Aggregates over a mixed set, per model and per team shape.
  Dashboard assembly: the sessions table newest first, the aggregate tables,
  the two-session comparison, and a failure shown in the red error style.
  The store: the one new field, run_group, saved and migrated in place.
  The comparison runner in stub mode: two saved sessions with the right
  configurations and outcomes, a failing run recorded as its outcome while
  the other still completes, and the Evaluation tab's handlers.
  A run that ends because an agent stopped (paused, resumed, then an agent
  returning no message): saved, listed, and classified as stopped for another
  reason.

Run:  python demo/test_evaluation.py
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Offline by construction: no provider key reaches these checks, whether it
# sits in the shell or in a .env file (CAMEL loads one when it is imported,
# and a variable that is already set, even to nothing, is not overridden).
# The names are the key variables of the PLATFORMS table, plus its defaults.
for _name in ("OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY",
              "CEREBRAS_API_KEY", "ANTHROPIC_API_KEY", "MODEL_PLATFORM", "MODEL_NAME"):
    os.environ[_name] = ""

import evaluation  # noqa: E402
import playground  # noqa: E402
from evaluation import (CORE_TEAM, ORCHESTRATED_TEAM, OUTCOMES, RunConfig, aggregate,  # noqa: E402
                        aggregate_table, all_metrics, comparison_html, comparison_table,
                        comparison_tag, html_table, plan_text, same_task, session_metrics,
                        session_table, sessions_html)
from model_config import STUB_MODEL, is_error_text, known_models  # noqa: E402
from playground import PLATFORMS, Playground, run_comparison, run_configuration  # noqa: E402
from session_store import SessionStore  # noqa: E402
from team_config import AgentSpec, LEAD_ROLE, WORKER_ROLE  # noqa: E402

FAILURES = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(label)


FREE = "openrouter:openrouter/free"
GPT = "openrouter:openai/gpt-6.2-sol"
OWNER, EXPERT, CHECKER = "Task Owner", "Expert Assistant", "Fact Checker"
CHECKER_ROLE = ("You check the claims. You speak after Expert Assistant and address only "
                "your specialty, verifying factual claims.")


def team(model, *extra):
    return [AgentSpec(OWNER, LEAD_ROLE, model), AgentSpec(EXPERT, WORKER_ROLE, model),
            *[AgentSpec(name, role, model) for name, role in extra]]


def saved(session_id, task, agents, messages, status, turn, max_turns=6,
          created="2026-12-06T10:00:00", **extra):
    """A saved session, shaped like session_store.get_session's result."""
    return dict(session_id=session_id, created_at=created, updated_at=created,
                task_original=task, specified_task="", user_role=agents[0].name,
                assistant_role=agents[-1].name, platform="openrouter",
                model_name="openrouter/free", status=status, turn=turn,
                max_turns=max_turns, team=agents, messages=messages, guidance=[], **extra)


MARS = "Write a short brief on Mars with three data points and verify them"
DONE = saved(1, MARS, team(FREE), [
    (OWNER, "Please write the brief."),
    (EXPERT, "Mars is the fourth planet. A sol lasts about 24.6 hours."),
    (OWNER, "Good. CAMEL_TASK_DONE"),
    ("System", "Task Owner declared the task done."),
    ("Narrator", "The expert wrote the brief and the owner accepted it."),
], "done", 1, created="2026-12-06T09:00:00")
LIMIT = saved(2, MARS, team(GPT), [
    (OWNER, "Write it."), (EXPERT, "Draft one."),
    (OWNER, "Shorter."), (EXPERT, "Draft two."),
    ("System", "Turn limit reached (2 turns). Start a new session with a higher max "
               "turns to go further."),
], "stopped", 2, max_turns=2, created="2026-12-06T09:10:00")
CHECKED = saved(3, MARS, team(GPT, (CHECKER, CHECKER_ROLE)), [
    (OWNER, "Write the brief."), (EXPERT, "Mars has two moons."),
    (CHECKER, "Verified: two moons. Could not verify: none."),
    (OWNER, "Fix nothing. Give the final version."), (EXPERT, "Mars has two moons."),
    (CHECKER, "Verified again."),
    (OWNER, "CAMEL_TASK_DONE"), ("System", "Task Owner declared the task done."),
], "done", 2, created="2026-12-06T09:20:00", run_group="cmp-20261206-092000")
PAUSED = saved(4, "Plan a picnic", team(FREE), [
    (OWNER, "Plan it."), (EXPERT, "Here is a plan."),
    ("System", "Run paused by the human supervisor."),
    ("System", "Run resumed by the human supervisor."),
    ("Human", "Keep it under fifty words."),
    ("System", "Run paused by the human supervisor."),
], "in_progress", 1, created="2026-12-06T09:30:00")
FAILED = saved(5, MARS, team(GPT), [
    (OWNER, "Write it."),
    ("System", "Run failed: The provider refused the call: not enough credits."),
], "error", 0, created="2026-12-06T09:40:00", run_group="cmp-20261206-092000")
LEFT = saved(6, "Plan a picnic", team(FREE), [(OWNER, "Plan it."), (EXPERT, "A plan.")],
             "in_progress", 1, created="2026-12-06T09:50:00")
AGENT_STOP = saved(7, "Plan a picnic", team(FREE), [
    (OWNER, "Plan it."), ("System", "Expert Assistant stopped: ['max_tokens_exceeded']"),
], "stopped", 0, created="2026-12-06T09:55:00")
OLD = dict(session_id=8, created_at="2026-11-01T08:00:00", task_original="Explain tides",
           specified_task="", user_role="Student", assistant_role="Teacher",
           platform="groq", model_name="openai/gpt-oss-120b", status="done", turn=3,
           max_turns=12, team=[], guidance=[],
           messages=[("Student", "Explain tides."), ("Teacher", "The moon pulls the sea."),
                     ("Student", "CAMEL_TASK_DONE")])
MIXED = saved(9, "Plan a picnic", [AgentSpec(OWNER, LEAD_ROLE, FREE),
                                   AgentSpec(EXPERT, WORKER_ROLE, GPT)],
              [(OWNER, "Plan it."), (EXPERT, "A plan.")], "in_progress", 1,
              created="2026-12-06T09:58:00")
ALL = [DONE, LIMIT, CHECKED, PAUSED, FAILED, LEFT, AGENT_STOP, OLD, MIXED]

# --------------------------------------------------------------------------
print("Evaluation a: the outcome of a session")
done, limit, checked = session_metrics(DONE), session_metrics(LIMIT), session_metrics(CHECKED)
check("a session whose lead wrote the completion token is declared done",
      done.outcome == "done" and done.completed and done.outcome_label == "Declared done")
check("a session stopped by the turn limit says so",
      limit.outcome == "turn_limit" and not limit.completed
      and limit.outcome_label == "Stopped at the turn limit")
check("a session paused and not resumed was stopped by the user",
      session_metrics(PAUSED).outcome == "user")
failed = session_metrics(FAILED)
check("a failed run ended in error, with the failure text as its detail",
      failed.outcome == "error"
      and failed.outcome_detail == "The provider refused the call: not enough credits.")
check("the data's other two endings are named, not folded into the four",
      session_metrics(LEFT).outcome == "unfinished"
      and session_metrics(AGENT_STOP).outcome == "stopped"
      and "max_tokens_exceeded" in session_metrics(AGENT_STOP).outcome_detail
      and set(OUTCOMES) == {"done", "turn_limit", "user", "error", "stopped", "unfinished"})
token_only = dict(DONE, status="in_progress")
check("the completion token counts even if the saved status was never updated",
      session_metrics(token_only).outcome == "done")
quoted = saved(10, MARS, team(FREE), [(OWNER, "Write it."),
                                      (EXPERT, "I will not say CAMEL_TASK_DONE myself.")],
               "in_progress", 1)
check("the token only counts from the lead, who alone declares the task done",
      session_metrics(quoted).outcome == "unfinished")

# --------------------------------------------------------------------------
print("Evaluation b: turns, messages, team shape, models, words")
check("turns are reported against the session's own limit",
      (done.turns, done.max_turns) == (1, 6) and (limit.turns, limit.max_turns) == (2, 2))
check("messages are counted per agent from the transcript, agents only",
      done.messages_per_agent == {OWNER: 2, EXPERT: 1}
      and checked.messages_per_agent == {OWNER: 3, EXPERT: 2, CHECKER: 2}
      and session_metrics(PAUSED).human_messages == 1)
check("team shape comes from the saved team configuration",
      done.shape == "Core pair" and not done.has_specialist and len(done.team) == 2
      and checked.shape == "Core pair + 1 specialist" and checked.has_specialist
      and evaluation.team_shape(4) == "Core pair + 2 specialists"
      and evaluation.team_shape(1) == "Single agent")
check("models used come from the saved team configuration",
      done.models == [FREE] and done.model_group == "openrouter/free via openrouter"
      and limit.model_group == "openai/gpt-6.2-sol via openrouter"
      and session_metrics(MIXED).models == [FREE, GPT]
      and session_metrics(MIXED).model_group.startswith("Mixed: "))
check("a verification specialist's messages are counted where one was present",
      checked.verifiers == [CHECKER] and checked.verifier_messages == 2
      and done.verifiers == [] and done.verifier_messages == 0)
renamed = saved(11, MARS, team(FREE, ("Reviewer", "You verify every figure in the result.")),
                [("Reviewer", "All figures hold.")], "in_progress", 1)
critic = saved(12, MARS, team(FREE, ("Writing Critic", "You critique the writing.")),
               [("Writing Critic", "Shorten the opening.")], "in_progress", 1)
check("a verifier is recognised by its role as well as its name; a critic is not one",
      session_metrics(renamed).verifiers == ["Reviewer"]
      and session_metrics(critic).verifiers == [] and session_metrics(critic).has_specialist)
check("the core pair is never counted as a verification specialist",
      session_metrics(saved(13, MARS, [AgentSpec("Fact Checker", "You verify.", FREE),
                                       AgentSpec(EXPERT, WORKER_ROLE, FREE)],
                            [], "in_progress", 0)).verifiers == [])
check("transcript size is a word count of every saved message",
      done.transcript_words == sum(len(text.split()) for _who, text in DONE["messages"])
      and done.agent_words == sum(len(t.split()) for w, t in DONE["messages"]
                                  if w in (OWNER, EXPERT))
      and done.agent_words < done.transcript_words)
old = session_metrics(OLD)
check("a session saved before Phase 3 is read from its role and model columns",
      old.team == [("Student", "groq:openai/gpt-oss-120b"), ("Teacher", "groq:openai/gpt-oss-120b")]
      and old.shape == "Core pair" and old.outcome == "done"
      and old.messages_per_agent == {"Student": 2, "Teacher": 1})
check("a session is identifiable by its task's opening words, date, and outcome",
      done.task_opening == "Write a short brief on Mars with three …"
      and done.date == "2026-12-06 09:00"
      and done.label == "#1 · 2026-12-06 09:00 · Write a short brief on Mars with three … · "
                        "Declared done")
check("nothing that the store does not save is reported",
      not any(hasattr(done, name) for name in ("tokens", "cost", "seconds", "score", "quality")))

# --------------------------------------------------------------------------
print("Evaluation c: aggregates over a mixed set")
metrics = all_metrics(ALL)
by_model = {a.group: a for a in aggregate(metrics, "model")}
free, gpt = by_model["openrouter/free via openrouter"], by_model["openai/gpt-6.2-sol via openrouter"]
check("per model: session count, completions, average turns to completion",
      (free.sessions, free.completions, free.avg_turns_to_completion) == (4, 1, 1.0)
      and (gpt.sessions, gpt.completions, gpt.avg_turns_to_completion) == (3, 1, 2.0),
      f"free {free}, gpt {gpt}")
check("a team on two models is its own group, counted for neither",
      sum(a.sessions for a in by_model.values()) == len(ALL)
      and any(name.startswith("Mixed: ") and a.sessions == 1 for name, a in by_model.items()))
by_shape = {a.group: a for a in aggregate(metrics, "shape")}
check("per team shape: session count, completions, average turns to completion",
      (by_shape["Core pair"].sessions, by_shape["Core pair"].completions,
       by_shape["Core pair"].avg_turns_to_completion) == (8, 2, 2.0)
      and (by_shape["Core pair + 1 specialist"].sessions,
           by_shape["Core pair + 1 specialist"].avg_turns_to_completion) == (1, 2.0))
none_done = aggregate([session_metrics(LIMIT), session_metrics(FAILED)], "model")
check("a group with no completed session has no average, not a zero",
      none_done[0].completions == 0 and none_done[0].avg_turns_to_completion is None
      and aggregate_table([session_metrics(LIMIT)], "model")[1][0][-1] == "none completed")
check("the average counts completed sessions only",
      aggregate([session_metrics(DONE), session_metrics(LIMIT.copy() | {"team": team(FREE)})],
                "model")[0].avg_turns_to_completion == 1.0)

# --------------------------------------------------------------------------
print("Evaluation d: dashboard assembly")
headers, rows = session_table(metrics)
check("the sessions table is newest first",
      [m.session_id for m in metrics] == [9, 7, 6, 5, 4, 3, 2, 1, 8]
      and [r[0] for r in rows][:3] == ["#9", "#7", "#6"])
row3 = rows[[m.session_id for m in metrics].index(3)]
check("each row carries the task opening, date, outcome, and the metrics",
      headers == ["Session", "Date", "Task", "Outcome", "Turns / limit", "Team", "Models",
                  "Messages per agent", "Verification specialist messages", "Words",
                  "Correctness"]
      and row3[1:6] == ["2026-12-06 09:20", "Write a short brief on Mars with three …",
                        "Declared done", "2 / 6", "Core pair + 1 specialist (3)"]
      and row3[7] == "Task Owner 3, Expert Assistant 2, Fact Checker 2"
      and row3[8] == "2 (from Fact Checker)", str(row3))
table = sessions_html(metrics)
check("a failed session's outcome is red in the table, and only that cell",
      table.count('class="pg-error"') == 1
      and '<span class="pg-error" style="color:#dc2626">Ended in error</span>' in table)
check("the table escapes what it shows",
      "&lt;b&gt;" in html_table(["Task"], [["<b>bold</b>"]])
      and "Nothing to show yet" in html_table(["Task"], []))
model_headers, model_rows = aggregate_table(metrics, "model")
shape_headers, shape_rows = aggregate_table(metrics, "shape")
check("the aggregate tables carry the three figures per group",
      model_headers == ["Model", "Sessions", "Declared done", "Average turns to completion"]
      and shape_headers[0] == "Team shape"
      and ["Core pair", "8", "2", "2.0"] in shape_rows
      and ["openai/gpt-6.2-sol via openrouter", "3", "1", "2.0"] in model_rows)
cmp_headers, cmp_rows = comparison_table(done, checked)
as_dict = {r[0]: r[1:] for r in cmp_rows}
check("a comparison puts two sessions' metrics in two columns",
      cmp_headers == ["Metric", "Session #1", "Session #3"]
      and as_dict["Outcome"] == ["Declared done", "Declared done"]
      and as_dict["Turns completed / limit"] == ["1 / 6", "2 / 6"]
      and as_dict["Team shape"] == ["Core pair (2 agents)", "Core pair + 1 specialist (3 agents)"]
      and as_dict["Models"] == ["openrouter/free via openrouter",
                                "openai/gpt-6.2-sol via openrouter"]
      and as_dict["Verification specialist messages"] == ["none present",
                                                          "2 (from Fact Checker)"]
      and as_dict["Transcript size (words)"] == [str(done.transcript_words),
                                                 str(checked.transcript_words)])
check("the comparison has no score or rating row",
      not any(word in r[0].lower() for r in cmp_rows
              for word in ("score", "quality", "rating", "winner", "better")))
failed_cmp = comparison_html(checked, failed)
check("a failed run's outcome is red in the comparison, with its reason",
      failed_cmp.count('class="pg-error"') == 1
      and "Ended in error: The provider refused the call: not enough credits." in failed_cmp
      and not is_error_text(comparison_html(done, checked)))
check("the dashboard can tell when two sessions did not run the same task",
      same_task(done, checked) and not same_task(done, session_metrics(PAUSED)))

# --------------------------------------------------------------------------
print("Evaluation e: the store keeps one new field, migrated in place")
tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
old_db = os.path.join(tmp.name, "old.db")
con = sqlite3.connect(old_db)
con.executescript("""
CREATE TABLE sessions (
    session_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL, task_original TEXT NOT NULL,
    specified_task TEXT NOT NULL DEFAULT '', assistant_role TEXT NOT NULL,
    user_role TEXT NOT NULL, platform TEXT NOT NULL DEFAULT '',
    model_name TEXT NOT NULL DEFAULT '', mode TEXT NOT NULL DEFAULT '',
    concise INTEGER NOT NULL DEFAULT 1, turn INTEGER NOT NULL DEFAULT 0,
    max_turns INTEGER NOT NULL DEFAULT 12, status TEXT NOT NULL DEFAULT 'in_progress',
    team_config TEXT NOT NULL DEFAULT '');
INSERT INTO sessions (created_at, updated_at, task_original, assistant_role, user_role,
                      platform, model_name, status, turn)
VALUES ('2026-11-28T10:00:00', '2026-11-28T10:00:00', 'Explain tides', 'Teacher',
        'Student', 'stub', 'STUB', 'done', 2);
""")
con.commit()
con.close()
store = SessionStore(old_db)
columns = {r[1] for r in store.db.execute("PRAGMA table_info(sessions)")}
before = store.get_session(1)
new_id = store.create_session(task_original="Plan a picnic", specified_task="",
                              assistant_role=EXPERT, user_role=OWNER, platform="stub",
                              model_name="STUB", mode="stub", concise=True,
                              run_group="cmp-test")
listed = store.all_sessions()
store.close()
check("an older database gains run_group in place and keeps its rows",
      "run_group" in columns and before["task_original"] == "Explain tides"
      and before["run_group"] == "" and before["status"] == "done")
race = SessionStore(old_db)
try:
    race._add_column("run_group", "TEXT NOT NULL DEFAULT ''")   # already added above
    raced = True
except sqlite3.OperationalError:
    raced = False
try:
    race._add_column("needs_default", "INTEGER NOT NULL")   # SQLite refuses this one
    other_errors_raise = False
except sqlite3.OperationalError:
    other_errors_raise = True
race.close()
check("two stores migrating the same older database at once do not collide",
      raced and other_errors_raise)
check("a session saves and returns its comparison tag; all_sessions is newest first",
      [s["session_id"] for s in listed] == [new_id, 1] and listed[0]["run_group"] == "cmp-test"
      and session_metrics(listed[0]).run_group == "cmp-test")

# --------------------------------------------------------------------------
print("Evaluation f: the comparison runner on the offline stub")
import io  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

load_dotenv(stream=io.StringIO("OPENROUTER_API_KEY=sk-or-v1-FAKEFAKE-not-a-real-key\n"))
check("no provider key reaches the suite, from the shell or from a .env file",
      not any((os.environ.get(var) or "").strip() for var, _default in PLATFORMS.values() if var)
      and os.environ.get("OPENROUTER_API_KEY") == "")
os.environ["OPENROUTER_API_KEY"] = ""     # whatever the check found, nothing below may hold a key
KNOWN = known_models(PLATFORMS, env={})
TASK = ("Write a short report on the causes of the 1929 stock market crash, "
        "with dates and figures")
db = os.path.join(tmp.name, "runs.db")
configs = [RunConfig(CORE_TEAM, STUB_MODEL), RunConfig(ORCHESTRATED_TEAM, STUB_MODEL)]
plan = plan_text(configs, KNOWN, 3)
check("the plan names each run's team and model before anything starts",
      "**Run A:** the core pair, every agent on **Offline stub" in plan
      and "**Run B:** the core pair plus any specialists the orchestrator proposes" in plan
      and plan.count("free, uses no credits") == 2 and "up to 3 turns each" in plan
      and "Nothing starts until you press the button." in plan)
paid_plan = plan_text([RunConfig(CORE_TEAM, FREE), RunConfig(CORE_TEAM, GPT)], KNOWN, 6)
check("the plan says which model is free and which uses paid credits",
      "openrouter/free via openrouter** (free, uses no credits)" in paid_plan
      and "openai/gpt-6.2-sol via openrouter** (uses paid API credits)" in paid_plan)
check("a comparison tag is a small dated label",
      comparison_tag(datetime(2026, 12, 6, 9, 20, 0)) == "cmp-20261206-092000")
check("nothing is saved before the runner is called", not os.path.exists(db))
steps = []
tag, ids = run_comparison(TASK, configs, KNOWN, db, 3,
                          on_progress=lambda index, pg: steps.append((index, pg.turn)))
store = SessionStore(db)
runs = [store.get_session(i) for i in ids]
store.close()
a, b = (session_metrics(r) for r in runs)
check("the runner saves two ordinary sessions, tagged as one comparison",
      len(ids) == 2 and ids[0] != ids[1] and a.run_group == b.run_group == tag
      and tag.startswith("cmp-"))
check("both sessions ran the same task as typed, with no sharpening",
      a.task == b.task == TASK and runs[0]["specified_task"] == runs[1]["specified_task"] == "")
check("run A is the core pair and run B the orchestrator's team, every agent on the model",
      [n for n, _m in a.team] == [OWNER, EXPERT] and a.shape == "Core pair"
      and [n for n, _m in b.team][:2] == [OWNER, EXPERT] and b.has_specialist
      and [n for n, _m in b.team][2:] == ["Fact Checker", "Writing Critic"]
      and b.shape == "Core pair + 2 specialists"
      and a.models == b.models == [STUB_MODEL], str(b.team))
check("each run went to its end through the session engine",
      a.outcome == b.outcome == "turn_limit" and (a.turns, a.max_turns) == (3, 3)
      and (b.turns, b.max_turns) == (3, 3)
      and a.messages_per_agent == {OWNER: 3, EXPERT: 3}
      and b.messages_per_agent["Fact Checker"] == 3 and b.verifier_messages == 3,
      f"A {a.outcome} {a.messages_per_agent}; B {b.outcome} {b.messages_per_agent}")
check("the runs are back to back: A finishes before B starts",
      [i for i, _turn in steps] == [0, 0, 0, 1, 1, 1], str(steps))
check("the orchestrator's reasons are kept in run B's transcript, and no Narrator ran",
      any(who == "System" and text.startswith("Orchestrator proposed this team.")
          for who, text in runs[1]["messages"])
      and not any(who == "Narrator" and "summing" in text for r in runs
                  for who, text in r["messages"]))
reopened = Playground.reopen(ids[1], db)
check("a comparison session reopens like any other saved session",
      [s.name for s in reopened.team] == [n for n, _m in b.team] and reopened.max_turns == 3)
simple_id = run_configuration("Say hello in French", RunConfig(ORCHESTRATED_TEAM, STUB_MODEL),
                              KNOWN, db, 2, "cmp-simple")
store = SessionStore(db)
simple = store.get_session(simple_id)
store.close()
check("the orchestrator's team for a simple task is the core pair, and the session says why",
      session_metrics(simple).shape == "Core pair"
      and any(text.startswith("Orchestrator kept the core team.")
              for who, text in simple["messages"] if who == "System"))

# --------------------------------------------------------------------------
print("Evaluation g: a failing run is recorded and the other still completes")
count_before = len(SessionStore(db).all_sessions())
tag2, ids2 = run_comparison(TASK, [RunConfig(CORE_TEAM, GPT), RunConfig(CORE_TEAM, STUB_MODEL)],
                            KNOWN, db, 2)
store = SessionStore(db)
bad, good = (session_metrics(store.get_session(i)) for i in ids2)
store.close()
check("a run that cannot start (no API key) is saved with its failure as the outcome",
      bad.outcome == "error" and "OPENROUTER_API_KEY" in bad.outcome_detail
      and bad.models == [GPT] and bad.shape == "Core pair" and bad.run_group == tag2,
      bad.outcome_detail)
check("the other run still completes", good.outcome == "turn_limit" and good.turns == 2
      and good.run_group == tag2)
real_run_turns = Playground.run_turns


def failing_run_turns(self, n):
    if self.turn >= 1:
        raise RuntimeError("Error code: 402 - This request requires more credits")
    return real_run_turns(self, n)


Playground.run_turns = failing_run_turns
try:
    mid_id = run_configuration(TASK, RunConfig(CORE_TEAM, STUB_MODEL), KNOWN, db, 3, "cmp-mid")
finally:
    Playground.run_turns = real_run_turns
store = SessionStore(db)
mid_row = store.get_session(mid_id)
store.close()
mid = session_metrics(mid_row)
check("a run that fails part-way keeps what was said and ends in error",
      mid.outcome == "error" and mid_row["status"] == "error" and mid.turns == 1
      and mid.messages_per_agent == {OWNER: 1, EXPERT: 1}
      and "402" in mid.outcome_detail, mid.outcome_detail)
check("the failure note is red in the session chat",
      is_error_text(playground.to_chat_messages(mid_row["messages"], EXPERT)[-1]["content"]))
for bad_args, why in (((" ", configs, KNOWN, db, 3), "empty task"),
                      ((TASK, configs, KNOWN, db, "0"), "bad turn limit")):
    try:
        run_comparison(*bad_args)
        refused = False
    except ValueError:
        refused = True
    check(f"an {why} is refused before anything runs" if why[0] in "aeiou"
          else f"a {why} is refused before anything runs", refused)
unknown_id = run_configuration(TASK, RunConfig(CORE_TEAM, "openrouter:no/such-model"),
                               KNOWN, db, 2, "cmp-unknown")
store = SessionStore(db)
unknown = session_metrics(store.get_session(unknown_id))
total = len(store.all_sessions())
store.close()
check("an unknown model is a recorded failure, not a crash",
      unknown.outcome == "error" and "not one this app knows" in unknown.outcome_detail)
check("refused comparisons saved nothing", total == count_before + 4, f"{total} sessions")

# --------------------------------------------------------------------------
print("Evaluation h: the Evaluation tab")
os.environ["PLAYGROUND_DB"] = db
ui = playground.build_ui(default_stub=True)
fns = {}
for f in ui.fns.values() if isinstance(ui.fns, dict) else ui.fns:
    fns.setdefault(getattr(f, "api_name", None) or f.name, f.fn)
blocks = list(ui.blocks.values())
tabs = [b.label for b in blocks if type(b).__name__ in ("Tab", "TabItem")]
check("the Evaluation view is a tab beside the Playground, which stays first",
      tabs == ["Playground", "Evaluation"], str(tabs))


def tab_of(block):
    parent = getattr(block, "parent", None)
    while parent is not None:
        if type(parent).__name__ in ("Tab", "TabItem"):
            return parent.label
        parent = getattr(parent, "parent", None)
    return None


labelled = {str(getattr(b, "label", "") or getattr(b, "value", "")): b for b in blocks}
check("the setup and session screens are untouched on the Playground tab",
      tab_of(labelled["What should the agents work on?"]) == "Playground"
      and tab_of(labelled["Start"]) == "Playground"
      and tab_of(labelled["Run both and compare"]) == "Evaluation"
      and tab_of(labelled["Session A"]) == "Evaluation")
check("both runs default to a model that costs nothing, and to different teams",
      labelled["Run A: model for every agent"].value == STUB_MODEL
      and labelled["Run B: model for every agent"].value == STUB_MODEL
      and labelled["Run A: team"].value == CORE_TEAM
      and labelled["Run B: team"].value == ORCHESTRATED_TEAM)
hosted = playground.build_ui(default_platform="openai", default_model="gpt-4.1-mini-2025-04-14")
hosted_models = [b.value for b in hosted.blocks.values()
                 if str(getattr(b, "label", "")).endswith("model for every agent")]
check("with a paid default model the runner still defaults to the free one",
      hosted_models == [FREE, FREE], str(hosted_models))
check("the models to be used are shown before anything starts",
      any(type(b).__name__ == "Markdown" and "**Run A:**" in str(b.value)
          and "Nothing starts until you press the button." in str(b.value) for b in blocks))
out = fns["evaluation"](None, None)
table_html, model_html, shape_html, a_update, b_update, note, cmp_html = out
check("the dashboard loads the saved sessions, newest first, with the aggregates",
      table_html.count("<tr>") == total + 1
      and table_html.index(f"#{unknown_id}<") < table_html.index(f"#{ids[0]}<")
      and "Offline stub" not in model_html and "offline stub" in model_html
      and "Core pair + 2 specialists" in shape_html
      and is_error_text(table_html) and len(a_update["choices"]) == total,
      str([table_html.count("<tr>"), total, table_html.find(f"#{unknown_id}<"),
           table_html.find(f"#{ids[0]}<"), "offline stub" in model_html,
           "Core pair + 1 specialist" in shape_html, is_error_text(table_html),
           len(a_update["choices"])]))
check("with nothing selected the comparison asks for two sessions",
      "Pick two saved sessions" in note and cmp_html == "")
note2, cmp2 = fns["compare_sessions"](ids[0], ids[1])
check("selecting two sessions shows them side by side",
      f"Session #{ids[0]}" in cmp2 and f"Session #{ids[1]}" in cmp2
      and "Core pair + 2 specialists (4 agents)" in cmp2 and tag in note2, note2)
note3, _cmp3 = fns["compare_sessions"](ids[0], simple_id)
check("two sessions on different tasks are flagged as not on equal footing",
      "ran different tasks" in note3)
check("the plan follows the choices, and a bad turn limit is shown in red",
      "uses paid API credits" in fns["on_plan"](CORE_TEAM, STUB_MODEL, CORE_TEAM, GPT, "4")
      and is_error_text(fns["on_plan"](CORE_TEAM, STUB_MODEL, CORE_TEAM, STUB_MODEL, "zero")))
import gradio as gr  # noqa: E402

try:
    list(fns["compare_run"]("", CORE_TEAM, STUB_MODEL, CORE_TEAM, STUB_MODEL, "2"))
    empty_refused = False
except gr.Error:
    empty_refused = True
check("the run control refuses an empty task", empty_refused)
ran = list(fns["compare_run"](TASK, CORE_TEAM, STUB_MODEL, CORE_TEAM, GPT, "2"))
final = ran[-1]
store = SessionStore(db)
latest = store.all_sessions(2)
store.close()
check("pressing the run control runs both and saves two more sessions",
      len(SessionStore(db).all_sessions()) == total + 2 and len(ran) == 3
      and "Run A of the comparison is running" in ran[0][0]
      and "Run B of the comparison is running" in ran[1][0]
      and "activity-working" in ran[0][0])
check("the result names each run's outcome, with the failed one in red",
      "**Run A:** Stopped at the turn limit after 2 of 2 turns" in final[0]
      and is_error_text(final[0]) and "Run B ended in error" in final[0]
      and "OPENROUTER_API_KEY" in final[0], final[0])
check("the two new sessions are selected and compared",
      final[4]["value"] == latest[1]["session_id"] and final[5]["value"] == latest[0]["session_id"]
      and "Ended in error" in final[7] and is_error_text(final[7]))

# --------------------------------------------------------------------------
print("Evaluation i: a run that ends because an agent stopped is saved and listed")
import types  # noqa: E402

stop_team = [dict(name=OWNER, role=LEAD_ROLE, model=STUB_MODEL),
             dict(name=EXPERT, role=WORKER_ROLE, model=STUB_MODEL),
             dict(name="Mars Fact Checker", role=CHECKER_ROLE, model=STUB_MODEL)]
pg = list(fns["start"](Playground(), "Write a short brief on Mars", stop_team,
                       False, True, "6", False))[-1][0]
pg.run_turns(1)
fns["pause"](pg)
fns["resume"](pg)
# From here on the third agent returns no message, the way a model that ran out
# of output tokens does: the engine reports the reason ['length'], which the
# app words plainly.
pg.session.agents["Mars Fact Checker"].step = lambda prompt: types.SimpleNamespace(
    terminated=False, msgs=[], info={"termination_reasons": ["length"]})
list(fns["runall"](pg))
LENGTH_STOP = playground.stop_reason(["length"])
check("the run ended on the agent's stop, with no completion token",
      pg.terminated == "Mars Fact Checker stopped: " + LENGTH_STOP and not pg.done
      and pg.busy == "", pg.terminated)
store = SessionStore(db)
stopped_row = store.get_session(pg.session_id)
listed_ids = [r["session_id"] for r in store.list_sessions(500)]
all_ids = [r["session_id"] for r in store.all_sessions(500)]
store.close()
check("the session is saved with the status 'stopped' and its transcript intact",
      stopped_row is not None and stopped_row["status"] == "stopped"
      and stopped_row["messages"] == pg.transcript
      and ("System", "Mars Fact Checker stopped: " + LENGTH_STOP) in stopped_row["messages"]
      and [who for who, _t in stopped_row["messages"]].count(EXPERT) == 2,
      f"{len(stopped_row['messages'])} messages")
check("the store's listings return it", pg.session_id in listed_ids
      and pg.session_id in all_ids and all_ids[0] == pg.session_id)
stopped = session_metrics(stopped_row)
check("evaluation classifies it as stopped for another reason, with the reason",
      stopped.outcome == "stopped" and stopped.outcome_label == "Stopped for another reason"
      and stopped.outcome_detail == "Mars Fact Checker stopped: " + LENGTH_STOP
      and not stopped.completed)
check("the turn the agent stopped in is not counted as a completed turn",
      stopped.turns == 1 and stopped.messages_per_agent
      == {OWNER: 2, EXPERT: 2, "Mars Fact Checker": 1})
sidebar = fns["saved_list"]()["choices"]
table_now = fns["evaluation"](None, None)[0]
check("it shows in the sidebar list and in the Evaluation table with that outcome",
      any(value == pg.session_id and label.endswith("stopped") for label, value in sidebar)
      and f"<td>#{pg.session_id}</td>" in table_now
      and "Stopped for another reason" in table_now)
check("the sidebar says when this server started, since a restart clears a hosted store",
      any(type(b).__name__ == "Markdown"
          and f"This server started at {playground.SERVER_STARTED}" in str(b.value)
          for b in blocks) and playground.SERVER_STARTED.count("UTC on") == 1)
check("the aggregates count it",
      {a.group: a for a in aggregate(all_metrics([stopped_row]), "shape")}[
          "Core pair + 1 specialist"].sessions == 1)

# --------------------------------------------------------------------------
print("Stress-test fixes: the done marker in outcomes, and unique comparison tags")
from evaluation import outcome_of  # noqa: E402

mention = [("Task Owner", "I will say CAMEL_TASK_DONE once you have delivered. Please begin."),
           ("Task Owner", "Tell me when you are finished and I will say CAMEL_TASK_DONE."),
           ("Expert Assistant", "Working on it.")]
check("a lead that only mentions the done word is not counted as 'Declared done'",
      outcome_of("in_progress", mention, "Task Owner")[0] == "unfinished")
check("a closing done marker still is, whatever the saved status says",
      outcome_of("in_progress", mention + [("Task Owner", "Thanks. CAMEL_TASK_DONE")],
                 "Task Owner")[0] == "done"
      and outcome_of("done", mention, "Task Owner")[0] == "done")
same_second = datetime(2026, 12, 7, 10, 0, 0)
tags = [comparison_tag(same_second) for _ in range(4)]
check("comparisons started within the same second get different tags",
      len(set(tags)) == 4 and tags[0] == "cmp-20261207-100000"
      and tags[1] == "cmp-20261207-100000-2", str(tags))
back_to_back = [run_comparison("Say hello", [RunConfig(CORE_TEAM, STUB_MODEL)] * 2, KNOWN, db, 1)[0]
                for _ in range(3)]
check("the page says how many sessions the dashboard and the sidebar list cover",
      any("newest 200 saved sessions" in str(getattr(b, "value", "")) for b in blocks)
      and any("50 most recently updated" in str(getattr(b, "value", "")) for b in blocks))
check("three comparisons run back to back are saved under three tags",
      len(set(back_to_back)) == 3, str(back_to_back))

# --------------------------------------------------------------------------
print()
if FAILURES:
    print(f"RESULT: {len(FAILURES)} check(s) failed: {FAILURES}")
    sys.exit(1)
print("RESULT: all checks passed")
