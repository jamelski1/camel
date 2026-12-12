"""The live activity indicator for the CAMEL Playground (SENG 691 Phase 3).

The session screen used to show a static line, "Working: ...", set when a
call started and never corrected: after a run stopped, or while a call
stalled, the page could go on claiming work that was no longer happening.
This module replaces it with an indicator that is driven by the run's real
state. It holds everything that can be decided without Gradio, so the
mapping can be unit tested on plain values:

  * `run_state` maps the run's real flags (an activity in flight, a failed
    step, done, stopped, paused) to exactly one state. An activity in flight
    is the only thing that reads as working; every end of a run has its own
    state, so the indicator never keeps saying it is working.
  * `describe` turns a state into what the indicator says, naming the
    activity concretely (which agent is replying, the Narrator summing up,
    the orchestrator proposing a team, a model check running).
  * `verb_at` and `format_elapsed`: while an activity is in flight a playful
    verb cycles every few seconds beside it and a mm:ss timer counts the
    seconds of the current activity. Both restart when the activity changes.
    A long call is not hidden: the timer keeps counting, and after
    STALL_SECONDS the wording says it is still waiting on the model.
  * `indicator_html` renders the indicator. The server states the truth each
    time it renders (the state, the activity, the seconds so far); the small
    page script `INDICATOR_JS` only moves the timer and the verb between
    renders, and says so if the server stops answering.

Nothing here retries or times out a model call; making the state visible is
this module's whole job.
"""

from __future__ import annotations

import json
from html import escape

# The verbs that cycle while an activity is in flight, in order.
VERBS = (
    "Working", "Thinking", "Germinating", "Contemplating", "Pondering",
    "Percolating", "Mulling", "Simmering", "Noodling", "Ruminating",
    "Cogitating", "Brewing", "Marinating", "Puzzling", "Deliberating",
    "Untangling",
)
VERB_SECONDS = 3      # how long each verb shows
STALL_SECONDS = 90    # a generous wait, after which the wording says so
TICK_SECONDS = 3      # how often the page asks the server for the real state
SILENT_SECONDS = 30   # with no word from the server this long, say so

# The states, in the order `run_state` checks them.
WORKING, FAILED, DONE, STOPPED, PAUSED, IDLE, NONE = (
    "working", "failed", "done", "stopped", "paused", "idle", "none")
STATES = (WORKING, FAILED, DONE, STOPPED, PAUSED, IDLE, NONE)
STALL_NOTE = "Still waiting on the model."
TURN_LIMIT = "Turn limit reached"

# Concrete activities that are not an agent's move, worded in one place.
SETTING_UP = "Setting up: checking the models and sharpening the task"
NARRATOR = "The Narrator is summing up"
SUGGESTING = "Thinking of suggested next moves"
ORCHESTRATOR = "The orchestrator is reading the task and proposing a team"
MODEL_CHECK = "Checking the team and its models"
WRITING_CHECKS = "Writing this run's correctness checks from the task"
CHECKING = "Checking the deliverable against the run's correctness checks"


def agent_replying(name: str, turn: int) -> str:
    """The activity while one agent's model call is in flight."""
    return f"{name} is replying (turn {turn})"


def comparison_run(letter: str, team: str, model: str) -> str:
    """The activity while one run of a comparison is in flight."""
    return f"Run {letter} of the comparison is running: {team}, every agent on {model}"


def format_elapsed(seconds) -> str:
    """Seconds as mm:ss. Minutes keep counting past an hour (75:03)."""
    total = max(0, int(seconds or 0))
    return f"{total // 60:02d}:{total % 60:02d}"


def verb_offset(activity: str) -> int:
    """Where in VERBS an activity starts, so each new activity restarts the
    cycle at its own place instead of always at the first verb."""
    return sum(ord(ch) for ch in activity or "") % len(VERBS)


def verb_at(elapsed, activity: str = "") -> str:
    """The verb showing `elapsed` seconds into an activity."""
    step = max(0, int(elapsed or 0)) // VERB_SECONDS
    return VERBS[(verb_offset(activity) + step) % len(VERBS)]


def run_state(*, busy: str = "", has_session: bool = False, done: bool = False,
              terminated: str = "", paused: bool = False, failure: str = "") -> str:
    """The one state the indicator shows, from the run's real flags.

    An activity in flight (`busy`) is working, whatever else is true: a call
    really is running (the Narrator summing up after a run has stopped, say).
    Otherwise the state is how the run stands: a failed last step, done,
    stopped, paused, or idle. No session and nothing in flight is NONE."""
    if (busy or "").strip():
        return WORKING
    if not has_session:
        return NONE
    if (failure or "").strip():
        return FAILED
    if done:
        return DONE
    if (terminated or "").strip():
        return STOPPED
    if paused:
        return PAUSED
    return IDLE


def describe(state: str, *, busy: str = "", elapsed=0, turn: int = 0,
             terminated: str = "", paused: bool = False, done: bool = False,
             failure: str = "") -> dict:
    """What the indicator says in `state`: a headline, a detail line, and
    (for WORKING) the verb and the timer. Plain text; the renderer escapes."""
    if state == WORKING:
        activity = (busy or "").strip().rstrip(".")
        notes = []
        if elapsed >= STALL_SECONDS:
            notes.append(STALL_NOTE)
        # The run itself may already have ended or be about to hold; say so
        # beside the activity that is still in flight.
        if done:
            notes.append("The run itself is done.")
        elif (terminated or "").strip():
            notes.append("The run itself has stopped.")
        elif paused:
            notes.append("Pause requested: the run will hold when this step ends.")
        return dict(headline=verb_at(elapsed, activity), detail=activity,
                    timer=format_elapsed(elapsed), note=" ".join(notes))
    if state == FAILED:
        return dict(headline="Failed", detail=f"The last step failed: {failure.strip()}",
                    note="Nothing is running now.")
    if state == DONE:
        return dict(headline="Done", detail="The task was declared complete.",
                    note="Nothing is running.")
    if state == STOPPED:
        reason = terminated.strip().rstrip(".")
        detail = ("The run stopped at its turn limit." if reason.startswith(TURN_LIMIT)
                  else f"The run stopped: {reason}.")
        return dict(headline="Stopped", detail=detail, note="Nothing is running.")
    if state == PAUSED:
        return dict(headline="Paused",
                    detail=f"Paused by you after turn {turn}. Press Resume to continue.",
                    note="Nothing is running; the timer is stopped.")
    if state == IDLE:
        return dict(headline="Idle", detail="Waiting for you. Nothing is running.",
                    note="")
    return dict(headline="", detail="", note="")


def indicator_html(*, busy: str = "", elapsed=0, has_session: bool = False,
                   done: bool = False, terminated: str = "", paused: bool = False,
                   failure: str = "", turn: int = 0, live: bool = False,
                   error_color: str = "#dc2626", error_class: str = "pg-error") -> str:
    """The indicator as one line of HTML. For WORKING it carries the seconds
    so far (the timer text) and the activity's place in the verb cycle (a
    class); the page script counts on from there. Every other state is plain
    text. State is carried in class names, not data attributes, because the
    page's Markdown sanitizer removes data attributes.

    `live` marks an indicator the page re-reads from the server every few
    seconds (the session screen's). Only those can report a silent server;
    a one-off indicator (the orchestrator, a model check, a comparison run)
    is replaced by its handler's result when the call returns."""
    state = run_state(busy=busy, has_session=has_session, done=done,
                      terminated=terminated, paused=paused, failure=failure)
    if state == NONE:
        return ""
    said = describe(state, busy=busy, elapsed=elapsed, turn=turn, terminated=terminated,
                    paused=paused, done=done, failure=failure)
    note = f' <span class="activity-note">{escape(said["note"])}</span>' if said["note"] else ""
    if state == WORKING:
        return (
            f'<div class="activity activity-working{" activity-live" if live else ""} '
            f'activity-offset-{verb_offset(said["detail"])}">'
            f'<b><span class="activity-verb">{escape(said["headline"])}</span>…</b> '
            f'<span class="activity-what">{escape(said["detail"])}</span> · '
            f'<span class="activity-timer">{said["timer"]}</span>{note}</div>')
    body = f'<b>{escape(said["headline"])}:</b> {escape(said["detail"])}{note}'
    if state == FAILED:
        body = f'<span class="{error_class}" style="color:{error_color}">{body}</span>'
    return f'<div class="activity activity-{state}">{body}</div>'


# The page script. Four times a second it finds every working indicator on the
# page and moves its timer and verb on from the seconds the server last stated
# (so a freshly drawn indicator never shows a stale second for long).
# It never decides the state: only the server's next render can change it.
# If no render has arrived for SILENT_SECONDS, it stops showing a verb and
# says the server has gone quiet, since it can no longer vouch for "working".
INDICATOR_JS = """
() => {
    if (window.__activityTick) { return; }
    const VERBS = %(verbs)s;
    const VERB_SECONDS = %(verb_seconds)d, STALL = %(stall)d, SILENT = %(silent)d;
    const STALL_NOTE = %(stall_note)s;
    const mmss = (s) => {
        s = Math.max(0, Math.floor(s));
        return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s %% 60).padStart(2, "0");
    };
    // One clock per activity, so the server's refreshes of the same activity
    // (whole seconds, every few seconds) do not make the timer jump or stall.
    const clocks = new Map();
    window.__activityTick = setInterval(() => {
        document.querySelectorAll(".activity.activity-working").forEach((el) => {
            const verb = el.querySelector(".activity-verb");
            const timer = el.querySelector(".activity-timer");
            if (!verb || !timer) { return; }
            if (!el.dataset.seen) {
                // First sight of this render: note when it arrived, the
                // seconds the server stated, and the activity's verb offset.
                const stated = timer.textContent.split(":").map(Number);
                const offset = /activity-offset-(\\d+)/.exec(el.className);
                const now = performance.now();
                const seconds = (stated[0] || 0) * 60 + (stated[1] || 0);
                const what = el.querySelector(".activity-what");
                const key = what ? what.textContent : "";
                const known = clocks.get(key);
                // Keep the running clock if the server agrees with it to
                // within a few seconds; otherwise start from what it stated.
                if (!known || Math.abs((now - known) / 1000 - seconds) > 4) {
                    clocks.clear();
                    clocks.set(key, now - seconds * 1000);
                }
                el.dataset.seen = String(now);
                el.dataset.key = key;
                el.dataset.offset = offset ? offset[1] : "0";
            }
            const since = (performance.now() - Number(el.dataset.seen)) / 1000;
            const elapsed = (performance.now() - clocks.get(el.dataset.key)) / 1000;
            timer.textContent = mmss(elapsed);
            if (el.classList.contains("activity-live") && since > SILENT) {
                verb.textContent = "No word from the server for " + mmss(since)
                    + " (the page may have lost its connection; reload to check). Last known";
                return;
            }
            const step = Math.floor(elapsed / VERB_SECONDS);
            verb.textContent = VERBS[(Number(el.dataset.offset || 0) + step) %% VERBS.length];
            if (elapsed >= STALL && !el.querySelector(".activity-note")) {
                const note = document.createElement("span");
                note.className = "activity-note";
                note.textContent = " " + STALL_NOTE;
                el.appendChild(note);
            }
        });
    }, 250);
}
""" % dict(verbs=json.dumps(list(VERBS)), verb_seconds=VERB_SECONDS, stall=STALL_SECONDS,
           silent=SILENT_SECONDS, stall_note=json.dumps(STALL_NOTE))
