"""Session evaluation and model comparison for the CAMEL Playground
(SENG 691 Phase 3, Feature 2).

The dashboard is an evaluation instrument: its job is to put the same task,
run under different configurations, side by side on equal footing (the core
pair alone against the orchestrator's team; a free model against a larger
one). This module holds everything that can be worked out without Gradio or
CAMEL, so it can be unit tested on plain dictionaries:

  * `session_metrics` turns one saved session (the dictionary
    session_store.get_session returns) into a `SessionMetrics`: the outcome,
    turns completed against the limit, messages per agent, the team's shape
    and models, what a verification specialist contributed, and the
    transcript's size in words.
  * `aggregate` groups sessions by model or by team shape and counts
    sessions, completions, and the average turns of the completed ones.
  * `session_table`, `aggregate_table`, and `comparison_table` assemble the
    dashboard's three displays as headers and rows; `html_table` renders
    them, with a failure shown in the app's red error style.
  * `RunConfig`, `plan_text`, and `comparison_tag` describe a comparison run
    before it starts. The run itself needs the session engine, so it lives
    in playground.py (`run_configuration`, `run_comparison`).

Every number here is read or counted from what the store saves: the task, the
transcript, the team configuration, the turn count and limit, and the status.
Nothing is estimated. The metrics describe what a session did; they are not a
score of how good its result is. Things the saved data cannot support are
left out on purpose: tokens and cost (the store keeps no usage figures, so
words are offered as a rough proxy), response time (messages carry no
timestamps), and any judgement of the answer's quality or correctness.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from html import escape

from correctness import results_from_json, score_text
from model_config import STUB_MODEL, error_text
from team_config import declares_done

# ----- outcomes ---------------------------------------------------------------
# What happened to a session, from its saved status and transcript. The first
# four are the outcomes the dashboard is built around. The last two exist
# because the data has them: an agent can end a run itself, and a session can
# simply be left where it was.
OUTCOMES = {
    "done": "Declared done",
    "turn_limit": "Stopped at the turn limit",
    "user": "Stopped by the user",
    "error": "Ended in error",
    "stopped": "Stopped for another reason",
    "unfinished": "Not finished",
}
# The System notes the engine writes, which the outcome is read from.
TURN_LIMIT_NOTE = "Turn limit reached"
PAUSED_NOTE = "Run paused by the human supervisor."
RESUMED_NOTE = "Run resumed by the human supervisor."
FAILED_NOTE = "Run failed:"
# Speakers in a transcript that are not agents of the team.
NOT_AGENTS = ("System", "Narrator", "Human")
# How a verification specialist is recognised in a saved team: an agent after
# the core pair whose name or role says it checks or verifies facts.
VERIFIER = re.compile(r"fact[\s-]*check|verif", re.IGNORECASE)
# The team sizes the shapes are named from.
CORE_SIZE = 2


def _get(agent, key: str) -> str:
    value = agent.get(key, "") if isinstance(agent, dict) else getattr(agent, key, "")
    return str(value or "")


def words(text: str) -> int:
    return len((text or "").split())


def model_label(key: str) -> str:
    """A model key as a person reads it: 'provider:model' -> 'model via provider'."""
    if not key:
        return "unknown model"
    if key == STUB_MODEL:
        return "offline stub"
    platform, _, name = key.partition(":")
    return f"{name} via {platform}" if name else platform


def saved_team(data: dict) -> list:
    """The session's team as [(name, role, model key)], in run order. A row
    saved before Phase 3 has no team configuration; it ran the classic pair
    its role and model columns describe."""
    team = [(_get(a, "name"), _get(a, "role"), _get(a, "model"))
            for a in (data.get("team") or [])]
    if team:
        return team
    platform, name = data.get("platform") or "", data.get("model_name") or ""
    key = STUB_MODEL if platform == "stub" else (f"{platform}:{name}" if platform else "")
    return [(role, "", key)
            for role in (data.get("user_role") or "", data.get("assistant_role") or "") if role]


def team_shape(size: int) -> str:
    """The team's shape as a label: the core pair, or the pair plus extras."""
    if size < CORE_SIZE:
        return "Single agent" if size == 1 else "No team saved"
    extra = size - CORE_SIZE
    if not extra:
        return "Core pair"
    return f"Core pair + {extra} specialist{'s' if extra != 1 else ''}"


def outcome_of(status: str, messages: list, lead: str = "") -> tuple[str, str]:
    """(outcome key, detail). The saved status decides first; the transcript
    settles what the status alone cannot say (which kind of stop, and a
    completion token the lead wrote)."""
    system = [text for who, text in messages if who == "System"]
    if status == "error":
        failed = [t for t in system if t.startswith(FAILED_NOTE)]
        return "error", (failed[-1][len(FAILED_NOTE):].strip() if failed else "")
    declared = any(declares_done(text) for who, text in messages
                   if who == lead or (not lead and who not in NOT_AGENTS))
    if status == "done" or declared:
        return "done", ""
    if any(t.startswith(TURN_LIMIT_NOTE) for t in system):
        return "turn_limit", ""
    if status == "stopped":
        return "stopped", (system[-1] if system else "")
    pauses = [t for t in system if t in (PAUSED_NOTE, RESUMED_NOTE)]
    if pauses and pauses[-1] == PAUSED_NOTE:
        return "user", "paused and not resumed"
    return "unfinished", ""


@dataclass
class SessionMetrics:
    """What one saved session did. Every field is read or counted from the
    saved row and its transcript."""
    session_id: int
    created_at: str
    task: str
    status: str
    outcome: str                 # a key of OUTCOMES
    outcome_detail: str          # the failure text, or why it stopped
    turns: int                   # turns completed, as saved
    max_turns: int
    team: list                   # [(name, model key)], in run order
    shape: str                   # team_shape(len(team))
    has_specialist: bool         # any agent beyond the core pair
    models: list                 # distinct model keys, in run order
    messages_per_agent: dict     # agent name -> messages in the transcript
    human_messages: int          # instructions and notes from the person
    verifiers: list              # names of verification specialists present
    verifier_messages: int       # messages they contributed
    transcript_words: int        # every saved message, a rough cost proxy
    agent_words: int             # the agents' own messages only
    run_group: str = ""          # the comparison this session belongs to
    correctness: str = ""        # "7/8" checks passed; '' when never checked
    task_as_run: str = field(default="", repr=False)

    @property
    def completed(self) -> bool:
        return self.outcome == "done"

    @property
    def outcome_label(self) -> str:
        return OUTCOMES[self.outcome]

    @property
    def task_opening(self) -> str:
        """The task's opening words, enough to recognise a row by."""
        parts = self.task.split()
        return " ".join(parts[:8]) + (" …" if len(parts) > 8 else "")

    @property
    def date(self) -> str:
        return (self.created_at or "")[:16].replace("T", " ")

    @property
    def model_group(self) -> str:
        """The label sessions are grouped under per model. A team on more
        than one model is its own group, so it is never counted for either."""
        if not self.models:
            return "unknown model"
        if len(self.models) == 1:
            return model_label(self.models[0])
        return "Mixed: " + " + ".join(model_label(m) for m in self.models)

    @property
    def label(self) -> str:
        """One line that identifies the session in a list."""
        return f"#{self.session_id} · {self.date} · {self.task_opening} · {self.outcome_label}"


def session_metrics(data: dict) -> SessionMetrics:
    """Compute one session's metrics from the dictionary the store returns."""
    team = saved_team(data)
    names = [name for name, _role, _model in team]
    messages = [(who, text) for who, text in (data.get("messages") or [])]
    outcome, detail = outcome_of(data.get("status") or "", messages,
                                 names[0] if names else "")
    counts = {name: 0 for name in names}
    for who, _text in messages:
        if who in counts:
            counts[who] += 1
    verifiers = [name for name, role, _model in team[CORE_SIZE:]
                 if VERIFIER.search(name) or VERIFIER.search(role)]
    return SessionMetrics(
        session_id=int(data.get("session_id") or 0),
        created_at=str(data.get("created_at") or ""),
        task=" ".join(str(data.get("task_original") or "").split()),
        status=str(data.get("status") or ""),
        outcome=outcome, outcome_detail=detail,
        turns=int(data.get("turn") or 0),
        max_turns=int(data.get("max_turns") or 0),
        team=[(name, model) for name, _role, model in team],
        shape=team_shape(len(team)),
        has_specialist=len(team) > CORE_SIZE,
        models=list(dict.fromkeys(model for _n, _r, model in team)),
        messages_per_agent=counts,
        human_messages=sum(1 for who, _t in messages if who == "Human"),
        verifiers=verifiers,
        verifier_messages=sum(counts[name] for name in verifiers),
        transcript_words=sum(words(text) for _who, text in messages),
        agent_words=sum(words(text) for who, text in messages if who in counts),
        run_group=str(data.get("run_group") or ""),
        correctness=score_text(results_from_json(data.get("correctness_results") or "")),
        task_as_run=str(data.get("specified_task") or ""),
    )


def all_metrics(sessions: list) -> list:
    """Metrics for many saved sessions, newest first."""
    out = [session_metrics(data) for data in sessions]
    return sorted(out, key=lambda m: (m.created_at, m.session_id), reverse=True)


# ----- aggregates -------------------------------------------------------------
@dataclass
class Aggregate:
    group: str
    sessions: int
    completions: int
    avg_turns_to_completion: float | None   # None when nothing completed


def aggregate(metrics: list, by: str) -> list:
    """Group sessions `by` "model" or "shape": how many, how many were
    declared done, and the average turns of those. Largest group first."""
    if by not in ("model", "shape"):
        raise ValueError("aggregate by 'model' or 'shape'")
    groups: dict = {}
    for m in metrics:
        groups.setdefault(m.model_group if by == "model" else m.shape, []).append(m)
    out = []
    for name, members in groups.items():
        done = [m.turns for m in members if m.completed]
        out.append(Aggregate(name, len(members), len(done),
                             sum(done) / len(done) if done else None))
    return sorted(out, key=lambda a: (-a.sessions, a.group))


# ----- dashboard assembly -----------------------------------------------------
def _per_agent(m: SessionMetrics) -> str:
    return ", ".join(f"{name} {count}" for name, count in m.messages_per_agent.items()) or "none"


def _verifier(m: SessionMetrics) -> str:
    if not m.verifiers:
        return "none present"
    return f"{m.verifier_messages} (from {', '.join(m.verifiers)})"


def _models(m: SessionMetrics) -> str:
    return ", ".join(model_label(key) for key in m.models) or "unknown model"


SESSION_HEADERS = ["Session", "Date", "Task", "Outcome", "Turns / limit", "Team",
                   "Models", "Messages per agent", "Verification specialist messages",
                   "Words", "Correctness"]


def session_table(metrics: list) -> tuple[list, list]:
    """(headers, rows) for the table of saved sessions, in the order given
    (all_metrics returns newest first)."""
    rows = [[f"#{m.session_id}", m.date, m.task_opening, m.outcome_label,
             f"{m.turns} / {m.max_turns}", f"{m.shape} ({len(m.team)})", _models(m),
             _per_agent(m), _verifier(m), str(m.transcript_words), m.correctness]
            for m in metrics]
    return SESSION_HEADERS, rows


AGGREGATE_HEADERS = ["Sessions", "Declared done", "Average turns to completion"]


def aggregate_table(metrics: list, by: str) -> tuple[list, list]:
    """(headers, rows) for the per-model or per-team-shape aggregates."""
    first = "Model" if by == "model" else "Team shape"
    rows = [[a.group, str(a.sessions), str(a.completions),
             "none completed" if a.avg_turns_to_completion is None
             else f"{a.avg_turns_to_completion:.1f}"]
            for a in aggregate(metrics, by)]
    return [first] + AGGREGATE_HEADERS, rows


def _outcome_cell(m: SessionMetrics) -> str:
    return m.outcome_label + (f": {m.outcome_detail}" if m.outcome_detail else "")


def comparison_table(a: SessionMetrics, b: SessionMetrics) -> tuple[list, list]:
    """(headers, rows) putting two sessions' metrics in two columns."""
    def row(label, fn):
        return [label, fn(a), fn(b)]

    rows = [
        row("Task", lambda m: m.task),
        row("Date", lambda m: m.date),
        row("Outcome", _outcome_cell),
        row("Turns completed / limit", lambda m: f"{m.turns} / {m.max_turns}"),
        row("Team", lambda m: " → ".join(name for name, _model in m.team) or "none saved"),
        row("Team shape", lambda m: f"{m.shape} ({len(m.team)} agent"
                                    f"{'s' if len(m.team) != 1 else ''})"),
        row("Models", _models),
        row("Messages per agent", _per_agent),
        row("Verification specialist messages", _verifier),
        row("Messages from the person", lambda m: str(m.human_messages)),
        row("Transcript size (words)", lambda m: str(m.transcript_words)),
        row("Agents' own words", lambda m: str(m.agent_words)),
        row("Comparison run", lambda m: m.run_group or "not part of one"),
    ]
    return ["Metric", f"Session #{a.session_id}", f"Session #{b.session_id}"], rows


def same_task(a: SessionMetrics, b: SessionMetrics) -> bool:
    """Whether two sessions ran the same task as typed. A comparison of two
    different tasks is not on equal footing, and the dashboard says so."""
    return a.task.casefold() == b.task.casefold()


def html_table(headers: list, rows: list, red=()) -> str:
    """A plain HTML table. `red` is the set of (row, column) cells that
    report a failure; they are shown in the app's error style."""
    if not rows:
        return '<p class="eval-empty">Nothing to show yet.</p>'
    red = set(red)
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = []
    for r, cells in enumerate(rows):
        tds = []
        for c, cell in enumerate(cells):
            text = escape(str(cell))
            tds.append(f"<td>{error_text(text) if (r, c) in red else text}</td>")
        body.append(f"<tr>{''.join(tds)}</tr>")
    return (f'<div class="eval-wrap"><table class="eval-table"><thead><tr>{head}</tr>'
            f"</thead><tbody>{''.join(body)}</tbody></table></div>")


def sessions_html(metrics: list) -> str:
    """The saved-sessions table, with a failed outcome in red."""
    headers, rows = session_table(metrics)
    column = headers.index("Outcome")
    return html_table(headers, rows,
                      {(r, column) for r, m in enumerate(metrics) if m.outcome == "error"})


def comparison_html(a: SessionMetrics, b: SessionMetrics) -> str:
    """The two-session comparison, with a failed outcome in red."""
    headers, rows = comparison_table(a, b)
    row = next(i for i, cells in enumerate(rows) if cells[0] == "Outcome")
    red = {(row, c + 1) for c, m in enumerate((a, b)) if m.outcome == "error"}
    return html_table(headers, rows, red)


# ----- comparison runs --------------------------------------------------------
CORE_TEAM = "core"
ORCHESTRATED_TEAM = "orchestrator"
TEAM_CHOICES = {
    CORE_TEAM: "Core pair (Task Owner and Expert Assistant)",
    ORCHESTRATED_TEAM: "The orchestrator's team for this task",
}


@dataclass(frozen=True)
class RunConfig:
    """One side of a comparison: a team choice, and one model that every
    agent in that team runs on."""
    team: str    # CORE_TEAM or ORCHESTRATED_TEAM
    model: str   # a key from model_config.known_models()


def comparison_tag(now: datetime | None = None) -> str:
    """The tag both sessions of one comparison run are saved with. Two
    comparisons started within the same second get different tags: the
    second and later ones carry a counter (cmp-20261206-092000-2)."""
    tag = "cmp-" + (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    count = _TAGS_ISSUED[tag] = _TAGS_ISSUED.get(tag, 0) + 1
    return tag if count == 1 else f"{tag}-{count}"


_TAGS_ISSUED: dict = {}     # tag -> how many times this process has issued it


def plan_text(configs: list, known_models: dict, max_turns) -> str:
    """What a comparison run will do, shown before anything starts: each
    run's team and model, and whether that model draws on paid credits."""
    lines = []
    for letter, config in zip("AB", configs):
        choice = known_models.get(config.model)
        name = getattr(choice, "label", None) or model_label(config.model)
        if choice is None:
            cost = "not a model this app knows"
        elif getattr(choice, "larger", False) or getattr(choice, "cost", "") == "paid":
            cost = "uses paid API credits"
        elif getattr(choice, "cost", "") == "free" or getattr(choice, "stub", False):
            cost = "free, uses no credits"
        else:
            cost = "billed by its provider's own plan"
        team = ("the core pair" if config.team == CORE_TEAM else
                "the core pair plus any specialists the orchestrator proposes "
                "(its own call uses the same model)")
        lines.append(f"- **Run {letter}:** {team}, every agent on **{name}** ({cost}).")
    lines.append(f"- Both runs: the same task as typed, up to {max_turns} turns each, "
                 "one after the other. Nothing starts until you press the button.")
    return "\n".join(lines)
