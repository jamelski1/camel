"""Team configuration and the visual workflow diagram for the CAMEL Playground
(SENG 691 Phase 3, Feature 1).

Phases 1 and 2 ran a fixed pair of agents. Phase 3 lets the user define the
team on screen: any number of agents (up to MAX_AGENTS), each with a name, a
role (its system prompt), and a model, plus the session's max turns. This
module holds everything about that configuration that does not need CAMEL or
Gradio, so it can be unit tested on its own:

  * `AgentSpec` and `validate_team`: one agent's settings, and the checks a
    configuration must pass before a run starts. Each failure is a
    `TeamConfigError` whose message is written for the person at the panel
    (an empty team, an agent with no role, a model the configuration does not
    know, a max turns value that is not a positive whole number).
  * `team_to_json` / `team_from_json`: the form the configuration is saved in
    with the session (session_store.py), so a reopened session gets its team
    back.
  * `default_team`: the two-agent team the panel starts with, the same pair
    Phases 1 and 2 ran, now expressed as an ordinary configuration. Its lead
    (the Task Owner) delegates and follows up; it never answers the task.
  * `team_assignment`: how the goal (as typed, or as the sharpening step
    rewrote it) is worded in every agent's rulebook: as the team's
    assignment, with the work belonging to the role that does it.
  * `workflow_svg`: the workflow diagram, an inline SVG generated from the
    configuration itself: the user's task, one box per agent in run order,
    arrows for the flow between them, the loop back for the next turn, and
    the Narrator. Editing the team changes the diagram because the diagram is
    drawn from nothing else.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from html import escape

MAX_AGENTS = 6          # the panel has this many rows; the engine enforces it too
MAX_TURNS_CEILING = 100  # a typo like 1200 should not start a 1,200-turn run
DONE_TOKEN = "CAMEL_TASK_DONE"


def declares_done(text) -> bool:
    """Whether a lead's message declares the task done: the done token
    closes the message as a statement of its own (the whole message, or
    after the end of a sentence or clause; trailing punctuation and Markdown
    marks aside), or stands alone on a line. A message that only uses the
    token inside a sentence ("I will reply CAMEL_TASK_DONE once you deliver",
    "then I will say CAMEL_TASK_DONE.") does not.

    Two forms models also write count as the marker: the token in angle
    brackets (<CAMEL_TASK_DONE>, CAMEL's own spelling of it), and the token
    opening a line as a sentence of its own with a closing remark after it
    ("CAMEL_TASK_DONE. Thank you!", "CAMEL_TASK_DONE - the task is complete")."""
    trim = " \t\r\n.!*_`\"')]>"
    opening = " \t*_`\"'([#>-<"
    text = text if isinstance(text, str) else ""
    for line in text.splitlines():
        if line.strip(trim + opening) == DONE_TOKEN:
            return True
        start = line.lstrip(opening)
        if start.startswith(DONE_TOKEN):
            rest = start[len(DONE_TOKEN):].lstrip("*_`\"')]>")
            after = rest.lstrip()
            if ((rest[:1] in (".", "!") and not rest.lstrip(".!")[:1].strip())
                    or after[:1] in ("\u2013", "\u2014")
                    or (after[:1] == "-" and not after[1:2].strip())):
                return True
    closing = text.rstrip(trim)
    if not closing.endswith(DONE_TOKEN):
        return False
    before = closing[:-len(DONE_TOKEN)].rstrip(" \t*_`\"'(<")
    return not before or before[-1] in ".!?:;,-\u2013\u2014)]\n"

# Speaker labels the transcript already uses for non-agents.
RESERVED_NAMES = ("human", "system", "narrator", "human supervisor", "you")

# The default lead delegates. A live test showed the earlier, shorter wording
# ("never do the work yourself") was not enough: the lead answered the task in
# its first message. The duty is now spelled out move by move.
LEAD_ROLE = (
    "You are the task owner: you want the task done, and you delegate it. "
    "You do not do it. Your first message is the handoff, not an attempt: pass "
    "the task to the next agent in plain words, with any constraints that "
    "matter (length, audience, format). On every later move, follow up on what "
    "was delivered: give one clear instruction for the next piece or for one "
    "specific correction. You must not answer the task yourself: never write "
    "the explanation, the content, or the solution, not even a draft or an "
    f"example. Declare {DONE_TOKEN} only after the expert has delivered a "
    "result that completes the task. If any revision was made along the way, "
    f"your last instruction before declaring {DONE_TOKEN} asks the expert for "
    "the complete final version in a single message, and you declare it only "
    "once that full version is in the conversation."
)
WORKER_ROLE = (
    "You are the expert who does the work. Carry out the latest instruction "
    "you were given with a specific, concrete result, then stop and wait for "
    "the next instruction. When you revise something you produced earlier, "
    "return the complete revised version in full: never just the part that "
    "changed, and never a description of the change."
)


class TeamConfigError(ValueError):
    """A team configuration problem, worded for the person at the panel."""


@dataclass(frozen=True)
class AgentSpec:
    name: str
    role: str
    model: str   # a key from model_config.known_models()


def _field(agent, key: str) -> str:
    value = agent.get(key, "") if isinstance(agent, dict) else getattr(agent, key, "")
    return str(value if value is not None else "").strip()


def parse_max_turns(value) -> int:
    """The session's max turns as a positive whole number, or TeamConfigError."""
    shown = str(value if value is not None else "").strip()
    if shown:
        problem = TeamConfigError(
            f"Max turns must be a positive whole number (1 to {MAX_TURNS_CEILING}); "
            f"got '{shown}'.")
    else:
        problem = TeamConfigError(
            f"Max turns is empty. Enter a positive whole number (1 to {MAX_TURNS_CEILING}).")
    if value is None or isinstance(value, bool):
        raise problem
    try:
        number = float(str(value).strip())
    except ValueError:
        raise problem from None
    if number != number or number in (float("inf"), float("-inf")):
        raise problem
    if number < 1 or number != int(number):
        raise problem
    if number > MAX_TURNS_CEILING:
        raise TeamConfigError(
            f"Max turns is limited to {MAX_TURNS_CEILING}; got {int(number)}.")
    return int(number)


def validate_team(agents, max_turns, known_models) -> tuple[list, int]:
    """Check a team configuration. Returns (list of AgentSpec, max turns) or
    raises TeamConfigError naming the first problem and the agent it is in.

    `agents` is a sequence of AgentSpec or of dicts with name / role / model.
    `known_models` is the collection of model keys the configuration knows
    (model_config.known_models())."""
    agents = list(agents or [])
    if not agents:
        raise TeamConfigError("The team is empty. Add at least one agent.")
    if len(agents) > MAX_AGENTS:
        raise TeamConfigError(
            f"A team can have at most {MAX_AGENTS} agents; this one has {len(agents)}.")
    specs: list[AgentSpec] = []
    seen: set[str] = set()
    for i, agent in enumerate(agents, 1):
        name, role, model = _field(agent, "name"), _field(agent, "role"), _field(agent, "model")
        if not name:
            raise TeamConfigError(f"Agent {i} has no name. Give every agent a name.")
        if name.lower() in RESERVED_NAMES:
            raise TeamConfigError(
                f"Agent {i} cannot be called '{name}': the chat already uses "
                "that label. Pick another name.")
        if name.lower() in seen:
            raise TeamConfigError(
                f"Two agents are called '{name}'. Agent names must be different.")
        seen.add(name.lower())
        if not role:
            raise TeamConfigError(
                f"Agent {i} ({name}) has no role. Describe what this agent does.")
        if not model:
            raise TeamConfigError(f"Agent {i} ({name}) has no model. Choose a model.")
        if model not in known_models:
            raise TeamConfigError(
                f"Agent {i} ({name}) uses the model '{model}', which the model "
                "configuration does not know. Choose one of: "
                + ", ".join(sorted(known_models)) + ".")
        specs.append(AgentSpec(name, role, model))
    return specs, parse_max_turns(max_turns)


def default_team(assistant_role: str, user_role: str, model: str) -> list:
    """The two-agent team of Phases 1 and 2 as a configuration: the agent who
    wants the task done leads and instructs, the expert does the work."""
    return [AgentSpec(user_role, LEAD_ROLE, model),
            AgentSpec(assistant_role, WORKER_ROLE, model)]


def team_assignment(goal: str, team_size: int = 2) -> str:
    """The goal as every agent's rulebook states it: the team's assignment,
    not an instruction to whoever reads it first. `goal` is the task as typed
    or as the sharpening step rewrote it. The task specifier words its output
    as a direct brief ("explain ..., in an imaginative way"), which the agent
    moving first could take as its own job; this framing says whose it is."""
    goal = (goal or "").strip()
    if team_size <= 1:
        return f"Your assignment: {goal}"
    return (
        f"The team's assignment: {goal}\n\n"
        "This assignment is addressed to the team as a whole, not to whoever "
        "speaks first. Producing the work it describes (the explanation, the "
        "content, or the solution) belongs to the agent whose role is to do "
        "that work; every other agent contributes only what its own role "
        "describes.")


def opening_prompt(name: str) -> str:
    """What the agent moving first is told when the session starts."""
    return (f"The session is starting and you move first, {name}. Make your "
            "opening move exactly as your role describes.")


def team_to_json(specs) -> str:
    return json.dumps([asdict(s) if isinstance(s, AgentSpec) else
                       {k: _field(s, k) for k in ("name", "role", "model")}
                       for s in specs])


def team_from_json(text: str) -> list:
    """The saved configuration back as AgentSpecs; [] when nothing was saved
    (a session from before Phase 3) or the text cannot be read."""
    try:
        rows = json.loads(text) if text else []
    except (TypeError, ValueError):
        return []
    if not isinstance(rows, list):
        return []
    return [AgentSpec(_field(r, "name"), _field(r, "role"), _field(r, "model"))
            for r in rows if isinstance(r, dict)]


def workflow_text(agents, max_turns=None) -> str:
    """The flow in one line, for screen readers and the status strip."""
    names = [_field(a, "name") or "(unnamed)" for a in (agents or [])]
    if not names:
        return "Your task -> (no agents yet)"
    turns = f"up to {max_turns} turns" if max_turns else "each turn"
    return ("Your task -> " + " -> ".join(names)
            + f" -> back to {names[0]} ({turns}); the Narrator reports on the run")


# ----- the diagram ------------------------------------------------------------
def _clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _wrap(text: str, width: int, lines: int) -> list:
    """Greedy word wrap into at most `lines` lines of about `width` characters."""
    words, out, current = " ".join((text or "").split()).split(" "), [], ""
    for word in words:
        if len(current) + len(word) + (1 if current else 0) <= width:
            current = f"{current} {word}".strip()
        else:
            out.append(current)
            current = word
    out.append(current)
    out = [_clip(line, width) for line in out if line]
    if len(out) > lines:
        out = out[:lines]
        out[-1] = _clip(out[-1], width - 1).rstrip("…") + "…"
    return out


def workflow_svg(agents, max_turns=None, model_labels=None, narrator_model: str = "") -> str:
    """The team as an inline SVG diagram, generated from the configuration.

    Draws the user's task, one box per agent in run order (four to a row),
    an arrow from each to the next, the loop back from the last agent to the
    first for the next turn, and the Narrator. Tolerates an unfinished
    configuration (missing names, no agents), so the panel can redraw on
    every edit; `validate_team` is what decides whether a run may start.

    `model_labels` maps model keys to display labels; unknown keys are shown
    as typed. `narrator_model` is the label of the model the Narrator uses.
    """
    agents = list(agents or [])
    model_labels = model_labels or {}
    cols, bw, bh, gap, rowgap = 4, 204, 96, 44, 46
    left, top, task_h = 48, 14, 50
    width = left + cols * bw + (cols - 1) * gap + 20
    y0 = top + task_h + 40
    n = len(agents)
    rows = max(1, -(-n // cols))
    lane_y = y0 + rows * bh + (rows - 1) * rowgap + 26
    narrator_y = lane_y + 46
    narrator_h = 62
    height = narrator_y + narrator_h + 14

    def pos(i: int) -> tuple[int, int]:
        return left + (i % cols) * (bw + gap), y0 + (i // cols) * (bh + rowgap)

    ink, line = "#1f2937", "#475569"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(workflow_text(agents, max_turns), quote=True)}" '
        f'style="width:100%;max-width:{width}px;height:auto;display:block;'
        'font-family:system-ui,-apple-system,Segoe UI,sans-serif">',
        f"<title>{escape(workflow_text(agents, max_turns))}</title>",
        '<defs><marker id="wf-arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{line}"/></marker></defs>',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="10" '
        'fill="#ffffff" stroke="#e2e8f0"/>',
    ]
    arrow = (f'fill="none" stroke="{line}" stroke-width="1.8" '
             'marker-end="url(#wf-arrow)"')

    # The user's input: where every run starts.
    parts.append(
        f'<g class="wf-task"><rect x="{left}" y="{top}" width="{bw}" height="{task_h}" '
        'rx="25" fill="#fde68a" stroke="#d97706" stroke-width="1.5"/>'
        f'<text x="{left + bw / 2}" y="{top + 21}" text-anchor="middle" font-size="14" '
        f'font-weight="700" fill="{ink}">Your task</text>'
        f'<text x="{left + bw / 2}" y="{top + 38}" text-anchor="middle" font-size="11" '
        f'fill="{ink}">what you type on the setup screen</text></g>')
    parts.append(f'<path d="M{left + bw / 2},{top + task_h} V{y0 - 2}" {arrow}/>')

    if not agents:
        parts.append(
            f'<g class="wf-empty"><rect x="{left}" y="{y0}" width="{bw}" height="{bh}" rx="8" '
            'fill="#f8fafc" stroke="#94a3b8" stroke-dasharray="6 4"/>'
            f'<text x="{left + bw / 2}" y="{y0 + 44}" text-anchor="middle" font-size="13" '
            f'font-weight="700" fill="{ink}">No agents yet</text>'
            f'<text x="{left + bw / 2}" y="{y0 + 62}" text-anchor="middle" font-size="11" '
            f'fill="{ink}">add at least one agent</text></g>')

    for i, agent in enumerate(agents):
        x, y = pos(i)
        name = _field(agent, "name") or "(unnamed)"
        role = _field(agent, "role") or "(no role yet)"
        model = _field(agent, "model")
        model_text = model_labels.get(model, model) or "(no model)"
        lead = i == 0
        parts.append(
            f'<g class="agent-box" data-order="{i + 1}">'
            f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" '
            f'fill="{"#dbeafe" if lead else "#eef2ff"}" stroke="#4f46e5" '
            f'stroke-width="{2.4 if lead else 1.4}"/>'
            f'<text x="{x + 10}" y="{y + 20}" font-size="13.5" font-weight="700" '
            f'fill="{ink}">{i + 1}. {escape(_clip(name, 22))}</text>')
        if lead and n > 1:
            parts.append(f'<text x="{x + bw - 10}" y="{y + 20}" text-anchor="end" '
                         f'font-size="10" fill="#4338ca">leads</text>')
        for k, text in enumerate(_wrap(role, 33, 2)):
            parts.append(f'<text x="{x + 10}" y="{y + 39 + k * 15}" font-size="11" '
                         f'fill="{ink}">{escape(text)}</text>')
        parts.append(
            f'<text x="{x + 10}" y="{y + bh - 10}" font-size="10.5" font-style="italic" '
            f'fill="#334155">{escape(_clip(model_text, 34))}</text></g>')
        if i + 1 < n:                       # the arrow to the next agent
            nx, ny = pos(i + 1)
            if ny == y:
                parts.append(f'<path d="M{x + bw},{y + bh / 2} H{nx - 2}" {arrow}/>')
            else:                           # wrap to the start of the next row
                mid = y + bh + rowgap / 2
                parts.append(f'<path d="M{x + bw / 2},{y + bh} V{mid} '
                             f'H{nx + bw / 2} V{ny - 2}" {arrow}/>')

    if agents:
        # The loop: after the last agent the first one moves again (next turn).
        lx, ly = pos(n - 1)
        fx, fy = pos(0)
        lane_x = left - 26
        # Leave the last box a little right of centre so the loop does not
        # start on the same point as the Narrator's dashed feed.
        parts.append(
            f'<path class="wf-loop" d="M{lx + bw * 0.7},{ly + bh} V{lane_y} H{lane_x} '
            f'V{fy + bh * 0.7} H{fx - 2}" {arrow}/>')
        limit = f"up to {max_turns} turns" if max_turns else "until the turn limit"
        first = _clip(_field(agents[0], "name") or "the first agent", 22)
        parts.append(
            f'<text x="{left + bw / 2 + 14}" y="{lane_y + 16}" font-size="11" fill="{ink}">'
            f'next turn: {escape(limit)}, or until {escape(first)} says {DONE_TOKEN}</text>')
        parts.append(
            f'<path d="M{left + bw / 2},{lane_y} V{narrator_y - 2}" fill="none" '
            f'stroke="{line}" stroke-width="1.6" stroke-dasharray="5 4" '
            'marker-end="url(#wf-arrow)"/>')

    nw = bw * 2 + gap
    default_narrator = "uses the first agent's model"
    narrator_line = "checks progress after every turn; sums up each burst in plain English"
    parts.append(
        f'<g class="wf-narrator"><rect x="{left}" y="{narrator_y}" width="{nw}" '
        f'height="{narrator_h}" rx="8" fill="#dcfce7" stroke="#16a34a" stroke-width="1.5"/>'
        f'<text x="{left + 10}" y="{narrator_y + 20}" font-size="13.5" font-weight="700" '
        f'fill="{ink}">Narrator</text>'
        f'<text x="{left + 10}" y="{narrator_y + 37}" font-size="11" fill="{ink}">'
        f'{escape(narrator_line)}</text>'
        f'<text x="{left + 10}" y="{narrator_y + 53}" font-size="10.5" font-style="italic" '
        f'fill="#334155">{escape(_clip(narrator_model or default_narrator, 60))}'
        '</text></g>')
    parts.append(
        f'<path d="M{left + nw},{narrator_y + narrator_h / 2} H{left + nw + 60}" {arrow}/>'
        f'<text x="{left + nw + 68}" y="{narrator_y + narrator_h / 2 + 4}" font-size="12" '
        f'fill="{ink}">the chat you read</text>')
    parts.append("</svg>")
    return "".join(parts)
