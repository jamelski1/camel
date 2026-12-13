"""The orchestrator for the CAMEL Playground (SENG 691 Phase 3, Feature 1
extension): it reads the task before a session starts and proposes specialist
agents to add to the core pair, only when the task calls for them.

The CAMEL pair (the Task Owner, who delegates, and the Expert Assistant, who
does the work) is always the core of the team. The orchestrator never changes
or duplicates it. It may propose zero, one, or two specialists, each with a
name, a role it wrote, a model, and a one-line reason for the user. The
proposal goes to the Settings panel, where the user accepts, edits, or removes
rows before pressing Start. Nothing is added silently and nothing starts.

This module holds the proposal logic with no Gradio in it, so it can be unit
tested on its own:

  * `ORCHESTRATOR_SYSTEM` and `build_prompt`: the orchestrator's instructions.
    They state the conservative rules: a specialist only for a distinct skill
    the task clearly needs (verifying factual claims, critiquing long-form
    writing, planning a multi-part task, testing code), nothing for a simple
    or single-step task, at most two additions, never a second generalist.
    One case is not left to judgement: a task that explicitly asks for its
    facts to be checked or verified gets a Fact Checker that actually checks
    the claims. Specialists get the session's default model; for a demanding task the
    orchestrator may give one of the stronger models (model_config's
    LARGER_MODELS) to the one specialist whose work carries the result, and
    the reason shown to the user then says so.
  * `parse_proposals`: the model is asked for strict JSON, and the answer is
    read defensively. Anything unreadable yields no proposals and a reason.
  * `propose_team`: the whole step. It asks (or, offline, uses the stub
    stand-in), parses, enforces the rules in code, completes each surviving
    specialist's role with the duties every specialist has (speak after the
    Expert Assistant, address only the specialty, hand back a stated result,
    never redo the expert's work), and validates each one together with the
    core pair through `team_config.validate_team`. A proposal that fails any
    check is dropped and the reason recorded. It never raises: a total
    failure returns the core pair alone with a plain reason.
  * `stub_answer`: the offline stand-in for the model, a documented keyword
    heuristic over the task text, so the panel flow and the tests work with
    no API key, the same way the rest of the Playground stubs its models.
  * `chat_agent_ask`: the live call, a CAMEL `ChatAgent` holding the
    orchestrator's instructions, the pattern the Playground already uses for
    its Narrator and its coach.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from model_config import error_text, mask_secrets
from team_config import (MAX_AGENTS, RESERVED_NAMES, AgentSpec, TeamConfigError,
                         validate_team)

MAX_SPECIALISTS = 2

# The four distinct skills a specialist may bring, and nothing else. Each
# entry: the label used in prose, what that specialist hands back, and the
# reason shown to the user when the model gave none.
SPECIALTIES = {
    "verification": {
        "label": "verifying factual claims",
        "handback": ("Check each claim yourself; do not merely list the claims. "
                     "Hand back the list of claims you verified and any claim "
                     "you could not verify or found wrong, each with a one-line note."),
        "reason": "the task makes factual claims worth verifying",
    },
    "critique": {
        "label": "critiquing and editing long-form writing",
        "handback": ("Hand back the specific changes you recommend, each tied "
                     "to the passage it applies to."),
        "reason": "the task asks for long-form writing that benefits from an editor's critique",
    },
    "planning": {
        "label": "planning a multi-part task",
        "handback": ("Hand back the parts still to be done, in order, and the "
                     "one part to do next."),
        "reason": "the task has several parts that need an order",
    },
    "testing": {
        "label": "testing code",
        "handback": ("Hand back the cases you checked, which passed, and any "
                     "that fail, each with the input that shows the failure."),
        "reason": "the task produces code that should be tested",
    },
}

# Names that would make a specialist a second generalist or a copy of the core.
GENERALIST_NAMES = ("assistant", "expert", "expert assistant", "helper", "generalist",
                    "task owner", "owner", "agent", "ai assistant", "ai agent")

ORCHESTRATOR_SYSTEM = """You are the orchestrator for a small team of AI agents. \
The team always has a core pair: a Task Owner who delegates the task and an Expert \
Assistant who does the work. You read the task before the session starts and decide \
whether to add specialist agents to that pair. Be conservative.

Rules:
- Never change, rename, or duplicate the core pair.
- Propose a specialist only when the task clearly calls for one of these distinct \
skills: "verification" (checking factual claims), "critique" (critiquing and editing \
long-form writing), "planning" (planning a multi-part task), "testing" (testing code).
- A simple or single-step task gets no additions.
- One case always counts as a verification need, however short the task: when the \
task explicitly asks for facts to be checked, verified, fact-checked, or \
double-checked, or asks for a list of claims to verify. Such a task gets a \
"verification" specialist (a Fact Checker) whose job is to actually check the claims \
in the Expert Assistant's result, not merely list them.
- Never more than two specialists, and never two with the same specialty.
- Never a second generalist: no extra assistant, expert, or helper.
- Models: give every specialist the default model, with one exception. For a \
demanding task you may assign one of the stronger models you are given to the one \
specialist whose work carries the result, and that specialist's reason must say so.
- Write each specialist's role yourself, addressed to that agent as "You ...". Say \
what it does, that it speaks after the Expert Assistant and addresses only its \
specialty, and what it hands back. Never tell a specialist to redo or rewrite the \
Expert Assistant's work.

Reply with one JSON object and nothing else, in exactly this shape:
{"specialists": [{"name": "<2-3 word name>", "specialty": "<verification|critique|\
planning|testing>", "role": "<the role you wrote>", "model": "<one of the model keys \
you are given>", "reason": "<one line for the user: why this task needs it>"}], \
"reason": "<one line for the user: why you added these, or why no additions are needed>"}
Use an empty list for "specialists" when the task needs no additions."""


@dataclass
class TeamProposal:
    """What the orchestrator proposes, for the Settings panel to show."""

    team: list = field(default_factory=list)         # AgentSpec: core pair + survivors
    specialists: list = field(default_factory=list)  # AgentSpec: the survivors only
    reasons: list = field(default_factory=list)      # one user-facing line per survivor
    dropped: list = field(default_factory=list)      # why each rejected proposal was dropped
    note: str = ""       # why there are no additions, or what went wrong
    ok: bool = True      # False when the orchestrator's answer could not be used at all

    def message(self) -> str:
        """The proposal as the panel message: who was added and why, or why
        the core team was kept, then anything that was dropped."""
        lines = []
        if self.specialists:
            lines.append("**Orchestrator:** proposed team below. Edit or remove any row "
                         "before Start; nothing runs until you press Start.")
            lines += [f"- {reason}" for reason in self.reasons]
        elif self.ok:
            lines.append(f"**Orchestrator:** the core team was kept. {self.note}")
        else:
            lines.append(error_text("**Orchestrator:** no proposal could be made, so the "
                                    f"core team was kept. {self.note}"))
        lines += [f"- Not added: {why}" for why in self.dropped]
        return "\n".join(lines)


def stronger_models(known_models) -> list:
    """The keys of the larger models in a known-models mapping."""
    if not isinstance(known_models, dict):
        return []
    return [k for k, c in known_models.items() if getattr(c, "larger", False)]


def build_prompt(task: str, known_models, default_model: str) -> str:
    """The orchestrator's input: the task and the models it may assign,
    with the stronger (paid) ones named as such."""
    stronger = stronger_models(known_models)
    lines = [f"Task: {(task or '').strip()}", "",
             f"Model keys you may assign: {', '.join(known_models)}",
             f"Default model: \"{default_model}\"."]
    lines.append("Stronger models (they use paid credits): " + ", ".join(stronger) + "."
                 if stronger else "There are no stronger models to assign.")
    return "\n".join(lines)


# What the user reads when the orchestrator's model answers with nothing.
NO_REPLY = ("The orchestrator's model returned an empty reply, so there was no proposal "
            "to read. Some free models do this when they are busy or out of room. "
            "Try again, or use another model.")


def chat_agent_ask(model):
    """The live call: a function prompt -> answer text, backed by a CAMEL
    ChatAgent that holds the orchestrator's instructions. A reply with no
    message, or with no text in it, is reported in plain words (NO_REPLY)
    rather than as an index error."""
    def ask(prompt: str) -> str:
        from camel.agents import ChatAgent
        agent = ChatAgent(system_message=ORCHESTRATOR_SYSTEM, model=model)
        msgs = getattr(agent.step(prompt), "msgs", None) or []
        text = getattr(msgs[0], "content", None) if msgs else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError(NO_REPLY)
        return text
    return ask


# ----- the offline stand-in ---------------------------------------------------
# An explicit request to check the facts. A task that matches gets a Fact
# Checker whatever its length (the same rule the orchestrator's instructions
# state), unless it is a code task, where "verify" means testing.
EXPLICIT_VERIFICATION = (
    "double-check", "double check", "doublecheck", "fact-check", "fact check",
    "factcheck", "verify", "verified", "verification", "check the facts",
    "check the claims", "check your facts", "check every claim", "check each claim",
    "claims to check", "facts checked", "facts to be checked", "cross-check",
)

# Keyword lists for the stub heuristic, checked in this order. The first two
# specialties that match are proposed; a task shorter than SIMPLE_WORDS words,
# or one that matches nothing, gets no additions. A code task gets the tester
# only: words like "dates" or "report" in a coding task describe the program,
# not prose to fact-check or edit.
SIMPLE_WORDS = 8
STUB_KEYWORDS = (
    ("testing", "Code Tester",
     ("code", "function", "script", "program", "python", "javascript", "bug",
      "api", "implement", "algorithm", "unit test")),
    ("verification", "Fact Checker",
     ("fact", "history", "statistic", "figures", "dates", "research", "science",
      "scientific", "causes", "evidence", "data", "compare", "sources")),
    ("critique", "Writing Critic",
     ("essay", "article", "story", "blog", "report", "speech", "chapter",
      "cover letter", "long-form", "draft")),
    ("planning", "Planner",
     ("itinerary", "schedule", "roadmap", "multi-part", "step-by-step",
      "project plan", "curriculum", "phases", "milestones")),
)
STUB_DUTY = {
    "verification": ("You check the factual claims in the Expert Assistant's latest "
                     "result: test each one against what you know, and say which hold."),
    "critique": "You critique the Expert Assistant's latest draft as an editor would.",
    "planning": "You keep the plan for the task: its parts and their order.",
    "testing": "You test the code in the Expert Assistant's latest result.",
}


def stub_answer(task: str, default_model: str) -> str:
    """The stand-in for the model when the session runs on the offline stub:
    the JSON a model would return, chosen by the keyword heuristic above. It
    goes through the same parsing and checks as a real answer."""
    text = " ".join((task or "").lower().split())
    words = text.split(" ") if text else []
    picked = []
    explicit = any(k in text for k in EXPLICIT_VERIFICATION)
    is_code = any(re.search(rf"\b{re.escape(k)}", text) for k in STUB_KEYWORDS[0][2])
    if explicit and not is_code:
        picked.append({"name": "Fact Checker", "specialty": "verification",
                       "role": STUB_DUTY["verification"], "model": default_model,
                       "reason": "the task explicitly asks for its facts to be checked"})
    if len(words) >= SIMPLE_WORDS:
        for specialty, name, keywords in STUB_KEYWORDS:
            if picked and picked[0]["specialty"] == "testing":
                break
            if any(p["specialty"] == specialty for p in picked):
                continue
            if any(re.search(rf"\b{re.escape(k)}", text) for k in keywords):
                picked.append({"name": name, "specialty": specialty,
                               "role": STUB_DUTY[specialty], "model": default_model,
                               "reason": SPECIALTIES[specialty]["reason"]})
    if not picked:
        reason = ("the task is a single step the core pair can do on its own."
                  if len(words) < SIMPLE_WORDS else
                  "nothing in the task calls for a specialist's distinct skill.")
    else:
        reason = "the task calls for these distinct skills."
    return json.dumps({"specialists": picked[:MAX_SPECIALISTS], "reason": reason})


# ----- reading the answer -----------------------------------------------------
def parse_proposals(text) -> tuple[list, str, str]:
    """Read the orchestrator's answer defensively.

    Returns (proposals, overall_reason, problem). `proposals` is a list of
    dicts as the model gave them; `problem` is '' when the answer was read,
    otherwise a plain sentence saying why it could not be."""
    if not isinstance(text, str) or not text.strip():
        return [], "", "The orchestrator returned an empty answer."
    body = text.strip()
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end <= start:       # perhaps a bare list
        start, end = body.find("["), body.rfind("]")
    if start == -1 or end <= start:
        return [], "", "The orchestrator's answer was not in the expected format."
    try:
        data = json.loads(body[start:end + 1])
    except ValueError:
        return [], "", "The orchestrator's answer was not in the expected format."
    reason = ""
    if isinstance(data, dict):
        reason = data.get("reason") if isinstance(data.get("reason"), str) else ""
        data = data.get("specialists", [])
    if data is None:
        data = []
    if not isinstance(data, list):
        return [], reason, "The orchestrator's answer did not contain a list of specialists."
    return [item for item in data if isinstance(item, dict)], reason or "", ""


def _one_line(value, limit: int | None = None) -> str:
    """A value as one line of text. `limit` clips short fields (a name, a
    model key, an error detail). The orchestrator's explanations and the
    roles it writes are passed with no limit: what it said is what the user
    reads, in full."""
    text = " ".join(str(value).split()) if isinstance(value, (str, int, float)) else ""
    if limit is None or len(text) <= limit:
        return text
    return text[:limit - 1].rstrip() + "…"


_REDO = re.compile(r"\b(redo|re-do|rewrite|re-write|start over|from scratch|"
                   r"do the task yourself|replace the expert)", re.I)
_NEGATION = re.compile(r"\b(not|never|don't|do not|without|no|n't)\b[^.;:!?]{0,40}$", re.I)


def tells_to_redo(role: str) -> bool:
    """Does the role tell the specialist to redo the expert's work? A phrase
    like 'rewrite' counts unless the words just before it negate it."""
    for match in _REDO.finditer(role or ""):
        if not _NEGATION.search(role[:match.start()]):
            return True
    return False


def complete_role(duty: str, specialty: str, expert: str) -> str:
    """A specialist's full role: what the orchestrator wrote, then the duties
    every specialist has, stated in code so they are always present."""
    info = SPECIALTIES[specialty]
    duty = duty.strip()
    if duty and duty[-1] not in ".!?":
        duty += "."
    return (f"{duty} You speak after {expert} and address only your specialty, "
            f"{info['label']}. {info['handback']} Do not redo, rewrite, or replace "
            f"{expert}'s work.")


def propose_team(task: str, core, known_models, default_model: str = "",
                 ask=None) -> TeamProposal:
    """The orchestrator step: the core pair plus the specialists that survive.

    `core` is the core pair as AgentSpecs (lead first, expert second);
    `known_models` the model keys a specialist may use (model_config.known_models);
    `default_model` the session's selected model; `ask` a function
    prompt -> answer text for the live call, or None to use the offline
    stand-in. Never raises: any failure is recorded in the result."""
    core = list(core or [])
    proposal = TeamProposal(team=list(core))
    try:
        task = (task or "").strip()
        if not task:
            proposal.ok, proposal.note = False, "Type the task first."
            return proposal
        if len(core) != 2:
            proposal.ok, proposal.note = False, "The core pair is missing."
            return proposal
        default_model = default_model or core[0].model
        expert = core[1].name
        try:
            answer = (stub_answer(task, default_model) if ask is None
                      else ask(build_prompt(task, known_models, default_model)))
        except Exception as exc:
            proposal.ok = False
            proposal.note = (NO_REPLY if str(exc) == NO_REPLY else
                             f"The orchestrator's model call failed: {_one_line(mask_secrets(exc), 160)}")
            return proposal
        items, overall, problem = parse_proposals(answer)
        if problem:
            proposal.ok, proposal.note = False, problem
            return proposal

        taken = {s.name.lower() for s in core}
        used_specialties: set = set()
        stronger = set(stronger_models(known_models))
        stronger_given = False      # at most one specialist gets a stronger model
        for item in items:
            name = _one_line(item.get("name", ""), 40)
            label = f"'{name}'" if name else "an unnamed specialist"
            specialty = _one_line(item.get("specialty", ""), 30).lower()
            duty = " ".join(str(item.get("role", "")).split()) if isinstance(
                item.get("role"), str) else ""
            model = _one_line(item.get("model", ""), 120) or default_model
            if len(proposal.specialists) >= MAX_SPECIALISTS:
                proposal.dropped.append(
                    f"{label}: at most {MAX_SPECIALISTS} specialists are added.")
                continue
            if len(core) + len(proposal.specialists) >= MAX_AGENTS:
                proposal.dropped.append(
                    f"{label}: a team can have at most {MAX_AGENTS} agents.")
                continue
            if not name:
                proposal.dropped.append(f"{label}: it has no name.")
                continue
            if name.lower() in RESERVED_NAMES:
                proposal.dropped.append(f"{label}: the chat already uses that name.")
                continue
            if name.lower() in taken:
                proposal.dropped.append(f"{label}: the team already has an agent with that name.")
                continue
            if name.lower() in GENERALIST_NAMES:
                proposal.dropped.append(f"{label}: a second generalist is never added.")
                continue
            if specialty not in SPECIALTIES:
                proposal.dropped.append(
                    f"{label}: its specialty is not one of the distinct skills "
                    "(verification, critique, planning, testing).")
                continue
            if specialty in used_specialties:
                proposal.dropped.append(f"{label}: the team already has that specialty.")
                continue
            if not duty:
                proposal.dropped.append(f"{label}: its role is empty.")
                continue
            if tells_to_redo(duty):
                proposal.dropped.append(
                    f"{label}: its role tells it to redo {expert}'s work.")
                continue
            if model not in known_models:
                proposal.dropped.append(
                    f"{label}: its model '{model}' is not one the model configuration knows.")
                continue
            if model in stronger and model != default_model and stronger_given:
                model = default_model   # only one specialist carries a stronger model
            spec = AgentSpec(name, complete_role(_one_line(duty), specialty, expert), model)
            try:      # the same check Start applies, on the team as it would run
                validate_team(core + proposal.specialists + [spec], 1, known_models)
            except TeamConfigError as exc:
                proposal.dropped.append(f"{label}: {exc}")
                continue
            reason = _one_line(item.get("reason", "")) or SPECIALTIES[specialty]["reason"]
            proposal.specialists.append(spec)
            line = f"{name} was added because {reason.rstrip('.')}."
            if model in stronger and model != default_model:
                stronger_given = True   # the reason always says so, whatever the model wrote
                line += (f" It is assigned the stronger model "
                         f"{getattr(known_models[model], 'label', model)}, "
                         "which uses paid API credits.")
            proposal.reasons.append(line)
            taken.add(name.lower())
            used_specialties.add(specialty)

        proposal.team = core + proposal.specialists
        if not proposal.specialists:
            overall = _one_line(overall)   # in full: the user reads all of it
            if items:
                proposal.note = "None of the proposed specialists passed the checks."
            else:
                proposal.note = (overall[:1].upper() + overall[1:] if overall else
                                 "The task needs no specialist.")
                if proposal.note[-1] not in ".!?":
                    proposal.note += "."
        return proposal
    except Exception as exc:   # the orchestrator never raises into the UI
        return TeamProposal(team=list(core), ok=False,
                            note=f"The orchestrator hit an unexpected problem: "
                                 f"{_one_line(mask_secrets(exc), 160)}")
