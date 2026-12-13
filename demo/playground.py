"""CAMEL Playground: a small web UI for watching a team of agents work on ANY task.

SENG 691 Group 3, Phases 1 to 3. Built on the unmodified upstream CAMEL
(`ChatAgent`, `TaskSpecifyAgent`); this file is our own code.

What it adds over the plain demo:
  * type any vague task (not just stocks), optionally let a model suggest roles,
  * run the agents in small bursts instead of all at once, or hand the whole
    run to the AI User in agent mode,
  * a Goal panel: original task, the sharpened task, the roles, and the status,
  * a Narrator agent that explains each burst in plain English for a
    non-technical observer: what happened, how it is going, done or not,
  * two ways for the human to step in between bursts:
      - "Guide the agents": a note both agents see before the next turn,
      - "Ask the assistant": a direct question; the answer is shown and the
        agents then continue from it.
  * Phase 2: sessions are saved to disk and can be reopened after a restart
    (session_store.py); a local progress monitor flags repeats, stalls, and
    drift, with a configurable turn limit and pause/resume
    (progress_monitor.py); and the model setup is checked before a run while
    transient provider errors are retried (model_config.py).
  * Phase 3, Feature 1: the team is configured on screen. A team panel, kept
    in a collapsed Settings fold so the setup screen stays as simple as in
    Phase 2, defines the agents (name, role, model each) and the max
    turns; a workflow diagram drawn from that configuration shows the run
    order (team_config.py); the session runs exactly that team; and the
    configuration is saved with the session and restored on reopen. The
    two-agent pair of Phases 1 and 2 is now simply the panel's default team.
    An orchestrator (orchestrator.py) can read the task and propose
    specialists to add to that pair; the user approves them in Settings.

Run standalone:   python demo/playground.py [--stub] [--platform groq] [--model ...]
Run in notebook:  the last cell of demo/role_playing_demo.ipynb
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from camel.agents import ChatAgent, TaskSpecifyAgent
from camel.messages import BaseMessage
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType, OpenAIBackendRole, TaskType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from role_playing_demo import PLATFORMS  # shared platform table, same folder
except ImportError:  # this file was copied on its own (e.g. uploaded to Colab)
    PLATFORMS = {
        "openai": ("OPENAI_API_KEY", "gpt-4.1-mini-2025-04-14"),
        "groq": ("GROQ_API_KEY", "openai/gpt-oss-120b"),
        "gemini": ("GEMINI_API_KEY", "gemini-2.5-flash"),
        "openrouter": ("OPENROUTER_API_KEY", "openrouter/free"),
        "cerebras": ("CEREBRAS_API_KEY", "gpt-oss-120b"),
        "anthropic": ("ANTHROPIC_API_KEY", "claude-sonnet-4-5"),
        "ollama": (None, "llama3.1:8b"),
    }

try:
    from session_store import SessionStore
    from progress_monitor import ProgressMonitor
    from model_config import preflight as run_preflight, call_with_retry
except ImportError:  # playground.py copied on its own: Phase 2 features stay off
    SessionStore = None
    ProgressMonitor = None
    run_preflight = None
    call_with_retry = None

# Phase 3: the team configuration is what the engine runs, so these two
# modules are required, not optional.
try:
    from model_config import (ERROR_CLASS, ERROR_COLOR, STUB_MODEL, build_model,
                              error_text, known_models, mask_secrets, model_key,
                              split_model_key)
    import activity
    import correctness
    from evaluation import (CORE_TEAM, FAILED_NOTE, ORCHESTRATED_TEAM, TEAM_CHOICES,
                            RunConfig, aggregate_table, all_metrics, comparison_html,
                            comparison_tag, html_table, plan_text, same_task,
                            sessions_html)
    from orchestrator import chat_agent_ask, propose_team
    from team_config import (DONE_TOKEN, MAX_AGENTS, TeamConfigError, declares_done,
                             default_team,
                             opening_prompt, parse_max_turns, team_assignment,
                             team_to_json, validate_team, workflow_svg)
except ImportError as exc:
    raise ImportError(
        "playground.py needs team_config.py, orchestrator.py, evaluation.py, activity.py, correctness.py and model_config.py from the demo/ "
        "folder next to it (Phase 3 team configuration). Copy them alongside."
    ) from exc

NARRATOR_SYSTEM = """You narrate for a non-technical observer watching a team of AI agents work on a \
task. Never write code. Reply in exactly these four short lines, each one sentence:
**Just now:** what happened, in everyday words.
**Going well?** say plainly if they repeat themselves, drift from the goal, or stall.
**Done?** Yes / Partly / No, and a few words why.
**Nudge:** one short suggestion the human could give, or "none"."""

# Appended to the sharpened task when "concise" is on. The task text is quoted inside
# every agent's rulebook, so the whole team sees it and the exchange stays readable.
STYLE_RULES = (
    "Style rules for every agent on the team, which override any request for detail: every message is at "
    "most 80 words (about five short sentences), in plain language a non-expert can follow. "
    "Prefer a short list of concrete choices over explanations. Give code only if the "
    "instruction explicitly asks for code, and keep it minimal. Never repeat earlier content."
)

GUIDE_SYSTEM = """You coach a human who can step in and instruct a team of AI agents during a \
session. Given the goal and the latest exchanges, propose exactly three different next moves \
the human could say to the team: short instructions or questions, at most 14 words each, \
each pushing the task forward in a different direction (deepen, broaden, check, decide, finish). \
Plain language, no numbering, no quotes, one per line, nothing else."""

ROLE_SUGGEST_SYSTEM = """You name the two roles for a CAMEL role-playing session. Given a \
task, reply with exactly two lines and nothing else:
ASSISTANT: <the expert who does the work, 2-4 words>
USER: <the person who wants it done and gives instructions, 2-4 words>"""


EMPTY_REPLY = "The model returned an empty reply."


def reply_text(response) -> str:
    """The text of a model's reply. A reply with no message, or with no
    text in it (some free models return one when they are overloaded or
    out of room), is reported in plain words rather than as an index error."""
    msgs = getattr(response, "msgs", None) or []
    content = getattr(msgs[0], "content", None) if msgs else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError(EMPTY_REPLY)
    return content


def stop_reason(reasons) -> str:
    """Why an agent's model stopped, in plain words. `reasons` is what the
    engine reports (a list such as ['length']); the list itself is never
    shown."""
    if isinstance(reasons, (list, tuple, set)):
        items = [str(r).strip().lower() for r in reasons if r not in (None, "")]
    else:
        items = [str(reasons).strip().lower()] if reasons not in (None, "") else []
    if any("length" in r or "token" in r for r in items):
        return ("the model reached its length limit before finishing its reply. The transcript "
                "so far is saved; try fewer turns or agents, or a shorter task")
    if any("filter" in r for r in items):
        return ("the provider's content filter withheld the reply. The transcript so far is "
                "saved; rephrase the task in a new session")
    if not items:
        return ("the model returned no reply. The transcript so far is saved; try again in a "
                "new session, or pick another model")
    return ("the model ended the conversation (" + ", ".join(r.replace("_", " ") for r in items)
            + "). The transcript so far is saved")


def friendly(exc: Exception) -> str:
    """Turn provider errors into one line of advice a non-developer can act on."""
    if isinstance(exc, (IndexError, KeyError, AttributeError, TypeError)):
        # A reply the app could not read (for one, an empty list of
        # messages): say so, rather than show the internal error text.
        return "The model returned a reply the app could not read. Try again, or pick another model."
    text = mask_secrets(exc)        # never show a key the provider quoted back
    low = text.lower()
    if "429" in low or "rate limit" in low or "rate_limit" in low or "quota" in low or "too many requests" in low:
        return ("The model provider's free-tier limit was reached. Wait a minute and try again, or "
                "pick another model on the team panel (free limits: OpenRouter 50 requests/day until $10 of "
                "credit is bought, then 1,000/day; Groq about 1,000/day). Details: " + text[:200])
    if "401" in low or "invalid api key" in low or "incorrect api key" in low or "unauthorized" in low:
        return "The API key was rejected. Check the key for the chosen provider. Details: " + text[:200]
    if "404" in low or "model not found" in low or "does not exist" in low or "no endpoints" in low:
        return ("That model name is not available on this provider; choose another model on the "
                "team panel. Details: " + text[:200])
    if "timed out" in low or "timeout" in low or "connection" in low:
        return "The provider did not answer in time. Try again. Details: " + text[:200]
    return text


def make_model(platform: str | None, model_name: str | None, stub: bool = False):
    """Same selection rules as role_playing_demo.py, but raises instead of exiting."""
    if stub:
        return ModelFactory.create(
            model_platform=ModelPlatformType.STUB, model_type=ModelType.STUB
        ), "STUB MODEL (offline, canned replies, not an LLM run)"
    platform = (platform or os.getenv("MODEL_PLATFORM") or "openai").lower()
    key_var, default_model = PLATFORMS.get(platform, (f"{platform.upper()}_API_KEY", None))
    model_name = model_name or os.getenv("MODEL_NAME") or default_model
    if not model_name:
        raise ValueError(f"No default model known for '{platform}'. Enter a model name.")
    if key_var and not os.getenv(key_var, "").strip():
        raise ValueError(
            f"{key_var} is not set. Put it in .env, or choose the offline stub model to try the UI without a key."
        )
    model = build_model(ModelFactory.create, platform, model_name)   # capped completion tokens
    return model, f"{model_name} via {platform}"


def choose_model(platform: str | None = None, model_name: str | None = None,
                 stub: bool = False, interactive: bool = True):
    """Resolve provider, model and key the same way everywhere (notebook, script).

    Precedence: arguments > MODEL_PLATFORM / MODEL_NAME / the key variable in the
    environment (.env, or Colab secrets of the same name) > ask in the console
    when interactive > defaults. Returns (model, mode_string). Keys are read
    with a hidden prompt and never printed.
    """
    if stub:
        return make_model(None, None, stub=True)

    def colab_secret(name):
        try:
            from google.colab import userdata
            return (userdata.get(name) or "").strip()
        except Exception:
            return ""

    names = list(PLATFORMS)
    platform = (platform or os.getenv("MODEL_PLATFORM") or colab_secret("MODEL_PLATFORM") or "").lower()
    if not platform and interactive:
        print("Which model provider do you want to use?")
        for i, name in enumerate(names, 1):
            key_var, default_model = PLATFORMS[name]
            print(f"  {i}. {name:<11} default model: {default_model:<28} key: {key_var or 'none needed'}")
        print("  (Groq, Gemini, Cerebras and OpenRouter's free models cost nothing; Ollama is local only.)")
        for _ in range(3):
            choice = input("Number or name [1]: ").strip() or "1"
            platform = (names[int(choice) - 1]
                        if choice.isdigit() and 1 <= int(choice) <= len(names) else choice.lower())
            if platform in names or platform in {p.value for p in ModelPlatformType}:
                break
            print(f"  '{choice}' is not a known platform, try again.")
        else:
            print("  Falling back to openai.")
            platform = "openai"
    platform = platform or "openai"

    key_var, default_model = PLATFORMS.get(platform, (f"{platform.upper()}_API_KEY", None))
    model_name = model_name or os.getenv("MODEL_NAME") or default_model
    if not model_name and interactive:
        model_name = input(f"Model name on {platform}: ").strip()

    if key_var and not os.getenv(key_var, "").strip():
        secret = colab_secret(key_var)
        if secret:
            os.environ[key_var] = secret
        elif interactive:
            from getpass import getpass
            os.environ[key_var] = getpass(f"Paste your {key_var} (hidden): ").strip()
    try:
        return make_model(platform, model_name, stub=False)
    except ImportError as exc:  # a few backends (mistral, aws-bedrock, ...) need their own SDK
        raise ImportError(
            f"The '{platform}' backend needs an extra package: {exc}. "
            "Install it, restart the kernel, and run again."
        ) from exc


def agent_rulebook(spec, specs: list, task_text: str) -> str:
    """The system message for one configured agent: who it is, its role as
    the user wrote it on the team panel, the assignment, and how the team
    takes turns. `task_text` is the assignment block (team_assignment(), plus
    the style rules when concise is on). The first agent in run order leads
    and is the one that declares the task done."""
    names = [s.name for s in specs]
    lead = names[0]
    lines = [
        f"You are {spec.name}, one of {len(specs)} AI agents working together on a task."
        if len(specs) > 1 else
        f"You are {spec.name}, an AI agent working on a task.",
        f"Your role: {spec.role}",
        task_text,
    ]
    if len(specs) > 1:
        lines.append(
            "The team moves in a fixed order every turn: " + " -> ".join(names)
            + f", then back to {lead}. On each of your moves you are shown what the "
            "others said since your last move. Do your own role's part and build on "
            "their work; do not repeat it, and never write another agent's lines.")
    if spec.name == lead:
        lines.append(
            ("You lead the team. " if len(specs) > 1 else "")
            + "When the task is completely finished, reply with only the single "
            f"word {DONE_TOKEN}.")
    else:
        lines.append(f"Only {lead} decides when the task is finished.")
    return "\n\n".join(lines)


@dataclass
class TeamSession:
    """The running team: one ChatAgent per configured agent, in run order.

    `inbox` holds, for each agent, what the other agents and the human have
    said since that agent last moved; it becomes that agent's next input.
    The run order, the roles, and the models all come from the team
    configuration (team_config.py); nothing about the team is fixed here."""

    specs: list     # AgentSpec, in run order
    agents: dict    # agent name -> ChatAgent
    inbox: dict     # agent name -> list of (speaker, text) not yet seen

    @property
    def names(self) -> list:
        return [s.name for s in self.specs]

    @property
    def lead(self) -> str:
        return self.specs[0].name

    def deliver(self, who: str, text: str) -> None:
        """Put a message in the inbox of every agent except its speaker."""
        for name in self.names:
            if name != who:
                self.inbox[name].append((who, text))

    # The names Phases 1 and 2 used for the two-agent pair, kept so the
    # walkthrough notebook's cells still read: the lead instructs (the "user"
    # side), the last agent in run order delivers (the "assistant" side).
    @property
    def user_agent(self):
        return self.agents[self.specs[0].name]

    @property
    def assistant_agent(self):
        return self.agents[self.specs[-1].name]

    @property
    def user_sys_msg(self):
        return self.user_agent.system_message

    @property
    def assistant_sys_msg(self):
        return self.assistant_agent.system_message


STUB_ORCHESTRATOR_NOTE = ("Offline stub: this proposal came from the orchestrator's keyword "
                          "stand-in, not from a model.")
SESSION_DELETED = ("This session was deleted from the saved sessions, so nothing more "
                   "can be saved to it. Press New session to start another.")


@dataclass
class Playground:
    """Holds one team session and drives it in bursts."""

    model: object = None            # the lead's model; the helpers (task
                                    # specifier, Narrator, coach) use it too
    mode: str = ""
    session: TeamSession | None = None
    narrator: ChatAgent | None = None
    assistant_role: str = ""        # the last agent in run order (see TeamSession)
    user_role: str = ""             # the first agent in run order, the lead
    turn: int = 0                   # one turn = every agent has moved once
    done: bool = False
    terminated: str = ""
    transcript: list = field(default_factory=list)  # list of (speaker, text)
    task_original: str = ""
    specified_task: str = ""   # the task-specifier's version, without the style rules
    concise: bool = True
    cards: list = field(default_factory=list)  # the three suggested next moves for the human
    # Phase 2 fields. The store is never held open on the object (gr.State
    # deep-copies it per visitor); only its path is kept, and each write opens
    # a short-lived connection. See session_store.py, progress_monitor.py,
    # and model_config.py.
    db_path: str = ""
    session_id: int | None = None   # this session's row in the store
    monitor: object = None          # ProgressMonitor for this session
    platform_name: str = ""         # the lead's provider, saved for reopen
    model_label: str = ""           # the lead's model name, saved for reopen
    max_turns: int = 12             # Enhancement 2: configurable turn limit
    paused: bool = False            # Enhancement 2: pause / resume
    busy: str = ""                  # the activity in flight right now, '' when none
    busy_since: float = 0.0         # when that activity began (time.time())
    last_error: str = ""            # why the last step failed, until the next one starts
    # Phase 3, Feature 1: the configured team this session runs.
    team: list = field(default_factory=list)    # AgentSpec, in run order
    models: dict = field(default_factory=dict)  # model key -> model object
    # Phase 3, Feature 2: comparison runs.
    run_group: str = ""             # the comparison this session belongs to
    failed: str = ""                # why a comparison run ended in error
    # The correctness screen: the checks written from the task before the
    # run, and what checking the deliverable found (see correctness.py).
    checks: dict = field(default_factory=dict)
    check_results: dict = field(default_factory=dict)
    # Set when the user leaves this session while a step is still in flight
    # (New session, Open selected, or Delete on the open session). From then
    # on the step stops at its next checkpoint, a reply still on its way is
    # discarded, and nothing more is saved or drawn for this session.
    abandoned: bool = False

    def __setattr__(self, name, value):
        # `busy` is the one place the app says what is in flight. Whenever it
        # changes, the activity's clock restarts, so the indicator's timer is
        # always for the current activity; and a new activity clears the
        # record of the last failure.
        if name == "busy" and value != self.__dict__.get("busy", ""):
            object.__setattr__(self, "busy_since", time.time())
            if value:
                object.__setattr__(self, "last_error", "")
        object.__setattr__(self, name, value)

    def busy_seconds(self) -> float:
        """How long the current activity has been in flight."""
        return max(0.0, time.time() - self.busy_since) if self.busy else 0.0

    # ----- setup -----------------------------------------------------------
    def start(self, task: str, assistant_role: str = "", user_role: str = "",
              platform: str | None = None, model_name: str | None = None,
              stub: bool = False, specify: bool = True, model=None,
              mode: str | None = None, concise: bool = True, max_turns=12,
              team=None, known: dict | None = None) -> None:
        """Begin a session with a configured team.

        `team` is the configuration from the team panel: a list of AgentSpec
        (or dicts with name / role / model) in run order. The session runs
        exactly those agents, with those roles and models, for at most
        `max_turns` turns. `known` is the set of model keys an agent may use
        (default: model_config.known_models over the platform table).

        Without `team`, the Phase 1 and 2 arguments describe the classic pair
        (`user_role` instructs, `assistant_role` does the work, both on the
        one model the platform / model_name / stub arguments resolve to), and
        that pair is built as an ordinary two-agent configuration and run by
        the same engine. Pass a prebuilt `model` (from choose_model) to skip
        model selection for that pair.

        `concise` appends STYLE_RULES to the task so every agent keeps
        messages short. Raises ValueError (TeamConfigError for a bad team)
        before anything is saved if the configuration cannot run."""
        task = (task or "").strip()
        if not task:
            raise ValueError("Type a task first, for example 'plan a weekend trip to Montreal'.")
        known = dict(known) if known is not None else known_models(PLATFORMS)
        prebuilt: dict = {}
        checked: set = set()
        if team is None:
            # Enhancement 3, enforced at start (Phase 2 grader feedback): the
            # preflight check runs here, not only from its setup-screen button,
            # so a configuration problem (no model name, a missing API key)
            # stops the run before it begins instead of surfacing mid-run. A
            # prebuilt model passed by a caller is already resolved, so it
            # skips the gate.
            if model is None and run_preflight is not None:
                self._preflight_or_raise(platform, model_name, stub)
            if stub:
                key = STUB_MODEL
            else:
                resolved = (platform or os.getenv("MODEL_PLATFORM") or "openai").lower()
                key = model_key(resolved, model_name or os.getenv("MODEL_NAME")
                                or PLATFORMS.get(resolved, (None, ""))[1] or "")
            # The model these arguments name is one the caller configured
            # itself, so it counts as known for this session.
            known.setdefault(key, None)
            checked.add(key)
            if model is not None:
                prebuilt[key] = (model, mode or str(getattr(model, "model_type", "custom model")))
            team = default_team((assistant_role or "Expert Assistant").strip(),
                                (user_role or "Person who wants the task done").strip(),
                                key)
        specs, turns = validate_team(team, max_turns, known)
        # Preflight for every distinct model the team uses, same gate as above.
        if run_preflight is not None:
            for key in dict.fromkeys(s.model for s in specs):
                if key in checked or known.get(key) is None:
                    continue
                choice = known[key]
                users = ", ".join(s.name for s in specs if s.model == key)
                self._preflight_or_raise(choice.platform, choice.model_name,
                                         choice.stub, who=users)

        self._build_team(specs, prebuilt)
        self.task_original = task
        self.concise = concise

        # The task specifier sharpens the task first, and the style rules are
        # added AFTER sharpening; otherwise the specifier would rewrite them away.
        # The offline stub cannot sharpen anything (it would replace the task
        # with its canned text), so on the stub the task is kept as typed.
        if specify and not self._on_stub():
            specifier = TaskSpecifyAgent(model=self.model, task_type=TaskType.AI_SOCIETY)
            self.specified_task = str(specifier.run(
                task, meta_dict=dict(assistant_role=self.assistant_role, user_role=self.user_role)
            )).strip()
        else:
            self.specified_task = ""
        self._make_session()
        self.narrator = ChatAgent(system_message=NARRATOR_SYSTEM, model=self.model)
        self.turn, self.done, self.terminated = 0, False, ""
        self.failed = ""
        self.checks, self.check_results = {}, {}
        self.transcript = []
        # Phase 2: a fresh progress monitor, and a saved row so this session
        # can be reopened after a restart (Enhancements 1 and 2). Phase 3:
        # the row carries the team configuration.
        self.max_turns = turns
        self.paused = False
        self.busy = ""
        self.monitor = (ProgressMonitor(task_text=self.specified_task or task)
                        if ProgressMonitor is not None else None)
        self.session_id = None
        self._save_new_session()

    def _preflight_or_raise(self, platform, model_name, stub, who: str = "") -> None:
        result = run_preflight(PLATFORMS, platform, model_name, stub)
        if not result.ok:
            problems = "; ".join(
                f"{c.name}: {c.detail}" for c in result.checks if not c.ok)
            where = f" for {who}" if who else ""
            raise ValueError(f"Model setup check failed{where}. {problems}")

    def _model_for(self, key: str):
        """Build the model one configuration key names: (model, mode string)."""
        if key == STUB_MODEL:
            return make_model(None, None, stub=True)
        platform, name = split_model_key(key)
        return make_model(platform or None, name or None, stub=False)

    def _build_team(self, specs: list, prebuilt: dict | None = None) -> None:
        """Adopt a validated configuration: one model object per distinct
        model key, and the fields derived from the team."""
        prebuilt = prebuilt or {}
        self.team = list(specs)
        self.models, modes = {}, {}
        for spec in self.team:
            if spec.model not in self.models:
                self.models[spec.model], modes[spec.model] = (
                    prebuilt.get(spec.model) or self._model_for(spec.model))
        lead = self.team[0]
        self.model = self.models[lead.model]
        self.mode = (modes[lead.model] if len(modes) == 1 else
                     "Mixed models: " + "; ".join(
                         f"{s.name}: {modes[s.model]}" for s in self.team))
        self.user_role, self.assistant_role = self.team[0].name, self.team[-1].name
        if lead.model == STUB_MODEL:
            self.platform_name, self.model_label = "stub", "STUB"
        else:
            self.platform_name, self.model_label = split_model_key(lead.model)

    def _make_session(self) -> None:
        """One ChatAgent per configured agent, each on its own configured
        model with a rulebook built from its configured role."""
        # The goal, as typed or as sharpened, is worded as the team's
        # assignment, so the agent that moves first does not read the
        # specifier's brief as its own job.
        task_text = team_assignment(self.specified_task or self.task_original,
                                    len(self.team))
        if self.concise:
            task_text = f"{task_text}\n\n{STYLE_RULES}"
        agents = {
            s.name: ChatAgent(system_message=agent_rulebook(s, self.team, task_text),
                              model=self.models[s.model])
            for s in self.team
        }
        self.session = TeamSession(self.team, agents, {s.name: [] for s in self.team})

    def suggest_roles(self, task: str, platform, model_name, stub) -> tuple[str, str]:
        model, _ = make_model(platform, model_name, stub)
        agent = ChatAgent(system_message=ROLE_SUGGEST_SYSTEM, model=model)
        text = agent.step(f"Task: {task.strip()}").msgs[0].content
        assistant, user = "Expert Assistant", "Person who wants the task done"
        for line in text.splitlines():
            if line.upper().startswith("ASSISTANT:"):
                assistant = line.split(":", 1)[1].strip() or assistant
            elif line.upper().startswith("USER:"):
                user = line.split(":", 1)[1].strip() or user
        return assistant, user

    # ----- running -----------------------------------------------------------
    def _prompt_for(self, name: str) -> str:
        """An agent's next input: everything said since its last move."""
        pending = self.session.inbox[name]
        if not pending:
            return opening_prompt(name)
        said = "\n\n".join(
            f"{'Human supervisor' if who == 'Human' else who}: {text}"
            for who, text in pending)
        return f"{said}\n\nIt is your move, {name}."

    def _move(self, spec, entries: list) -> bool:
        """One agent's move. Appends what happened to `entries`; returns
        False when the run must stop here (the agent terminated, or the lead
        declared the task done)."""
        if self.abandoned:
            return False
        agent = self.session.agents[spec.name]
        prompt = self._prompt_for(spec.name)
        # While this agent's model call is in flight, the activity names it.
        before = self.busy
        self.busy = activity.agent_replying(spec.name, self.turn + 1)
        try:
            response = self._call(lambda: agent.step(prompt))
        finally:
            self.busy = before
        if self.abandoned:
            return False        # the user left while this reply was on its way
        self.session.inbox[spec.name] = []
        if response.terminated or not response.msgs:
            reasons = (response.info or {}).get("termination_reasons")
            self.terminated = f"{spec.name} stopped: {stop_reason(reasons)}"
            entries.append(("System", self.terminated))
            return False
        text = response.msgs[0].content
        entries.append((spec.name, text))
        self.session.deliver(spec.name, text)
        if spec.name == self.session.lead and declares_done(text):
            self.done = True
            entries.append(("System", f"{spec.name} declared the task done."))
            return False
        return True

    def run_turns(self, n: int) -> list[tuple[str, str]]:
        """Run up to n turns; return the new transcript entries. One turn is
        every configured agent moving once, in the configured order."""
        if self.session is None:
            raise ValueError("Press Start first.")
        if self.done or self.terminated:
            return []
        new: list[tuple[str, str]] = []
        try:
            for _ in range(int(n)):
                if self.paused or self.abandoned:
                    break
                if self.turn >= self.max_turns:
                    self.terminated = f"Turn limit reached ({self.max_turns} turns)"
                    new.append(("System", f"Turn limit reached ({self.max_turns} turns). "
                                          "Start a new session with a higher max turns to go further."))
                    break
                if not all(self._move(spec, new) for spec in self.team):
                    break
                self.turn += 1
        except Exception:
            # A model call failed for good part-way through a turn. Keep what
            # the team did say, so the transcript matches the agents' memories.
            self._record(new)
            raise
        if not (self.done or self.terminated or self.paused) \
                and self.turn >= self.max_turns:
            # The burst ended exactly on the limit, so the in-loop check never
            # fired. Mark the run stopped here, or the status strip would keep
            # saying In progress and the saved session would stay in_progress.
            self.terminated = f"Turn limit reached ({self.max_turns} turns)"
            new.append(("System", f"Turn limit reached ({self.max_turns} turns). "
                                  "Start a new session with a higher max turns to go further."))
        self._check_progress(new)
        self._record(new)
        return new

    def ask_assistant(self, question: str, to: str | None = None) -> list[tuple[str, str]]:
        """Human asks one agent directly (by default the last in run order);
        the rest of the team sees the question and the answer on their next move."""
        if self.session is None:
            raise ValueError("Press Start first.")
        question = (question or "").strip()
        if not question:
            raise ValueError("Type a question first.")
        target = to or self.session.names[-1]
        if target not in self.session.agents:
            raise ValueError(f"There is no agent called '{target}' on this team.")
        hint = " Answer in at most three sentences." if self.concise else ""
        reply = self.session.agents[target].step(
            f"[Question from the human supervisor] {question}{hint}"
        ).msgs[0]
        for name in self.session.names:
            if name != target:
                self.session.inbox[name].append(("Human", question))
        self.session.deliver(target, reply.content)
        new = [("Human", question), (target, reply.content)]
        self._record(new)
        return new

    def suggest_next(self) -> list[str]:
        """Three short candidate next moves for the human stepping in for the lead.
        A coaching agent proposes them from the goal and the latest exchanges."""
        if self.session is None:
            raise ValueError("Press Start first.")
        fallbacks = ["Summarise what we have so far", "What is the most important next step?",
                     "Give me three concrete options to choose from"]
        if self._on_stub():
            # The offline stub has no suggestions to make, only canned text:
            # offer the built-in cards rather than a card of that text.
            self.cards = list(fallbacks)
            return self.cards
        recent = "\n\n".join(
            f"{who}: {text}" for who, text in self.transcript[-4:]
            if who not in ("System", "Narrator")
        )
        coach = ChatAgent(system_message=GUIDE_SYSTEM, model=self.model)
        text = reply_text(coach.step(
            f"Goal: {self.specified_task or self.task_original}\n"
            f"The team, in run order: {', '.join(self.session.names)}. "
            f"The human can step in for {self.session.lead} and instruct the others.\n"
            f"Turns so far: {self.turn}.\n\nMost recent exchanges:\n{recent or '(none yet)'}"
        ))
        lines = [ln.strip().lstrip("-*0123456789.) ").strip().strip('"') for ln in text.splitlines()]
        lines = [ln for ln in lines if ln][:3]
        while len(lines) < 3:
            lines.append(fallbacks[len(lines)])
        self.cards = lines
        return lines

    def instruct(self, text: str, show_human: bool = True) -> list[tuple[str, str]]:
        """The human takes the lead's place for one turn: every agent sees the
        instruction, and the rest of the team (everyone after the lead, or the
        only agent of a one-agent team) answers it in run order.
        show_human=False when the caller already put the human's line in the transcript."""
        if self.session is None:
            raise ValueError("Press Start first.")
        if self.done or self.terminated:
            raise ValueError("This conversation has finished. Press New session to start another.")
        self.require_turn_available()
        text = (text or "").strip()
        if not text:
            raise ValueError("Pick a suggestion or type an instruction first.")
        for name in self.session.names:
            self.session.inbox[name].append(("Human", text))
        responders = self.team[1:] if len(self.team) > 1 else self.team
        new: list[tuple[str, str]] = [("Human", text)] if show_human else []
        try:
            if all(self._move(spec, new) for spec in responders):
                self.turn += 1
        except Exception:
            self._record(new)
            raise
        if not (self.done or self.terminated) and self.turn >= self.max_turns:
            # A human-led turn counts toward the limit like any other.
            self.terminated = f"Turn limit reached ({self.max_turns} turns)"
            new.append(("System", f"Turn limit reached ({self.max_turns} turns). "
                                  "Start a new session with a higher max turns to go further."))
        self._check_progress(new)
        self._record(new)
        return new

    def require_turn_available(self) -> None:
        """Refuse a human-led turn the run controls would refuse: while the
        run is paused, or once the turn limit is used up."""
        if self.paused:
            raise ValueError("This run is paused. Press Resume first.")
        if self.turn >= self.max_turns:
            raise ValueError("The turn limit has already been reached. "
                             "Press New session, or raise the limit there.")

    def guide(self, note: str) -> None:
        """A note every agent sees before its next move; shows in the chat now."""
        if self.session is None:
            raise ValueError("Press Start first.")
        note = (note or "").strip()
        if not note:
            raise ValueError("Type a note first.")
        for name in self.session.names:
            self.session.inbox[name].append(("Human", note))
        self._record([("Human", note)])
        store = self._store()
        if store is not None and self.session_id is not None:
            try:
                store.add_guidance(self.session_id, self.turn, note)
            finally:
                store.close()

    # ----- Phase 2: persistence, progress controls, recovery -------------------
    def _db_path(self) -> str:
        return self.db_path or str(
            Path(os.getenv("PLAYGROUND_DB", ROOT / "data" / "sessions.db")))

    def _store(self):
        """A short-lived SessionStore, or None when storage is unavailable."""
        if SessionStore is None:
            return None
        return SessionStore(self._db_path())

    def _save_new_session(self) -> None:
        store = None if self.abandoned else self._store()
        if store is None:
            return
        try:
            self.session_id = store.create_session(
                task_original=self.task_original,
                specified_task=self.specified_task,
                assistant_role=self.assistant_role, user_role=self.user_role,
                platform=self.platform_name, model_name=self.model_label,
                mode=self.mode, concise=self.concise, max_turns=self.max_turns,
                team_config=team_to_json(self.team), run_group=self.run_group)
        finally:
            store.close()

    def _record(self, entries: list) -> None:
        """Append entries to the transcript and, write-through, to the store,
        so the saved session on disk is always the current one. Once the
        user has left the session (see `abandoned`) nothing more is added."""
        if self.abandoned:
            return
        self.transcript.extend(entries)
        if self.session_id is None:
            return
        store = self._store()
        if store is None:
            return
        try:
            try:
                for who, text in entries:
                    store.append_message(self.session_id, who, text)
            except sqlite3.IntegrityError as exc:
                if "FOREIGN KEY" not in str(exc).upper():
                    raise
                # The session's row is gone: it was deleted from the saved
                # list (in another tab, say). Nothing more can be saved to
                # it, so take back what was just added and stop the run.
                if entries:
                    del self.transcript[-len(entries):]
                self.terminated = SESSION_DELETED
                raise ValueError(SESSION_DELETED) from None
            store.update_state(
                self.session_id, turn=self.turn,
                status="done" if self.done else
                       ("error" if self.failed else
                        "stopped" if self.terminated else "in_progress"))
        finally:
            store.close()

    def _call(self, fn):
        """One model call, retried on transient provider errors (Enhancement 3).
        Each retry leaves a System note in the transcript saying what happened."""
        if call_with_retry is None:
            return fn()

        def note(attempt, category, exc):
            self._record([("System",
                           f"The model call hit a {category.replace('_', ' ')} "
                           f"problem and is being retried "
                           f"(attempt {attempt + 1} of 3).")])

        return call_with_retry(fn, on_retry=note)

    def _check_progress(self, entries: list) -> None:
        """Run the local progress monitor over a finished turn and append any
        flags to the same entries, as Narrator progress checks (Enhancement 2)."""
        if self.monitor is None or self.session is None:
            return
        for flag in self.monitor.observe(self.turn, entries,
                                         user_role=self.session.lead,
                                         speakers=self.session.names):
            entries.append(("Narrator", flag.line()))

    # ----- the correctness screen ----------------------------------------------
    def _ask_with(self, system: str):
        """A function prompt -> answer text: one call on the run's selected
        model (the first agent's), holding the given instructions."""
        def ask(prompt: str) -> str:
            agent = ChatAgent(system_message=system, model=self.model)
            try:
                return reply_text(self._call(lambda: agent.step(prompt)))
            except Exception as exc:
                # This text is shown on the Correctness panel and saved with
                # the session: never with a key the provider quoted back.
                raise RuntimeError(mask_secrets(exc)) from None
        return ask

    def _on_stub(self) -> bool:
        return bool(self.team) and self.team[0].model == STUB_MODEL

    def _save_correctness(self) -> None:
        if self.session_id is None or self.abandoned:
            return
        store = self._store()
        if store is None:
            return
        try:
            store.set_correctness(
                self.session_id, checks=correctness.record_to_json(self.checks),
                results=correctness.results_to_json(self.check_results))
        finally:
            store.close()

    def make_checks(self) -> dict:
        """Write this run's correctness checks, from the effective task text
        only (the sharpened goal when sharpening ran, otherwise the task as
        typed), and save them with the session. Called after start() and
        before the first agent speaks. A failure leaves the run with no
        checks and a note; it never raises."""
        try:
            self.checks = correctness.make_checks(
                self.specified_task or self.task_original,
                None if self._on_stub() else self._ask_with(correctness.TEST_MAKER_SYSTEM),
                "sharpened goal" if self.specified_task else "task as typed")
            self.check_results = {}
            self._save_correctness()
        except Exception as exc:
            self.checks = dict(checks=[], dropped=[], source="",
                               note=f"The checks could not be written: {mask_secrets(exc)}")
        return self.checks

    def check_correctness(self) -> dict:
        """Check the deliverable (the working agent's last message) against
        the run's checks and save the results. Returns {} when the session
        has no checks. Never raises."""
        if not self.checks.get("checks"):
            return {}
        try:
            author, text = correctness.final_deliverable(
                self.transcript, [s.name for s in self.team])
            self.check_results = correctness.run_checks(
                self.checks["checks"], text,
                None if self._on_stub() else self._ask_with(correctness.JUDGE_SYSTEM),
                author)
            self._save_correctness()
        except Exception as exc:
            self.check_results = dict(results=[dict(
                name=c.get("name", ""), kind=c.get("kind", ""), status=correctness.FAILED,
                expected=correctness.expected_text(c), found="not evaluated", evidence="",
                reason=f"The checks could not be run: {mask_secrets(exc)}")
                for c in self.checks["checks"]], author="", checked_at="")
        return self.check_results

    def mark_failed(self, reason: str) -> None:
        """Record that this run ended in error (Feature 2): a System note in
        the transcript and the status 'error', so the dashboard can report
        the failure as the session's outcome."""
        self.failed = reason or "unknown error"
        self._record([("System", f"{FAILED_NOTE} {self.failed}")])

    def set_paused(self, paused: bool) -> None:
        """Pause or resume autonomous running (Enhancement 2)."""
        self.paused = bool(paused)
        self._record([("System", "Run paused by the human supervisor."
                       if self.paused else "Run resumed by the human supervisor.")])

    @classmethod
    def reopen(cls, session_id: int, db_path: str) -> "Playground":
        """Rebuild a Playground from a saved session (Enhancement 1): the task,
        team configuration (agents, roles, models), transcript, guidance, turn
        count, turn limit, and completion status come back from the store, and
        the agents' memories are rebuilt from the transcript so the run can
        continue. A session saved before Phase 3 has no team configuration and
        reopens as the two-agent team its role and model columns describe."""
        if SessionStore is None:
            raise ValueError("Session storage is unavailable.")
        store = SessionStore(db_path)
        try:
            data = store.get_session(session_id)
        finally:
            store.close()
        if data is None:
            raise ValueError(f"No saved session with id {session_id}.")

        pg = cls()
        pg.db_path = db_path
        specs = data.get("team") or default_team(
            data["assistant_role"], data["user_role"],
            STUB_MODEL if data["platform"] == "stub"
            else model_key(data["platform"], data["model_name"]))
        pg._build_team(specs)
        pg.task_original = data["task_original"]
        pg.specified_task = data["specified_task"]
        pg.concise = data["concise"]
        pg._make_session()
        pg.narrator = ChatAgent(system_message=NARRATOR_SYSTEM, model=pg.model)
        pg.turn = data["turn"]
        # The session's own turn limit, saved at start (Phase 2 grader
        # feedback: reopening used to fall back to the default 12 and lose a
        # custom limit). Rows saved before the column existed read as 12.
        pg.max_turns = max(1, int(data.get("max_turns") or 12))
        pg.done = data["status"] == "done"
        pg.terminated = ""
        pg.transcript = list(data["messages"])
        # How the run stood when it was saved comes back with it: a stopped
        # or failed run stays stopped or failed, and a paused one stays paused.
        system = [text for who, text in pg.transcript if who == "System"]
        if data["status"] == "error":
            failed = [t for t in system if t.startswith(FAILED_NOTE)]
            pg.failed = (failed[-1][len(FAILED_NOTE):].strip() if failed else "") or "unknown error"
            pg.terminated = f"{FAILED_NOTE} {pg.failed}"
        elif data["status"] == "stopped":
            reasons = [t for t in system if t.startswith("Turn limit reached")
                       or " stopped: " in t]
            pg.terminated = (reasons[-1].split(". Start a new session")[0] if reasons
                             else "The run was stopped before it was saved")
        elif data["status"] != "done":
            pauses = [t for t in system if t in ("Run paused by the human supervisor.",
                                                 "Run resumed by the human supervisor.")]
            pg.paused = bool(pauses) and pauses[-1].startswith("Run paused")
        pg.session_id = session_id
        # A session saved before the correctness screen has neither.
        pg.checks = correctness.record_from_json(data.get("correctness_checks") or "")
        pg.check_results = correctness.results_from_json(data.get("correctness_results") or "")
        pg.monitor = (ProgressMonitor(task_text=pg.specified_task or pg.task_original)
                      if ProgressMonitor is not None else None)
        pg._replay(data["messages"])
        return pg

    def _replay(self, messages: list) -> None:
        """Feed a restored transcript back into the agents' memories, the way
        a live run builds them: each agent's own line is recorded as its own,
        preceded by what it had been shown (its inbox at that point), and every
        line then lands in the other agents' inboxes. Whatever is still unseen
        at the end stays in the inboxes, exactly where a live run would have
        left it. The monitor is re-fed the agent messages, one turn at a time,
        so its flag history is rebuilt."""
        agents = self.session.agents
        for who, text in messages:
            if who in agents:
                agents[who].update_memory(
                    BaseMessage.make_user_message(role_name="Team",
                                                  content=self._prompt_for(who)),
                    OpenAIBackendRole.USER)
                self.session.inbox[who] = []
                agents[who].record_message(
                    BaseMessage.make_assistant_message(role_name=who, content=text))
                self.session.deliver(who, text)
            elif who == "Human":
                for name in self.session.names:
                    self.session.inbox[name].append(("Human", text))
        if self.monitor is not None:
            names = self.session.names
            agent_msgs = [(w, t) for w, t in messages if w in agents]
            for i in range(0, len(agent_msgs), len(names)):
                self.monitor.observe(i // len(names) + 1, agent_msgs[i:i + len(names)],
                                     user_role=self.session.lead, speakers=names)

    # ----- reporting -----------------------------------------------------------
    def team_line(self) -> str:
        """The team in run order, for prompts and the status strip."""
        return " -> ".join(s.name for s in self.team)

    def narrate(self, new_entries: list[tuple[str, str]]) -> str:
        """Ask the Narrator agent for its four-line plain-English summary of a
        burst (what just happened, whether it is going well, whether it is
        done, and a suggested nudge). The wording contract is NARRATOR_SYSTEM."""
        if self.narrator is None or not new_entries:
            return ""
        recent = "\n\n".join(f"{who}: {text}" for who, text in new_entries)
        prompt = (
            f"Goal: {self.specified_task or self.task_original}\n"
            f"The team, in the order they move: {self.team_line()} "
            f"({self.user_role} leads and decides when the task is done)\n"
            f"Turns so far: {self.turn}. Task declared done: {self.done}.\n\n"
            f"Most recent exchanges:\n{recent}"
        )
        return reply_text(self.narrator.step(prompt))

    def goal_markdown(self) -> str:
        """The session's goal panel as Markdown: model, original task, the
        sharpened task when it differs, the team, turn count, and status. The
        session screen shows the compact status_of() strip instead; this is
        the fuller form, kept from Phase 1's Goal panel."""
        if self.session is None:
            return "_No session yet. Type a task and press Start._"
        if self.done:
            status = "Done: the lead agent declared the task complete."
        elif self.terminated:
            status = f"Stopped: {self.terminated}"
        else:
            status = "In progress. Run more turns, or step in below."
        parts = [f"**Model:** {self.mode}", f"**Original task:** {self.task_original}"]
        if self.specified_task and self.specified_task != self.task_original:
            parts.append(f"**Sharpened by the task-specifier agent:** {self.specified_task}")
        parts += [
            f"**Team (run order):** {self.team_line()}. {self.user_role} leads; "
            f"each turn every agent moves once.",
            f"**Turns completed:** {self.turn} of at most {self.max_turns}",
            f"**Status:** {status}",
        ]
        return "\n\n".join(parts)


# When this process started. A hosted service keeps its session store on a disk
# that is cleared on every restart (a redeploy, an idle spin-down, a crash), so
# the sidebar shows this time: a page left open across a restart can still
# display a "Saved session #N" that the new process has never heard of.
SERVER_STARTED = datetime.now(timezone.utc).strftime("%H:%M UTC on %b %d")


# ----- Phase 3, Feature 2: evaluation data and comparison runs ----------------
# The metrics themselves are in evaluation.py. These functions are the part
# that needs the store and the session engine, and none of them needs Gradio.
COMPARISON_TURNS = 6    # the comparison runner's default turn limit per run


def load_metrics(db_path: str, limit: int = 200) -> list:
    """Metrics for the newest saved sessions, newest first."""
    if SessionStore is None:
        return []
    store = SessionStore(db_path)
    try:
        sessions = store.all_sessions(limit)
    finally:
        store.close()
    return all_metrics(sessions)


def _orchestrator_note(proposal) -> str:
    """The orchestrator's proposal as one plain transcript note."""
    if proposal.specialists:
        return "Orchestrator proposed this team. " + " ".join(proposal.reasons)
    if proposal.ok:
        return f"Orchestrator kept the core team. {proposal.note}"
    return ("Orchestrator could not propose a team, so the core team ran. "
            f"{proposal.note}")


def _save_failed_start(db_path: str, task: str, team: list, config, max_turns,
                       run_group: str, concise: bool, reason: str):
    """A run that failed before its session existed still leaves a saved
    session, so the dashboard can show the failure as that run's outcome."""
    if SessionStore is None:
        return None
    try:
        turns = parse_max_turns(max_turns)
    except TeamConfigError:
        turns = 0
    platform, name = (("stub", "STUB") if config.model == STUB_MODEL
                      else split_model_key(config.model))
    store = SessionStore(db_path)
    try:
        session_id = store.create_session(
            task_original=task, specified_task="",
            assistant_role=team[-1].name, user_role=team[0].name,
            platform=platform, model_name=name, mode=f"{name} via {platform}",
            concise=concise, max_turns=turns, team_config=team_to_json(team),
            run_group=run_group)
        store.append_message(session_id, "System", f"{FAILED_NOTE} {reason}")
        store.update_state(session_id, turn=0, status="error")
    finally:
        store.close()
    return session_id


def run_configuration(task: str, config, known: dict, db_path: str,
                      max_turns=COMPARISON_TURNS, run_group: str = "",
                      concise: bool = True, on_step=None):
    """Run one configuration of a comparison to its end, through the same
    engine as any session, and return the saved session's id.

    `config` is an evaluation.RunConfig: the core pair or the orchestrator's
    team for this task, with every agent on `config.model`. The task is run
    as typed (no sharpening step, which would reword it differently for each
    run) and without the Narrator or the suggestion cards, so the two runs of
    a comparison differ only in their configuration. `on_step(pg)` is called
    before each turn. This never raises: a failure, at start or part-way, is
    recorded as the session's outcome."""
    task = (task or "").strip()
    pg = Playground()
    pg.db_path = db_path
    pg.run_group = run_group
    team = default_team("Expert Assistant", "Task Owner", config.model)
    try:
        choice = known.get(config.model)
        if choice is None:
            raise ValueError(f"The model '{config.model}' is not one this app knows.")
        note = ""
        if config.team == ORCHESTRATED_TEAM:
            ask = None
            if not choice.stub:
                model, _ = make_model(choice.platform, choice.model_name)
                ask = chat_agent_ask(model)
            # Only this run's model is offered, so every agent stays on it.
            proposal = propose_team(task, team, {config.model: choice}, config.model, ask)
            team, note = proposal.team, _orchestrator_note(proposal)
        pg.start(task, team=team, max_turns=max_turns, specify=False, concise=concise,
                 known=known)
        if note:
            pg._record([("System", note)])
        while not (pg.done or pg.terminated):
            if on_step is not None:
                on_step(pg)
            if not pg.run_turns(1):
                break
    except Exception as exc:
        reason = friendly(exc)
        if pg.session_id is None:
            return _save_failed_start(db_path, task, team, config, max_turns,
                                      run_group, concise, reason)
        pg.mark_failed(reason)
    return pg.session_id


def run_comparison(task: str, configs: list, known: dict, db_path: str,
                   max_turns=COMPARISON_TURNS, on_progress=None) -> tuple[str, list]:
    """Run the same task under each configuration, one after the other, and
    return (the tag both sessions carry, their session ids in order). Raises
    ValueError before anything runs if the task is empty or the turn limit is
    not a positive number; after that a failing run does not stop the next."""
    task = (task or "").strip()
    if not task:
        raise ValueError("Type a task first.")
    turns = parse_max_turns(max_turns)
    tag = comparison_tag()
    ids = []
    for index, config in enumerate(configs):
        ids.append(run_configuration(
            task, config, known, db_path, turns, tag,
            on_step=(lambda pg, i=index: on_progress(i, pg)) if on_progress else None))
    return tag, ids



# System notes in the transcript that report a failure start with one of these.
# They are shown in red; every other note keeps its ordinary appearance.
FAILURE_NOTES = ("Narrator unavailable:", "Could not suggest next moves:", FAILED_NOTE)

# The page background: a stock photograph kept in the repo and served by this
# app itself (never hotlinked). Gradio serves a local file only from a folder
# named in launch(allowed_paths=...), at /gradio_api/file=<absolute path>, so
# the folder is listed in ALLOWED_PATHS and the CSS points at that route.
# Photo: "macro photography of black circuit board" by Alexandre Debieve, from
# Unsplash (Unsplash License). See the README for the page URL.
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
BACKGROUND_FILE = ASSETS_DIR / "background.jpg"
ALLOWED_PATHS = [str(ASSETS_DIR)]
BACKGROUND_URL = "/gradio_api/file=" + BACKGROUND_FILE.as_posix()
# The photo sits behind everything, under a dark overlay. The app's content
# keeps a solid surface (the theme's own page colour) so every control and
# transcript reads exactly as before; the photo shows around that column.
BACKGROUND_CSS = (
    "body, gradio-app {background: linear-gradient(rgba(15, 23, 42, 0.62), "
    f"rgba(15, 23, 42, 0.78)), url('{BACKGROUND_URL}') center / cover no-repeat fixed "
    "#0f172a !important}\n"
    ".gradio-container {background: var(--body-background-fill) !important; "
    "border-radius: 14px; box-shadow: 0 10px 40px rgba(0, 0, 0, 0.45); "
    "margin-top: 18px !important; margin-bottom: 18px !important; "
    "min-height: calc(100vh - 36px) !important}\n"
)

# Page script, run once when the app loads: a click anywhere outside the open
# sidebar closes it. It presses the sidebar's own toggle button, so the
# component's state stays the one source of truth and its open and close
# controls work as before; a click inside the sidebar is left alone. The
# listener is on the document, so it covers both tabs, and it runs in the
# capture phase, before the click can redraw what was clicked.
SIDEBAR_JS = """
() => {
    if (window.__sidebarOutsideClick) { return; }
    window.__sidebarOutsideClick = true;
    document.addEventListener("click", (event) => {
        const sidebar = document.querySelector(".sidebar.open");
        if (!sidebar || !(event.target instanceof Element)) { return; }
        if (event.target.closest(".sidebar")) { return; }
        const toggle = sidebar.querySelector(".toggle-button");
        if (toggle) { toggle.click(); }
    }, true);
}
"""

# Everything the page runs at load: the sidebar's outside click and the
# activity indicator's once-a-second tick (activity.INDICATOR_JS).
PAGE_JS = "() => { (%s)(); (%s)(); }" % (SIDEBAR_JS.strip(), activity.INDICATOR_JS.strip())

# Page CSS. It hides Gradio's footer, centers the page in a readable column,
# and makes failure text red: the app's own failure messages (error_text) and
# the text of Gradio's error pop-ups (gr.Error), not its warnings or notices.
PAGE_CSS = (
    "footer {display: none !important}\n"
    ".gradio-container {max-width: 1040px !important; margin: 0 auto !important}\n"
    + BACKGROUND_CSS +
    ".activity {margin: 2px 0}"
    ".activity-timer {font-variant-numeric: tabular-nums}"
    ".activity-note {opacity: 0.75; font-size: 0.9em}"
    ".correctness-table {border-collapse: collapse; width: 100%; font-size: 0.9rem}"
    ".correctness-table th, .correctness-table td {border-bottom: 1px solid "
    "var(--border-color-primary); padding: 4px 8px; text-align: left; vertical-align: top}"
    ".correctness-under td {border-bottom: 1px solid var(--border-color-primary)}"
    ".eval-wrap {overflow-x: auto}"
    ".eval-table {border-collapse: collapse; width: 100%; font-size: 0.85rem}"
    ".eval-table th, .eval-table td {border: 1px solid var(--border-color-primary); "
    "padding: 4px 8px; text-align: left; vertical-align: top}"
    f".{ERROR_CLASS}, .{ERROR_CLASS} * {{color: {ERROR_COLOR} !important}}\n"
    ".toast-body.error .toast-title, .toast-body.error .toast-message-text, "
    f".toast-body.error .toast-message-text * {{color: {ERROR_COLOR} !important}}"
)


# Text typed by a person or written by a model is shown through Markdown
# components, which would treat an HTML tag in it as markup: the tag would
# vanish from the page (or draw an image) instead of being read. literal()
# keeps such text readable as typed: outside code spans and fenced code,
# the "<" that opens a tag is written as an entity. Everything else, the
# Markdown included, is left alone.
_CODE_PARTS = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)
_TAG_OPEN = re.compile(r"<(?=[A-Za-z/!?])")


def literal(text) -> str:
    """`text` with HTML tags made visible as text rather than rendered."""
    parts = _CODE_PARTS.split(str(text))
    return "".join(part if i % 2 else _TAG_OPEN.sub("&lt;", part)
                   for i, part in enumerate(parts))


def to_chat_messages(entries: list[tuple[str, str]], assistant_role: str,
                     right=None) -> list[dict]:
    """Map transcript entries onto a two-sided chat. `right` names the
    speakers shown on the right (the agents answering the lead); without it
    only `assistant_role` is. Everyone else (the lead, the human, the
    Narrator, System) is on the left, each labelled."""
    right = {assistant_role} if right is None else set(right)
    out = []
    for who, text in entries:
        side = "assistant" if who in right else "user"
        label = literal({"Human": "You", "System": "System", "Narrator": "Narrator"}.get(who, who))
        text = literal(text)
        if who == "System" and text.startswith(FAILURE_NOTES):
            text = error_text(text)
        out.append({"role": side, "content": f"**{label}**\n\n{text}"})
    return out


def build_ui(default_platform: str | None = None, default_model: str | None = None,
             default_stub: bool = False):
    import gradio as gr
    from html import escape

    # ----- Phase 3: the models an agent can be given, and the default team -----
    # The choices are exactly the models model_config knows (every provider's
    # default model, the deployment's own MODEL_NAME or --model, and the
    # larger paid models, and the offline stub). The label says when a choice
    # is free and when it draws on paid credits. The default is unchanged by
    # the larger models: it is still the deployment's own model
    # (openrouter/free on the hosted app). A choice whose API key is not set says so in its label;
    # picking it is caught by the preflight check at Start.
    env_platform = (default_platform or os.getenv("MODEL_PLATFORM") or "openai").lower()
    env_model = (default_model or os.getenv("MODEL_NAME")
                 or PLATFORMS.get(env_platform, (None, None))[1])
    choices = known_models(
        PLATFORMS, extra=((env_platform, env_model),) if env_model else ())
    default_key = (STUB_MODEL if default_stub or not env_model
                   else model_key(env_platform, env_model))

    def _has_key(choice):
        return choice.key_var is None or bool(os.getenv(choice.key_var, "").strip())

    model_choices = [(c.panel_label + ("" if _has_key(c) else "  (API key not set)"), c.key)
                     for c in choices.values()]
    model_labels = {c.key: c.label for c in choices.values()}
    M = MAX_AGENTS
    # The label of the one fold on the setup screen that holds the team panel.
    SETTINGS_LABEL = "Settings: team, models, max turns, and run options"
    default_rows = [dict(name=s.name, role=s.role, model=s.model)
                    for s in default_team("Expert Assistant", "Task Owner", default_key)]

    # One Playground per browser session (gr.State deep-copies the default for
    # each visitor), so people sharing a hosted deployment do not see or steer
    # each other's conversations. Every callback receives it and hands it back.
    # Progress labels are sent without a fraction. Gradio prints a label and
    # its percentage joined by a bare "-", which reads as a negative number
    # ("... -25.0%"), and draws a bar over the output; the label alone says
    # what is happening, and the activity line carries the rest.
    def _chat(pg):
        """The whole transcript as chat messages, ready for the Chatbot."""
        names = [s.name for s in pg.team]
        return to_chat_messages(pg.transcript, pg.assistant_role,
                                right=names[1:] if len(names) > 1 else names)

    def status_of(pg):
        """One strip above the chat: goal, the team, turn count, state."""
        if pg.session is None:
            return ""
        if pg.done:
            badge = "**Done**: the task was declared complete"
        elif pg.terminated:
            badge = f"**Stopped**: {literal(pg.terminated)}"
        elif pg.paused:
            badge = "**Paused** by you"
        else:
            badge = "In progress"
        goal = literal(pg.specified_task or pg.task_original)
        team = " → ".join(f"**{literal(s.name)}**" for s in pg.team)
        strip = (
            f"**Goal:** {goal}\n\n"
            f"**Team:** {team} &nbsp;·&nbsp; "
            f"Turn {pg.turn} &nbsp;·&nbsp; {badge} &nbsp;·&nbsp; <small>{literal(pg.mode)}</small>"
        )
        if pg.specified_task and pg.specified_task != pg.task_original:
            strip += f"\n\n**You asked:** {literal(pg.task_original)}"
        phase2 = f"Turn limit: {pg.max_turns}"
        if pg.monitor is not None:
            phase2 += f" &nbsp;·&nbsp; {literal(pg.monitor.summary_line())}"
        if pg.session_id is not None:
            phase2 += f" &nbsp;·&nbsp; Saved session #{pg.session_id}"
        strip += f"\n\n<small>{phase2}</small>"
        return strip + "\n\n" + activity_of(pg)

    def activity_of(pg):
        """The live activity indicator for this run, from its real state now."""
        return activity.indicator_html(
            busy=pg.busy, elapsed=pg.busy_seconds(), has_session=pg.session is not None,
            done=pg.done, terminated=pg.terminated, paused=pg.paused,
            failure=pg.last_error, turn=pg.turn, live=True,
            error_color=ERROR_COLOR, error_class=ERROR_CLASS)

    def working_line(what):
        """A one-off indicator for a call that is about to run."""
        return activity.indicator_html(busy=what, elapsed=0)

    def correctness_of(pg):
        """The Correctness panel for this run, from what it holds now."""
        return correctness.panel_html(pg.checks, pg.check_results, ERROR_COLOR, ERROR_CLASS)

    def check_at_end(pg):
        """Steps for a handler: when the run has just ended and has checks,
        check the deliverable against them."""
        if (pg.done or pg.terminated) and pg.checks.get("checks"):
            pg.busy = activity.CHECKING
            yield view(pg)
            pg.check_correctness()

    def on_correctness_tick(pg):
        """The page re-reads the Correctness panel with the activity
        indicator, so it shows the checks as pending during a run and the
        report once the run ends. An unchanged panel is not redrawn (a
        redraw would drop a text selection), except now and then, in case
        an earlier update never reached the page."""
        html = correctness_of(pg)
        drawn, ticks = pg.__dict__.get("_panel_drawn"), pg.__dict__.get("_panel_ticks", 0)
        if html == drawn and ticks < 10:
            pg.__dict__["_panel_ticks"] = ticks + 1
            return gr.skip()
        pg.__dict__["_panel_drawn"], pg.__dict__["_panel_ticks"] = html, 0
        return html

    def on_correctness(pg):
        """The Check correctness button: check the deliverable as it stands
        against this session's checks, again."""
        if pg.session is None:
            raise gr.Error("Start a task first.")
        if pg.busy:
            gr.Warning("The agents are still working. Wait for this step to finish, then check.")
            yield correctness_of(pg)
            return
        if not pg.checks.get("checks"):
            gr.Warning("This session has no correctness checks. They are written from the "
                       "task when a session starts; sessions saved before that have none.")
            yield correctness_of(pg)
            return
        author, text = correctness.final_deliverable(pg.transcript, [s.name for s in pg.team])
        if not text:
            gr.Warning(f"{author} has not produced a deliverable to check yet.")
            yield correctness_of(pg)
            return
        yield from settle(pg, correctness_steps(pg))

    def correctness_steps(pg):
        pg.busy = activity.CHECKING
        yield correctness_of(pg)
        pg.check_correctness()
        pg.busy = ""
        yield correctness_of(pg)

    def settle(pg, steps):
        """Run a handler's steps. However they end (finished, failed, or cut
        off), nothing is left marked as in flight afterwards. If the user
        leaves the session while they run (New session, Open selected, or
        Delete), the steps end at their next screen update and that update
        is not sent: the page now shows something else, and the state must
        stay the session the user moved to."""
        try:
            for update in steps:
                if pg.abandoned:
                    steps.close()
                    return
                yield update
        except Exception:
            if not pg.abandoned:
                raise
        finally:
            pg.busy = ""

    def leave(pg):
        """The user is moving off this session. A step still in flight for it
        (a run, a guided turn, the setup) stops at its next checkpoint and
        saves nothing more; see Playground.abandoned and settle()."""
        if isinstance(pg, Playground):
            pg.abandoned = True

    def on_tick(pg):
        """The page asks every few seconds what this run is really doing."""
        if pg.session is None and not pg.busy:
            return gr.skip()
        return status_of(pg)

    def diagram_of(pg):
        """The running session's own workflow diagram and team details,
        drawn from the configuration the session was started (or reopened)
        with."""
        if pg.session is None or not pg.team:
            return ""
        details = "".join(
            f"<li><b>{i}. {escape(s.name)}</b> &nbsp;·&nbsp; "
            f"<i>{escape(model_labels.get(s.model, s.model))}</i><br>{escape(s.role)}</li>"
            for i, s in enumerate(pg.team, 1))
        return (workflow_svg(pg.team, pg.max_turns, model_labels,
                             model_labels.get(pg.team[0].model, pg.team[0].model))
                + f'<ul style="margin:10px 0 0 18px;font-size:13px">{details}</ul>')

    # ----- Phase 3: the team panel ----------------------------------------------
    # The panel is MAX_AGENTS rows of (name, role, model); `team_n` says how
    # many are in use, and the unused rows are hidden. Every handler reads the
    # rows back into a list of agents, in the order shown, which is the run
    # order.
    def read_rows(n, flat):
        n = max(0, min(int(n or 0), M))
        return [dict(name=flat[i] or "", role=flat[M + i] or "", model=flat[2 * M + i] or "")
                for i in range(n)]

    def panel(agents):
        """Updates for panel_out: the count, row visibility, and every field."""
        n = len(agents)
        pad = list(agents) + [dict(name="", role="", model=default_key)] * (M - n)
        return ([n] + [gr.update(visible=i < n) for i in range(M)]
                + [gr.update(value=a["name"]) for a in pad]
                + [gr.update(value=a["role"]) for a in pad]
                + [gr.update(value=a["model"]) for a in pad])

    def draw(n, *fields):
        """Redraw the diagram and the one-line verdict from the panel as it
        stands. Called on every edit, so the diagram always shows the
        configuration a run would use."""
        *flat, turns = fields
        agents = read_rows(n, flat)
        try:
            shown_turns = parse_max_turns(turns)
        except TeamConfigError:
            shown_turns = None
        try:
            specs, limit = validate_team(agents, turns, choices)
            verdict = (f"**Team ready:** {len(specs)} agent{'s' if len(specs) != 1 else ''}, "
                       f"up to {limit} turns. Run order: "
                       + " → ".join(literal(s.name) for s in specs)
                       + ". <small>Change the team under Settings.</small>")
        except TeamConfigError as exc:
            verdict = (error_text(f"**Fix before starting:** {literal(exc)}")
                       + " <small>Open Settings to fix it.</small>")
        narrator = model_labels.get(agents[0]["model"], agents[0]["model"]) if agents else ""
        return workflow_svg(agents, shown_turns, model_labels, narrator), verdict

    PREFLIGHT_STALE = ("<small>The team changed after this check was run. Press **Check team "
                       "and model setup** again to check the team as it is now.</small>")

    def stale_preflight(shown):
        """The preflight text describes the team it was run on. When the
        team's agents or models change, say the result is out of date
        rather than leave it looking current."""
        return PREFLIGHT_STALE if (shown or "").strip() else shown

    def on_add(n, *flat):
        agents = read_rows(n, flat)
        if len(agents) >= M:
            gr.Warning(f"A team can have at most {M} agents.")
            return panel(agents)
        taken = {a["name"].strip().lower() for a in agents}
        number = next(k for k in range(len(agents) + 1, 2 * M + 2)
                      if f"agent {k}" not in taken)
        agents.append(dict(name=f"Agent {number}", role="",
                           model=agents[-1]["model"] if agents else default_key))
        return panel(agents)

    def make_remove(i):
        def on_remove(n, *flat):
            agents = read_rows(n, flat)
            if i < len(agents):
                del agents[i]
            return panel(agents)
        return on_remove

    def on_orchestrate(task, n, *flat):
        """The 'Suggest a team for this task' button. The orchestrator reads
        the task and proposes specialists to add to the core pair; the rows
        are filled with the core pair plus the specialists that passed its
        checks, and its reasons are shown as the panel message. Nothing
        starts: the user edits or removes rows, then presses Start. This
        handler never raises; a failure is reported in the message and the
        core pair is kept."""
        agents = read_rows(n, flat)
        if not (task or "").strip():
            return (*panel(agents),
                    "**Orchestrator:** type the task in the box above first, "
                    "then ask for a team.")
        key = agents[0]["model"] if agents and agents[0]["model"] in choices else default_key
        choice = choices[key]
        core = default_team("Expert Assistant", "Task Owner", key)
        # A specialist may be given any model that can actually run here: the
        # session's selected model, and the others whose API key is set.
        usable = {k: c for k, c in choices.items() if k == key or _has_key(c)}
        ask = None                      # the offline stub: orchestrator.stub_answer
        if not choice.stub:
            try:
                model, _ = make_model(choice.platform, choice.model_name)
                ask = chat_agent_ask(model)
            except Exception as exc:
                return (*panel([dict(name=s.name, role=s.role, model=s.model) for s in core]),
                        error_text("**Orchestrator:** no proposal could be made, so the "
                                   f"core team was kept. {friendly(exc)}"))
        proposal = propose_team(task, core, usable, key, ask)
        message = proposal.message()
        if ask is None:
            # On the stub no model read the task; say what proposed the team.
            message += "\n\n<small>" + STUB_ORCHESTRATOR_NOTE + "</small>"
        return (*panel([dict(name=s.name, role=s.role, model=s.model) for s in proposal.team]),
                message)

    def collect(n, *flat):
        """The panel's rows as the team configuration Start will run."""
        return read_rows(n, flat)

    # ----- the three cards: suggested next moves for the human -----------------
    def cards_of(pg):
        """Button updates for the three cards; hidden when there is nothing to choose."""
        if pg.session is None or pg.done or pg.terminated or len(pg.cards) < 3:
            return [gr.update(value="", visible=False)] * 3
        return [gr.update(value=c, visible=True) for c in pg.cards[:3]]

    def refresh_cards(pg):
        """Refill the three suggestion cards. A failure is not fatal: it is
        recorded as a System line and the cards stay hidden."""
        try:
            pg.suggest_next()
        except Exception as exc:
            pg.cards = []
            pg._record([("System", f"Could not suggest next moves: {friendly(exc)}")])

    def view(pg):
        """The tuple nearly every session-screen handler returns: the state,
        the status strip, the chat, and the three card updates, matching
        view_out below."""
        return (pg, status_of(pg), _chat(pg), *cards_of(pg))

    # The cards in their hidden state, for handlers whose output list
    # includes the card buttons but has nothing to offer yet.
    hidden_cards = [gr.update(value="", visible=False)] * 3

    def screen(pg, cards=None):
        """The session screen for start_outputs: state, setup hidden, session
        shown, status, chat, this session's workflow diagram, the cards."""
        return (pg, gr.update(visible=False), gr.update(visible=True),
                status_of(pg), _chat(pg), diagram_of(pg),
                *(hidden_cards if cards is None else cards))

    def on_start(pg, task, agents, specify, concise, max_turns,
                 agent_mode=False, progress=gr.Progress()):
        if pg.abandoned:
            pg = Playground()       # a session that was left is never reused
        yield from settle(pg, start_steps(pg, task, agents, specify, concise, max_turns,
                                          agent_mode, progress))

    def start_steps(pg, task, agents, specify, concise, max_turns, agent_mode, progress):
        """Generator: check the team first, then switch screens at once so the tap
        visibly did something (setup can take a minute on free models), fill in the
        real state, then offer the first cards. `agents` is the team panel's
        configuration; the session runs exactly that team."""
        if not (task or "").strip():
            raise gr.Error("Type a task first.")
        try:
            validate_team(agents, max_turns, choices)
        except TeamConfigError as exc:
            raise gr.Error(f"Cannot start: {literal(exc)}")
        progress(None, desc="Setting up the session...")
        pg.busy = activity.SETTING_UP
        yield (pg, gr.update(visible=False), gr.update(visible=True), activity_of(pg),
               [{"role": "user", "content": "**System**\n\nStarting..."}], "", *hidden_cards)
        try:
            pg.start(task, specify=specify, concise=concise, max_turns=max_turns,
                     team=agents, known=choices)
        except Exception as exc:
            # Back to the setup screen with the message, so the user can fix and retry.
            pg.busy = ""
            yield (pg, gr.update(visible=True), gr.update(visible=False), "", [], "", *hidden_cards)
            raise gr.Error(f"Could not start: {friendly(exc)}")
        others = [s.name for s in pg.team[1:]]
        pg._record([(
            "System",
            f"Session started. Team, in run order: {pg.team_line()}. "
            + (f"**{pg.user_role}** leads; you can give the instructions yourself, or let "
               f"the team run on its own." if others else
               "You can instruct it yourself, or let it run on its own."),
        )])
        # The correctness checks are written now, from the task alone, before
        # any agent has spoken. A failure here leaves the run without checks.
        pg.busy = activity.WRITING_CHECKS
        yield screen(pg)
        pg.make_checks()
        pg.busy = ("Handing over to the team" if agent_mode
                   else "Thinking of your first suggested moves")
        yield screen(pg)
        if agent_mode:
            # Agent mode: no suggested moves, no waiting for the human. The same
            # burst the run buttons drive, for every remaining turn, adapted to
            # this handler's wider output set.
            pg.cards = []
            if not (pg.done or pg.terminated):
                remaining = pg.max_turns - pg.turn
                if remaining > 0:
                    for pg_, _st, _ch, *cs in run_steps(pg, remaining, progress):
                        yield screen(pg_, cs)
            return
        refresh_cards(pg)
        pg.busy = ""
        progress(None, desc="Ready")
        yield screen(pg, cards_of(pg))

    def run(pg, n, progress=gr.Progress()):
        yield from settle(pg, run_steps(pg, n, progress))

    def run_steps(pg, n, progress):
        """Autonomous burst: the configured team runs on its own. The status strip
        says what is happening throughout, the chat updates after every turn, the
        Narrator sums up the burst, then fresh cards are offered to the human."""
        if pg.session is None:
            raise gr.Error("Start a task first.")
        if pg.done or pg.terminated:
            raise gr.Error("This conversation has finished. Press New session to start another.")
        if pg.paused:
            raise gr.Error("This run is paused. Press Resume first.")
        pg.cards = []                      # hide the cards while the agents work
        burst = []
        for i in range(n):
            pg.busy = f"The team is taking turn {pg.turn + 1}"
            progress(None, desc=f"Working on turn {i + 1} of {n}...")
            yield view(pg)
            try:
                new = pg.run_turns(1)
            except Exception as exc:
                pg.busy = ""
                pg.last_error = friendly(exc)
                raise gr.Error(friendly(exc))
            if not new:
                break
            burst += new
            yield view(pg)
            if pg.done or pg.terminated:
                break
        yield from check_at_end(pg)
        if burst:
            pg.busy = activity.NARRATOR
            yield view(pg)
            try:
                pg._record([("Narrator", pg.narrate(burst))])
            except Exception as exc:
                # The run itself is unaffected: its transcript is already
                # saved and its correctness report already written.
                why = ("the model returned no summary this time."
                       if str(exc) == EMPTY_REPLY else friendly(exc))
                pg._record([("System", f"Narrator unavailable: {why} "
                                       "The run and its transcript are saved as usual.")])
            yield view(pg)
        if not (pg.done or pg.terminated):
            pg.busy = activity.SUGGESTING
            yield view(pg)
            refresh_cards(pg)
        pg.busy = ""
        progress(None, desc="Done")
        yield view(pg)

    def on_run_all(pg, progress=gr.Progress()):
        """Agent mode mid-session: every remaining turn up to the limit, no human input."""
        if pg.session is not None and not (pg.done or pg.terminated) \
                and pg.turn >= pg.max_turns:
            raise gr.Error("The turn limit has already been reached. "
                           "Press New session, or raise the limit there.")
        yield from run(pg, max(1, pg.max_turns - pg.turn), progress)

    def guided(pg, text, progress=gr.Progress()):
        yield from settle(pg, guided_steps(pg, text, progress))

    def guided_steps(pg, text, progress):
        """One human-led turn: show the instruction, get the team's answer, offer new cards."""
        if pg.session is None:
            raise gr.Error("Start a task first.")
        if pg.done or pg.terminated:
            raise gr.Error("This conversation has finished. Press New session to start another.")
        try:
            # Paused, or the turn limit is used up: refused before the
            # instruction is shown or saved. A refusal is not a failed
            # step, so the activity line keeps saying paused or stopped.
            pg.require_turn_available()
        except ValueError as exc:
            raise gr.Error(str(exc))
        try:
            # A session deleted elsewhere is refused when its first line
            # cannot be saved.
            pg.cards = []
            pg._record([("Human", text.strip())])
        except ValueError as exc:
            pg.last_error = str(exc)
            raise gr.Error(str(exc))
        pg.busy = "The team is answering your instruction"
        progress(None, desc="The team is answering...")
        yield view(pg)
        try:
            pg.instruct(text, show_human=False)
        except Exception as exc:
            pg.busy = ""
            pg.last_error = friendly(exc)
            raise gr.Error(friendly(exc))
        yield view(pg)
        yield from check_at_end(pg)
        pg.busy = activity.SUGGESTING
        yield view(pg)
        refresh_cards(pg)
        pg.busy = ""
        progress(None, desc="Done")
        yield view(pg)

    def make_card_handler(i):
        """Build the click handler for card i: a card is just a pre-written
        instruction, so clicking one runs the same guided turn as typing it."""
        def on_card(pg, progress=gr.Progress()):
            if pg.session is None or len(pg.cards) <= i:
                raise gr.Error("Start a task first.")
            yield from guided(pg, pg.cards[i], progress)
        return on_card

    def on_send(pg, text, how, progress=gr.Progress()):
        """The message box's Send button (and Enter in the box). Three paths:
        while a run is busy, or with an empty box, it warns gently and changes
        nothing (a red error here punished what is usually a stray tap on a
        phone); 'Note for all agents' queues guidance for the next turn;
        anything else runs one guided turn and clears the box."""
        if pg.session is None:
            raise gr.Error("Start a task first.")
        if pg.busy:
            gr.Warning("The agents are still working. Wait for this step to finish, then send.")
            yield (pg, status_of(pg), _chat(pg), text, *cards_of(pg))
            return
        if not (text or "").strip():
            gr.Warning("Type a message first, or use the turn buttons below.")
            yield (pg, status_of(pg), _chat(pg), text, *cards_of(pg))
            return
        if (how or "").startswith("Note"):
            try:
                pg.guide(text)
            except Exception as exc:
                raise gr.Error(str(exc))
            pg._record([("System", "Noted. Every agent will see this before its next move.")])
            yield (pg, status_of(pg), _chat(pg), "", *cards_of(pg))
            return
        for pg_, st, ch, *cs in guided(pg, text, progress):
            yield (pg_, st, ch, "", *cs)

    def on_reset(pg=None):
        """Fresh Playground and a cleared task. The team panel is left as it
        is, so the next session can reuse or adjust the same team. `pg` is
        the session being left: a step still in flight for it stops there."""
        leave(pg)
        return (Playground(), gr.update(visible=True), gr.update(visible=False), "", [],
                "", "", *hidden_cards)

    def on_new_session(pg=None):
        """The sidebar's New session button: the same fresh start as the session
        screen's own button, plus clearing the sidebar selection. It also closes
        the sidebar and leaves a toast: on a phone the sidebar is a drawer lying
        over the page, so without those two signals the click looked like a
        no-op even though the setup screen had already changed behind it."""
        gr.Info("New session started. The setup screen is ready for a new task.")
        # The list update must carry the choices as well as the cleared
        # selection: a bare value update made the frontend drop the choices,
        # and the saved list rendered empty until the app was restarted.
        listed = gr.update(choices=saved_choices(), value=None)
        return (*on_reset(pg), listed, gr.update(open=False))

    # ----- Phase 2 handlers: preflight, saved sessions, pause/resume -----------
    db_path = str(Path(os.getenv("PLAYGROUND_DB", ROOT / "data" / "sessions.db")))

    def saved_choices():
        """The sidebar list as (label, session id) pairs, newest first. The
        label is what a person scans: id, date, the task as typed, the turn
        count, and the status; the id is the value the handlers receive."""
        if SessionStore is None:
            return []
        store = SessionStore(db_path)
        try:
            rows = store.list_sessions()
        finally:
            store.close()
        return [(f"#{r['session_id']} · {r['created_at'][:16].replace('T', ' ')} · "
                 f"{r['task_original'][:45]} · turn {r['turn']} · {r['status']}",
                 r["session_id"]) for r in rows]

    def on_check(n, *fields):
        """The preflight button: validate the team panel, then, for every
        model the team uses, the provider, model, and key (and that the model
        object constructs), before anyone presses Start (Enhancement 3)."""
        *flat, turns = fields
        try:
            specs, _ = validate_team(read_rows(n, flat), turns, choices)
        except TeamConfigError as exc:
            return ("**Team configuration**\n"
                    f"- {error_text('Needs attention. ' + literal(exc))}\n"
                    + error_text("**Fix the item above before starting.**"))
        if run_preflight is None:
            return "Model setup checks are unavailable in this copy of the app."
        blocks = []
        for key in dict.fromkeys(s.model for s in specs):
            choice = choices[key]
            users = ", ".join(literal(s.name) for s in specs if s.model == key)
            result = run_preflight(
                PLATFORMS, choice.platform, choice.model_name, choice.stub,
                create=lambda p, m: build_model(ModelFactory.create, p, m))
            blocks.append(f"**{choice.label}** (used by {users})\n\n{result.render()}")
        return "\n\n".join(blocks)

    def on_refresh():
        """Reload the sidebar list from the store. Chained after every event
        that can change a session, so turn counts and statuses stay current."""
        return gr.update(choices=saved_choices())

    def on_open_selected(pg, session_id):
        """The sidebar's Open selected button. Selecting an entry in the list
        only marks it now; opening is this separate step, so a session can be
        selected for deletion without being opened first."""
        if session_id is None:
            gr.Warning("Pick a saved session in the list first, then press Open.")
            yield (pg, gr.update(), gr.update(), status_of(pg), _chat(pg),
                   gr.update(), *cards_of(pg), gr.update())
            return
        yield from on_reopen(pg, session_id)

    def on_reopen(pg, session_id):
        if session_id is None:
            raise gr.Error("Pick a saved session first.")
        try:
            pg2 = Playground.reopen(int(session_id), db_path)
        except Exception as exc:
            raise gr.Error(f"Could not reopen: {friendly(exc)}")
        # Shown in the chat but not written into the saved history: it is a note
        # about this viewing, not part of the conversation, and keeping it out of
        # the store means reopening the same session twice can never duplicate it.
        pg2.transcript.append(("System", f"Session #{int(session_id)} reopened from its "
                                         "saved history. The task, team configuration, "
                                         "transcript, and max turns were restored."))
        # The session being left: a run still in flight for it stops here,
        # so it cannot write over the page that now shows the reopened one.
        leave(pg)
        yield (*screen(pg2), gr.update(open=False))
        if not (pg2.done or pg2.terminated):
            refresh_cards(pg2)
            if pg2.abandoned:
                return
            yield (*screen(pg2, cards_of(pg2)), gr.update(open=False))

    def on_delete(pg, session_id):
        """Delete the sidebar's selected session from the store for good. If the
        deleted session is the one on screen, the app goes back to a fresh setup;
        otherwise the current view is left exactly as it was."""
        keep = (pg, gr.update(), gr.update(), status_of(pg), _chat(pg),
                gr.update(), gr.update(), *cards_of(pg))
        if session_id is None:
            gr.Warning("Pick a saved session in the list first, then press Delete.")
            return (*keep, gr.update(), gr.update())
        sid = int(session_id)
        if SessionStore is not None:
            store = SessionStore(db_path)
            try:
                store.delete_session(sid)
            finally:
                store.close()
        gr.Info(f"Session #{sid} deleted.")
        refreshed = gr.update(choices=saved_choices(), value=None)
        if pg.session_id == sid:
            return (*on_reset(pg), refreshed, gr.update(open=False))
        # The view did not change, so leave the panel open: the user can see
        # the entry is gone and act on another session without reopening it.
        return (*keep, refreshed, gr.update())

    def on_pause(pg):
        """Pause button: autonomous runs stop after the current turn."""
        if pg.session is None:
            raise gr.Error("Start a task first.")
        pg.set_paused(True)
        return view(pg)

    def on_resume(pg):
        """Resume button: clears the pause so the run buttons work again."""
        if pg.session is None:
            raise gr.Error("Start a task first.")
        pg.set_paused(False)
        pg.last_error = ""                 # a refusal shown while paused is over
        return view(pg)

    # ----- Phase 3, Feature 2: the Evaluation tab -------------------------------
    # The comparison runner defaults both runs to a model that costs nothing:
    # the offline stub when the app was started with it, else the free tier.
    free_key = next((c.key for c in choices.values() if c.cost == "free"), None)
    runner_default = default_key if default_key == STUB_MODEL else (free_key or default_key)
    team_radio = [(label, key) for key, label in TEAM_CHOICES.items()]

    def dashboard():
        """The three tables and the session choices, from the store as it is now."""
        metrics = load_metrics(db_path)
        return (metrics, sessions_html(metrics),
                html_table(*aggregate_table(metrics, "model")),
                html_table(*aggregate_table(metrics, "shape")),
                [(m.label, m.session_id) for m in metrics])

    def compare(metrics, a, b):
        """(note, table) for the two selected sessions."""
        by_id = {m.session_id: m for m in metrics}
        if a not in by_id or b not in by_id:
            return "Pick two saved sessions to see their metrics side by side.", ""
        if a == b:
            return "Pick two different sessions.", ""
        first, second = by_id[a], by_id[b]
        note = ("" if same_task(first, second) else
                "**These two sessions ran different tasks**, so this comparison "
                "is not on equal footing.")
        if first.run_group and first.run_group == second.run_group:
            note = f"Both sessions are from the comparison run **{first.run_group}**."
        return note, comparison_html(first, second)

    def on_eval_refresh(a=None, b=None):
        """Reload the dashboard, keeping the two selected sessions if they still exist."""
        metrics, table, by_model, by_shape, options = dashboard()
        ids = {m.session_id for m in metrics}
        a, b = (a if a in ids else None), (b if b in ids else None)
        return (table, by_model, by_shape, gr.update(choices=options, value=a),
                gr.update(choices=options, value=b), *compare(metrics, a, b))

    def on_compare(a, b):
        return compare(load_metrics(db_path), a, b)

    def on_plan(a_team, a_model, b_team, b_model, turns):
        """What the comparison will run, shown before anything starts."""
        try:
            shown = parse_max_turns(turns)
        except TeamConfigError as exc:
            return error_text(f"**Fix before running:** {exc}")
        return plan_text([RunConfig(a_team, a_model), RunConfig(b_team, b_model)],
                         choices, shown)

    def on_run_compare(cmp_task, a_team, a_model, b_team, b_model, turns,
                       progress=gr.Progress()):
        """Generator: run the task under configuration A, then B, saving both
        as ordinary sessions, then show them side by side."""
        if not (cmp_task or "").strip():
            raise gr.Error("Type a task first.")
        try:
            limit = parse_max_turns(turns)
        except TeamConfigError as exc:
            raise gr.Error(f"Cannot run: {exc}")
        configs = [RunConfig(a_team, a_model), RunConfig(b_team, b_model)]
        for letter, config in zip("AB", configs):
            if config.model not in choices or config.team not in TEAM_CHOICES:
                raise gr.Error(f"Cannot run: run {letter} names a team or a model "
                               "this app does not know.")
        tag = comparison_tag()
        lines, ids = [f"Comparison run **{tag}**."], []
        keep = [gr.update()] * 7
        for index, (letter, config) in enumerate(zip("AB", configs)):
            progress(None, desc=f"Run {letter} of the comparison is working...")
            yield ("\n\n".join(lines + [working_line(activity.comparison_run(
                letter, TEAM_CHOICES[config.team], choices[config.model].label))]), *keep)
            session_id = run_configuration(cmp_task, config, choices, db_path, limit, tag)
            ids.append(session_id)
            done = {m.session_id: m for m in load_metrics(db_path)}.get(session_id)
            if done is None:
                lines.append(error_text(f"Run {letter} could not be saved."))
            elif done.outcome == "error":
                lines.append(error_text(f"**Run {letter} ended in error** (session "
                                        f"#{session_id}): {done.outcome_detail}"))
            else:
                lines.append(f"**Run {letter}:** {done.outcome_label} after {done.turns} "
                             f"of {done.max_turns} turns (session #{session_id}).")
        metrics, table, by_model, by_shape, options = dashboard()
        a, b = (ids + [None, None])[:2]
        yield ("\n\n".join(lines), table, by_model, by_shape,
               gr.update(choices=options, value=a), gr.update(choices=options, value=b),
               *compare(metrics, a, b))


    # No usage statistics go to Gradio: a local stub run makes no outbound
    # call of its own (the hosted copy already set the same switch).
    with gr.Blocks(title="CAMEL Playground", analytics_enabled=False) as ui:
        state = gr.State(Playground())
        team_n = gr.State(len(default_rows))      # how many panel rows are in use
        team_state = gr.State([])                 # the team Start was pressed with
        gr.Markdown(
            "# CAMEL Playground\n"
            "Give a team of AI agents a task. Steer them yourself, or let them run."
        )

        # Saved sessions live in a sidebar, the way chat apps list past
        # conversations: always visible. Selecting an entry only marks it;
        # Open and Delete are separate buttons, so selecting a session to
        # delete it never opens it first.
        with gr.Sidebar(open=True) as side_bar:
            new_btn = gr.Button("New session", variant="primary")
            gr.Markdown(
                "### Saved sessions\n"
                "Tap a session to select it, then open or delete it. "
                "The list shows the 50 most recently updated."
            )
            side_sessions = gr.Radio(choices=[], label="Saved sessions",
                                     show_label=False)
            with gr.Row():
                open_btn = gr.Button("Open selected", size="sm")
                delete_btn = gr.Button("Delete selected", size="sm")
            side_refresh = gr.Button("Refresh list", size="sm")
            gr.Markdown(
                "<small>Hosted list clears when the service restarts. "
                f"This server started at {SERVER_STARTED}; a hosted session "
                "saved before then is gone, even if a page left open still "
                "shows it. Run locally to keep sessions for good.</small>"
            )

        # The Playground tab holds the two existing screens unchanged; the
        # Evaluation tab (Phase 3, Feature 2) sits beside it.
        with gr.Tabs(selected="play") as tabs:
            with gr.Tab("Playground", id="play"):
                # Stage 1 keeps the Phase 2 layout: the task box, one collapsed fold,
                # Start, and the model check. Everything about the team (Phase 3,
                # Feature 1) lives inside that fold, the Settings panel: the agent
                # rows, their models, max turns, the workflow diagram, and the run
                # options. Only a one-line summary of the team stays on the main
                # screen, so a configuration problem is visible without opening it.
                with gr.Group(visible=True) as setup:
                    gr.Markdown("## Start a new session")
                    task = gr.Textbox(
                        label="What should the agents work on?",
                        placeholder=("Plan a weekend in Montreal on a student budget, write a bedtime "
                                     "story about a shy robot, design a four-week running plan..."),
                        lines=3,
                    )
                    with gr.Accordion(SETTINGS_LABEL, open=False):
                        gr.Markdown(
                            "### Team\n"
                            "Define the agents that will work on the task. They move in the order "
                            "listed, once each per turn. Agent 1 leads: it opens every turn and "
                            "decides when the task is done. The diagram below is drawn from these "
                            "rows and is exactly what Start will run. **Suggest a team for this "
                            "task** asks the orchestrator to read the task and propose specialists "
                            "to add to the core pair; you approve the rows before anything runs."
                        )
                        row_groups, name_boxes, role_boxes, model_boxes, remove_btns = [], [], [], [], []
                        for i in range(M):
                            row = default_rows[i] if i < len(default_rows) else dict(
                                name="", role="", model=default_key)
                            with gr.Row(visible=i < len(default_rows)) as group:
                                name_boxes.append(gr.Textbox(
                                    label=f"Agent {i + 1} name", value=row["name"], scale=2, min_width=140))
                                role_boxes.append(gr.Textbox(
                                    label="Role (what this agent does; its system prompt)",
                                    value=row["role"], lines=2, scale=5))
                                model_boxes.append(gr.Dropdown(
                                    model_choices, value=row["model"], label="Model",
                                    allow_custom_value=True, scale=3, min_width=200))
                                remove_btns.append(gr.Button("Remove", size="sm", scale=1, min_width=80))
                            row_groups.append(group)
                        with gr.Row():
                            add_btn = gr.Button("Add agent", size="sm")
                            suggest_btn = gr.Button("Suggest a team for this task", size="sm")
                            max_turns = gr.Textbox(label="Max turns (one turn = every agent moves once)",
                                                   value="12", max_lines=1)
                        _svg0, _verdict0 = draw(len(default_rows),
                                                *[r["name"] for r in default_rows], *[""] * (M - len(default_rows)),
                                                *[r["role"] for r in default_rows], *[""] * (M - len(default_rows)),
                                                *[r["model"] for r in default_rows], *[""] * (M - len(default_rows)),
                                                "12")
                        # The orchestrator's reasons for the team it proposed.
                        orchestrator_msg = gr.Markdown("")
                        gr.Markdown("### Workflow")
                        diagram = gr.HTML(_svg0, label="Team workflow")
                        gr.Markdown("### Run options")
                        with gr.Row():
                            concise = gr.Checkbox(label="Concise replies (about 80 words, code only on request)", value=True)
                            specify = gr.Checkbox(label="Sharpen the task first (task-specifier agent)", value=True)
                        agent_mode = gr.Checkbox(
                            label="Agent mode: run all turns with no human input, up to max turns",
                            value=False)
                    team_msg = gr.Markdown(_verdict0)
                    start_btn = gr.Button("Start", variant="primary", size="lg")
                    with gr.Accordion("Check the team and its models (preflight)", open=False):
                        check_btn = gr.Button("Check team and model setup")
                        preflight_out = gr.Markdown("")

                # Stage 2: status strip, the conversation (Narrator included), three cards with
                # suggested next moves, one box to type your own, and the autonomous options.
                with gr.Group(visible=False) as session:
                    status = gr.Markdown("")
                    with gr.Accordion("Team workflow for this session", open=False):
                        session_diagram = gr.HTML("")
                    # The correctness screen: checks written from the task at
                    # Start, shown as pending, then as a report when the run ends.
                    with gr.Accordion("Correctness: checks written from the task", open=True):
                        correctness_panel = gr.HTML("")
                        correctness_btn = gr.Button("Check correctness", size="sm")
                    chat = gr.Chatbot(show_label=False, height=520,
                                      placeholder="The conversation will appear here.")
                    # The default flow is the long run: one big primary button under
                    # the chat. Steering by hand (cards, the message box) sits below
                    # it as the alternative, and Send is deliberately not primary.
                    autoall_btn = gr.Button("▶ Run all turns: the team works on its own",
                                            variant="primary", size="lg")
                    # Steering by hand starts minimized: the cards and the message
                    # box live in a closed accordion under the run button, so the
                    # first thing a user sees is the long run, not Send.
                    with gr.Accordion("Or steer it yourself: suggestions and your own instruction",
                                      open=False):
                        with gr.Row():
                            card_btns = [gr.Button("", visible=False, size="sm") for _ in range(3)]
                        with gr.Row():
                            text = gr.Textbox(show_label=False, scale=4,
                                              placeholder="Type your own instruction or question for the team...")
                            how = gr.Radio(["Instruction to the team", "Note for all agents"],
                                           value="Instruction to the team",
                                           show_label=False, scale=2)
                            send_btn = gr.Button("Send", scale=1)
                    with gr.Row():
                        pause_btn = gr.Button("Pause", size="sm")
                        resume_btn = gr.Button("Resume", size="sm")
                        reset_btn = gr.Button("New session", size="sm")

            # Phase 3, Feature 2: the Evaluation tab. It reads the same saved
            # sessions as the sidebar and changes nothing on the Playground tab.
            with gr.Tab("Evaluation", id="eval") as eval_tab:
                gr.Markdown(
                    "## Evaluation and model comparison\n"
                    "What the saved sessions did, counted from what each one saved: its "
                    "outcome, turns, team, models, and transcript. These numbers describe "
                    "the sessions; they are **not a quality score**. Read the transcripts "
                    "to judge the results."
                )
                eval_refresh = gr.Button("Refresh the dashboard", size="sm")
                gr.Markdown("### Saved sessions, newest first\n"
                            "<small>The tables on this tab cover the newest 200 saved sessions.</small>")
                eval_sessions = gr.HTML("")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### By model")
                        eval_by_model = gr.HTML("")
                    with gr.Column():
                        gr.Markdown("### By team shape")
                        eval_by_shape = gr.HTML("")
                gr.Markdown("### Compare two saved sessions")
                with gr.Row():
                    cmp_a = gr.Dropdown(choices=[], label="Session A")
                    cmp_b = gr.Dropdown(choices=[], label="Session B")
                cmp_note = gr.Markdown("")
                cmp_out = gr.HTML("")
                gr.Markdown(
                    "### Run a comparison\n"
                    "Run one task under two configurations, one after the other. Both "
                    "are saved as ordinary sessions and compared above. The task runs "
                    "as typed, with no sharpening step and no Narrator, so the two runs "
                    "differ only in the team and model you pick here."
                )
                cmp_task = gr.Textbox(label="Task for both runs", lines=2,
                                      placeholder="The same task is given to both runs.")
                with gr.Row():
                    with gr.Column():
                        run_a_team = gr.Radio(team_radio, value=CORE_TEAM, label="Run A: team")
                        run_a_model = gr.Dropdown(model_choices, value=runner_default,
                                                  label="Run A: model for every agent")
                    with gr.Column():
                        run_b_team = gr.Radio(team_radio, value=ORCHESTRATED_TEAM,
                                              label="Run B: team")
                        run_b_model = gr.Dropdown(model_choices, value=runner_default,
                                                  label="Run B: model for every agent")
                cmp_turns = gr.Textbox(label="Turn limit for each run",
                                       value=str(COMPARISON_TURNS), max_lines=1)
                cmp_plan = gr.Markdown(on_plan(CORE_TEAM, runner_default, ORCHESTRATED_TEAM,
                                               runner_default, str(COMPARISON_TURNS)))
                cmp_run_btn = gr.Button("Run both and compare", variant="primary")
                cmp_status = gr.Markdown("")


        # ----- event wiring ---------------------------------------------------
        # Each button is bound to its handler with the input and output
        # component lists it needs; api_name gives the endpoint a stable name
        # in the API. Handlers are generators, so the screen updates as work
        # happens rather than only at the end. Every event that can change a
        # session (start, a card, a run, a send, a reset) chains
        # .then(on_refresh) so the sidebar list never shows stale turn counts.
        c1, c2, c3 = card_btns
        view_out = [state, status, chat, c1, c2, c3]

        # The team panel. Typing in any field redraws the diagram; Add, Remove
        # and Suggest rewrite the rows and then redraw.
        flat = name_boxes + role_boxes + model_boxes
        panel_in = [team_n] + flat
        panel_out = [team_n] + row_groups + flat
        draw_in, draw_out = panel_in + [max_turns], [diagram, team_msg]
        for box in flat + [max_turns]:
            box.input(draw, draw_in, draw_out, show_progress="hidden", api_visibility="undocumented",
                      trigger_mode="always_last")
            # Emptying a box does not raise the input event, so the redraw
            # also listens for the value changing: a cleared name or role
            # shows as the problem it is.
            box.change(draw, draw_in, draw_out, show_progress="hidden", api_visibility="undocumented",
                       trigger_mode="always_last")
        stale = dict(fn=stale_preflight, inputs=[preflight_out], outputs=[preflight_out],
                     show_progress="hidden", api_visibility="undocumented")
        add_btn.click(on_add, panel_in, panel_out, api_name="team_add").then(
            draw, draw_in, draw_out, show_progress="hidden", api_visibility="undocumented").then(**stale)
        for box in model_boxes:
            box.input(**stale)
        for i, btn in enumerate(remove_btns):
            btn.click(make_remove(i), panel_in, panel_out, api_name=f"team_remove{i + 1}").then(
                draw, draw_in, draw_out, show_progress="hidden", api_visibility="undocumented").then(**stale)
        # A one-off indicator shows in each message slot while its call runs;
        # the handler's own result then replaces it.
        suggest_btn.click(lambda: working_line(activity.ORCHESTRATOR), None, [orchestrator_msg],
                          show_progress="hidden", api_visibility="undocumented").then(
            on_orchestrate, [task] + panel_in, panel_out + [orchestrator_msg],
            api_name="team_suggest").then(
            draw, draw_in, draw_out, show_progress="hidden", api_visibility="undocumented").then(**stale)

        # Start reads the panel into team_state first, then runs that team.
        start_inputs = [state, task, team_state, specify, concise, max_turns, agent_mode]
        start_outputs = [state, setup, session, status, chat, session_diagram, c1, c2, c3]
        start_event = start_btn.click(collect, panel_in, [team_state], show_progress="hidden", api_visibility="undocumented").then(
            on_start, start_inputs, start_outputs, show_progress_on=[chat], api_name="start")
        task_submit_event = task.submit(collect, panel_in, [team_state], show_progress="hidden", api_visibility="undocumented").then(
            on_start, start_inputs, start_outputs, show_progress_on=[chat])   # Enter in the task box also starts
        start_event.then(on_refresh, None, [side_sessions])
        task_submit_event.then(on_refresh, None, [side_sessions])
        for i, btn in enumerate(card_btns):
            btn.click(make_card_handler(i), [state], view_out, show_progress_on=[chat],
                      api_name=f"card{i + 1}").then(
                on_refresh, None, [side_sessions])
        autoall_btn.click(on_run_all, [state], view_out, show_progress_on=[chat],
                          api_name="runall").then(
            on_refresh, None, [side_sessions])
        send_btn.click(on_send, [state, text, how], [state, status, chat, text, c1, c2, c3],
                       show_progress_on=[chat], api_name="send").then(
            on_refresh, None, [side_sessions])
        text.submit(on_send, [state, text, how], [state, status, chat, text, c1, c2, c3],
                    show_progress_on=[chat]).then(
            on_refresh, None, [side_sessions])
        reset_outputs = [state, setup, session, status, chat, session_diagram, task, c1, c2, c3]
        reset_event = reset_btn.click(on_reset, [state], reset_outputs, api_name="reset")
        reset_event.then(on_refresh, None, [side_sessions])
        new_event = new_btn.click(on_new_session, [state],
                                  reset_outputs + [side_sessions, side_bar],
                                  api_name="new_session")
        new_event.then(on_refresh, None, [side_sessions])
        pause_btn.click(on_pause, [state], view_out, api_name="pause")
        resume_btn.click(on_resume, [state], view_out, api_name="resume")
        check_btn.click(lambda: working_line(activity.MODEL_CHECK), None, [preflight_out],
                        show_progress="hidden", api_visibility="undocumented").then(
            on_check, draw_in, [preflight_out], api_name="preflight")
        # The session screen's indicator is re-read from the run's real state
        # every few seconds, so it corrects itself whatever happened to the
        # event that last drew it.
        tick = gr.Timer(activity.TICK_SECONDS)
        tick.tick(on_tick, [state], [status], show_progress="hidden", api_name="activity")
        tick.tick(on_correctness_tick, [state], [correctness_panel], show_progress="hidden",
                  api_name="correctness_panel")
        correctness_btn.click(on_correctness, [state], [correctness_panel],
                              api_name="check_correctness")
        side_refresh.click(on_refresh, None, [side_sessions], api_name="saved_list")
        delete_btn.click(on_delete, [state, side_sessions],
                         reset_outputs + [side_sessions, side_bar],
                         api_name="delete_session")
        open_event = open_btn.click(on_open_selected, [state, side_sessions], start_outputs + [side_bar],
                       api_name="reopen")
        ui.load(on_refresh, None, [side_sessions])
        # The Evaluation tab. Opening or starting a session from the sidebar
        # brings the Playground tab forward, so the session is never opened
        # behind the dashboard.
        to_playground = dict(fn=lambda: gr.update(selected="play"), inputs=None,
                             outputs=[tabs], show_progress="hidden",
                             api_visibility="undocumented")
        open_event.then(**to_playground)
        new_event.then(**to_playground)
        eval_out = [eval_sessions, eval_by_model, eval_by_shape, cmp_a, cmp_b,
                    cmp_note, cmp_out]
        eval_refresh.click(on_eval_refresh, [cmp_a, cmp_b], eval_out, api_name="evaluation")
        for box in (cmp_a, cmp_b):
            box.change(on_compare, [cmp_a, cmp_b], [cmp_note, cmp_out],
                       show_progress="hidden", api_name="compare_sessions")
        plan_in = [run_a_team, run_a_model, run_b_team, run_b_model, cmp_turns]
        for box in plan_in:
            box.change(on_plan, plan_in, [cmp_plan], show_progress="hidden",
                       api_visibility="undocumented")
        cmp_run_btn.click(on_run_compare, [cmp_task] + plan_in, [cmp_status] + eval_out,
                          api_name="compare_run").then(on_refresh, None, [side_sessions])
        ui.load(on_eval_refresh, None, eval_out, api_visibility="undocumented")
        # Opening the Evaluation tab re-reads the store, so a session started
        # or deleted on the Playground tab is reflected without a manual refresh.
        eval_tab.select(on_eval_refresh, [cmp_a, cmp_b], eval_out, show_progress="hidden",
                        api_visibility="undocumented")
    return ui


def main() -> None:
    parser = argparse.ArgumentParser(description="CAMEL Playground web UI")
    parser.add_argument("--platform", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--stub", action="store_true", help="start with the offline stub ticked")
    parser.add_argument("--host", default=None,
                        help="bind address (default 127.0.0.1; 0.0.0.0 when PORT is set by a host like Render)")
    parser.add_argument("--port", type=int, default=None,
                        help="port (default: $PORT if set by the host, else 7860)")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")

    hosted = "PORT" in os.environ          # Render and similar hosts set PORT
    port = args.port or int(os.environ.get("PORT", 7860))
    host = args.host or ("0.0.0.0" if hosted else "127.0.0.1")

    # Optional login so a public URL cannot spend the team's API credits:
    # set PLAYGROUND_USER and PLAYGROUND_PASSWORD in the environment.
    auth = None
    if os.getenv("PLAYGROUND_PASSWORD"):
        auth = (os.getenv("PLAYGROUND_USER", "group3"), os.environ["PLAYGROUND_PASSWORD"])
    elif hosted:
        print("WARNING: no PLAYGROUND_PASSWORD set; the hosted Playground is open to anyone with the URL.")

    import gradio as gr
    ui = build_ui(args.platform, args.model, args.stub)
    # Theme and CSS go to launch(), not Blocks: in Gradio 6 the Blocks
    # arguments are silently ignored. PAGE_CSS is defined above.
    ui.launch(server_name=host, server_port=port, auth=auth,
              theme=gr.themes.Soft(primary_hue="amber", neutral_hue="slate"),
              css=PAGE_CSS, js=PAGE_JS, allowed_paths=ALLOWED_PATHS,
              inbrowser=not (args.no_browser or hosted), show_error=True)


if __name__ == "__main__":
    main()
