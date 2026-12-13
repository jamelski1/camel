"""Phase 3, Feature 1 verification for the CAMEL Playground: the visual
multi-agent workflow and team configuration.

Runs fully offline; no API key is needed. Real providers are replaced by
labelled stub models, so a check can tell which configured model answered
each move. It covers:

  Configuration errors: an empty team, an agent with no role, a model name the
  configuration does not know, and a max turns value that is not a positive
  number are each refused with a clear message, by the validator and by
  Playground.start, before anything is saved.
  The workflow diagram: generated from the configuration, one box per agent in
  run order with the user input and the Narrator, and it changes when the team
  is edited.
  A run that uses the configuration: exactly the configured agents, in order,
  each on its own configured model with its configured role, stopped at the
  configured max turns.
  Save and reopen: the team configuration and max turns come back from the
  session store, and a session saved before Phase 3 still reopens.
  Phase 2 behaviour on a configured team: preflight at start, pause and resume,
  Narrator progress flags, guidance, and retry recovery.
  The panel itself: the Gradio app builds, the team panel and its diagram
  sit inside one collapsed Settings fold while the main screen keeps the
  Phase 2 layout, and the panel's handlers add and remove agents, redraw the
  diagram, and report configuration errors as messages.

Run:  python demo/test_phase3.py
"""

from __future__ import annotations

import os
import sqlite3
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

from camel.models.stub_model import StubModel  # noqa: E402
from camel.types import ModelType  # noqa: E402

import playground  # noqa: E402
from model_config import (FREE_MODELS, LARGER_MODELS, STUB_MODEL, known_models,  # noqa: E402
                          model_key, preflight)
from playground import PLATFORMS, Playground  # noqa: E402
from session_store import SessionStore  # noqa: E402
from team_config import WORKER_ROLE  # noqa: E402
from team_config import (AgentSpec, LEAD_ROLE, MAX_AGENTS, TeamConfigError,  # noqa: E402
                         default_team, opening_prompt, parse_max_turns, team_assignment,
                         team_from_json, team_to_json, validate_team, workflow_svg,
                         workflow_text)

FAILURES = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(label)


def refused(fn) -> str:
    """The message fn() is refused with, or '' if it was not refused."""
    try:
        fn()
    except Exception as exc:  # the message is what the checks look at
        return str(exc)
    return ""


KNOWN = known_models(PLATFORMS, env={})
OPENAI = model_key("openai", PLATFORMS["openai"][1])
GROQ = model_key("groq", PLATFORMS["groq"][1])
TEAM = [
    {"name": "Planner", "role": "Break the task into steps and hand out one step at a time.",
     "model": OPENAI},
    {"name": "Researcher", "role": "Find the facts the current step needs.", "model": GROQ},
    {"name": "Writer", "role": "Write up the result of the current step.", "model": STUB_MODEL},
]
db = Path(tempfile.mkdtemp()) / "sessions.db"


def saved_count() -> int:
    store = SessionStore(db)
    try:
        return len(store.list_sessions())
    finally:
        store.close()


# --------------------------------------------------------------------------
print("Feature 1a: the models an agent can be given come from model_config")
check("every provider default and the stub are known",
      all(model_key(p, m) in KNOWN for p, (_k, m) in PLATFORMS.items())
      and STUB_MODEL in KNOWN, f"{len(KNOWN)} models")
check("a deployment's own MODEL_NAME is known too",
      model_key("openrouter", "some/model:free") in known_models(
          PLATFORMS, env={"MODEL_PLATFORM": "openrouter", "MODEL_NAME": "some/model:free"}))

LARGER = [model_key(p, m) for p, m, _ in LARGER_MODELS]
check("the larger models are pinned: Sonnet-class, GPT-class, GPT-4 class, large open model",
      LARGER == ["openrouter:anthropic/claude-sonnet-5.5", "openrouter:openai/gpt-6.2-sol",
                 "openrouter:openai/gpt-4o", "openrouter:meta-llama/llama-4-maverick"]
      and all(k in KNOWN and KNOWN[k].larger and KNOWN[k].cost == "paid"
              and KNOWN[k].key_var == "OPENROUTER_API_KEY" for k in LARGER))
FREE = model_key(*FREE_MODELS[0])
check("the panel labels say which choices use paid credits and which are free",
      all("uses paid API credits" in KNOWN[k].panel_label for k in LARGER)
      and FREE == "openrouter:openrouter/free" and KNOWN[FREE].cost == "free"
      and "free tier, uses no credits" in KNOWN[FREE].panel_label
      and not any("paid" in c.panel_label for k, c in KNOWN.items() if k not in LARGER),
      KNOWN[LARGER[0]].panel_label)
import model_config  # noqa: E402
import evaluation  # noqa: E402
import orchestrator  # noqa: E402

GPT4O = "openrouter:openai/gpt-4o"
check("GPT-4o is offered through OpenRouter, labelled as a paid GPT-4 class model",
      KNOWN[GPT4O].panel_label
      == "openai/gpt-4o via openrouter · larger model (GPT-4 class), uses paid API credits"
      and KNOWN[GPT4O].platform == "openrouter" and KNOWN[GPT4O].model_name == "openai/gpt-4o"
      and KNOWN[GPT4O].key_var == "OPENROUTER_API_KEY", KNOWN[GPT4O].panel_label)
check("GPT-4o keeps the standard completion cap, with no override of its own",
      model_config.MAX_COMPLETION_TOKENS == 4096
      and model_config.model_settings("openrouter", "openai/gpt-4o") == {"max_tokens": 4096}
      and not any("gpt-4o" in str(k) for k in model_config.COMPLETION_TOKEN_OVERRIDES))
check("the orchestrator may assign GPT-4o, and is told it is a stronger, paid model",
      GPT4O in orchestrator.stronger_models(KNOWN)
      and GPT4O in orchestrator.build_prompt("Any task", KNOWN, FREE).split(
          "Stronger models (they use paid credits): ")[1])
check("the comparison runner offers GPT-4o and says it uses paid credits",
      "openai/gpt-4o via openrouter** (uses paid API credits)" in evaluation.plan_text(
          [evaluation.RunConfig(evaluation.CORE_TEAM, GPT4O),
           evaluation.RunConfig(evaluation.CORE_TEAM, FREE)], KNOWN, 6))
check("the retired openai/gpt-4 id is not offered",
      "openrouter:openai/gpt-4" not in KNOWN)
check("openrouter/free is still OpenRouter's default, and the larger models change no default",
      PLATFORMS["openrouter"][1] == "openrouter/free"
      and list(KNOWN)[:len(PLATFORMS)] == [model_key(p, m) for p, (_k, m) in PLATFORMS.items()]
      and not KNOWN[FREE].larger)
check("an agent row can select each larger model",
      all(validate_team([{"name": "Solo", "role": "Do the task.", "model": k}], 3, KNOWN)[0][0].model == k
          for k in LARGER))
check("an unknown model is still refused next to them",
      "does not know" in refused(lambda: validate_team(
          [{"name": "Solo", "role": "Do the task.", "model": "openrouter:anthropic/claude-sonnet-9"}],
          3, KNOWN)))
check("preflight accepts each larger model with the OpenRouter key and refuses it without",
      all(preflight(PLATFORMS, KNOWN[k].platform, KNOWN[k].model_name,
                    env={"OPENROUTER_API_KEY": "test-key-not-real"}).ok
          and not preflight(PLATFORMS, KNOWN[k].platform, KNOWN[k].model_name, env={}).ok
          for k in LARGER))

# --------------------------------------------------------------------------
print("Feature 1a2: every model is built with a capped completion token limit")
import model_config  # noqa: E402

check("the cap is one named constant, 4096 tokens",
      model_config.MAX_COMPLETION_TOKENS == 4096
      and model_config.model_settings("openrouter", "openai/gpt-6.2-sol") == {"max_tokens": 4096})
built = []


def fake_create(**kwargs):
    built.append(kwargs)
    return kwargs


for _key, _choice in KNOWN.items():
    if not _choice.stub:
        model_config.build_model(fake_create, _choice.platform, _choice.model_name)
check("every known model, on every provider, is built with the cap",
      len(built) == len(KNOWN) - 1
      and all(b["model_config_dict"] == {"max_tokens": 4096} for b in built)
      and {b["model_platform"] for b in built} == set(PLATFORMS))
_saved_key = os.environ.get("OPENROUTER_API_KEY")
os.environ["OPENROUTER_API_KEY"] = "test-key-not-real"
try:
    gpt, _label = playground.make_model("openrouter", "openai/gpt-6.2-sol")
    check("the OpenRouter GPT-class model built by the Playground carries the cap",
          type(gpt).__name__ == "OpenRouterModel"
          and gpt.model_config_dict.get("max_tokens") == 4096, str(gpt.model_config_dict))
    sent = {}

    class _Stop(Exception):
        pass

    def _capture(*args, **kwargs):
        sent.update(kwargs)
        raise _Stop()

    gpt._client.chat.completions.create = _capture
    try:
        gpt.run([{"role": "user", "content": "hello"}])
    except Exception:
        pass
    check("the request it sends asks for 4096 tokens, not the model's maximum",
          sent.get("max_tokens") == 4096 and sent.get("model") == "openai/gpt-6.2-sol",
          str({k: v for k, v in sent.items() if k != "messages"}))
    from camel.utils import BaseTokenCounter  # noqa: E402
    from orchestrator import chat_agent_ask  # noqa: E402

    class _LocalCounter(BaseTokenCounter):
        """Counts by words. The model's own counter fetches a tokenizer file
        from the internet the first time it is used; this check is offline."""

        def count_tokens_from_messages(self, messages):
            return sum(len(str(m.get("content", "")).split()) for m in messages)

        def encode(self, text):
            return list(range(len(str(text).split())))

        def decode(self, token_ids):
            return ""

    gpt._token_counter = _LocalCounter()
    sent.clear()
    try:
        chat_agent_ask(gpt)("Task: plan a trip")
    except Exception:
        pass
    check("the orchestrator's call carries the cap too", sent.get("max_tokens") == 4096,
          str({k: v for k, v in sent.items() if k != "messages"}))
    checked = []
    real_create = playground.ModelFactory.create
    playground.ModelFactory.create = staticmethod(lambda **kw: checked.append(kw))
    try:
        playground.make_model("openrouter", "openrouter/free")
    finally:
        playground.ModelFactory.create = real_create
    check("the free default is capped the same way",
          checked[0]["model_config_dict"] == {"max_tokens": 4096})
finally:
    if _saved_key is None:
        os.environ.pop("OPENROUTER_API_KEY", None)
    else:
        os.environ["OPENROUTER_API_KEY"] = _saved_key
model_config.COMPLETION_TOKEN_OVERRIDES.update({"ollama": None, "openrouter:big/model": 16000})
try:
    check("a provider or a model that needs another value can have one",
          model_config.model_settings("ollama", "llama3.1:8b") == {}
          and model_config.model_settings("openrouter", "big/model") == {"max_tokens": 16000}
          and model_config.model_settings("openrouter", "openrouter/free") == {"max_tokens": 4096})
finally:
    model_config.COMPLETION_TOKEN_OVERRIDES.clear()

# --------------------------------------------------------------------------
print("Feature 1b: configuration errors are refused with a clear message")
specs, turns = validate_team(TEAM, "7", KNOWN)
check("a valid team passes", [s.name for s in specs] == ["Planner", "Researcher", "Writer"]
      and turns == 7 and all(isinstance(s, AgentSpec) for s in specs))

no_role = [dict(TEAM[0]), dict(TEAM[1], role="   "), dict(TEAM[2])]
bad_model = [dict(TEAM[0]), dict(TEAM[1], model="openai:gpt-9-imaginary")]
error_cases = [
    ("empty team", [], 12, "team is empty"),
    ("agent with no role", no_role, 12, "Agent 2 (Researcher) has no role"),
    ("unknown model name", bad_model, 12, "does not know"),
    ("max turns of zero", TEAM, 0, "positive whole number"),
    ("negative max turns", TEAM, -3, "positive whole number"),
    ("max turns that is not a number", TEAM, "twelve", "positive whole number"),
    ("fractional max turns", TEAM, "2.5", "positive whole number"),
    ("empty max turns", TEAM, "", "Max turns is empty"),
    ("agent with no name", [dict(TEAM[0], name="")], 12, "has no name"),
    ("two agents with the same name", [dict(TEAM[0]), dict(TEAM[1], name="planner")], 12,
     "must be different"),
    ("more agents than the panel holds",
     [dict(TEAM[0], name=f"A{i}") for i in range(MAX_AGENTS + 1)], 12, "at most"),
]
for label, agents, max_turns, expected in error_cases:
    message = refused(lambda: validate_team(agents, max_turns, KNOWN))
    check(f"validator refuses: {label}", expected in message, message or "not refused")
check("the errors are TeamConfigError, a ValueError",
      issubclass(TeamConfigError, ValueError) and parse_max_turns(" 9 ") == 9)

before = saved_count()
for label, agents, max_turns, expected in error_cases[:6]:
    pg_bad = Playground(db_path=str(db))
    message = refused(lambda: pg_bad.start("Plan a picnic", team=agents, max_turns=max_turns,
                                           specify=False))
    check(f"start refuses: {label}", expected in message and pg_bad.session is None,
          message or "not refused")
check("a refused configuration saves nothing", saved_count() == before,
      f"{saved_count()} sessions saved")

# --------------------------------------------------------------------------
print("Feature 1c: the workflow diagram is generated from the configuration")
labels = {c.key: c.label for c in KNOWN.values()}
svg = workflow_svg(specs, 7, labels)
order = [svg.index(f"{i}. {s.name}") for i, s in enumerate(specs, 1)]
check("one box per agent, in run order",
      svg.count('class="agent-box"') == 3 and order == sorted(order))
check("user input, Narrator, and the loop are drawn",
      'class="wf-task"' in svg and "Your task" in svg and 'class="wf-narrator"' in svg
      and 'class="wf-loop"' in svg and "up to 7 turns" in svg)
check("arrows connect the flow", svg.count('marker-end="url(#wf-arrow)"') >= 6,
      f"{svg.count('marker-end')} arrows")
check("each box shows the agent's role and model",
      "Find the facts the current step" in svg and labels[GROQ] in svg)
edited = specs[:2] + [AgentSpec("Fact Checker", "Verify every claim.", STUB_MODEL)] + specs[2:]
svg2 = workflow_svg(edited, 3, labels)
check("editing the team changes the diagram",
      svg2 != svg and svg2.count('class="agent-box"') == 4 and "3. Fact Checker" in svg2
      and "4. Writer" in svg2 and "up to 3 turns" in svg2)
svg_one = workflow_svg(specs[:1], 7, labels)
check("removing agents removes their boxes",
      svg_one.count('class="agent-box"') == 1 and "Researcher" not in svg_one)
check("an empty team draws a placeholder, not an error",
      'class="wf-empty"' in workflow_svg([], None) and "no agents yet" in workflow_text([]))
check("names are escaped in the diagram",
      "<script>" not in workflow_svg([{"name": "<script>x", "role": "r", "model": "m"}]))
many = workflow_svg([AgentSpec(f"Agent {i}", "role", STUB_MODEL) for i in range(1, 7)], 5)
check("a six-agent team wraps onto a second row", many.count('class="agent-box"') == 6)

# --------------------------------------------------------------------------
print("Feature 1d: a run uses exactly the configured agents, roles, models, and limit")


class LabelledStub(StubModel):
    """An offline model that signs its replies, counts its calls, keeps the
    system prompts it was sent, and can fail its first calls on purpose."""

    def __init__(self, label: str, fail_first: int = 0, error: str = "429 Too Many Requests"):
        super().__init__(ModelType.STUB)
        self.label, self.calls, self.systems = label, 0, []
        self.fail_first, self.error = fail_first, error

    def _run(self, messages, response_format=None, tools=None):
        if self.fail_first > 0:
            self.fail_first -= 1
            raise RuntimeError(self.error)
        self.calls += 1
        self.systems.append(str(messages[0].get("content", "")) if messages else "")
        response = super()._run(messages, response_format, tools)
        response.choices[0].message.content = f"[{self.label}] move {self.calls}"
        return response


built: dict = {}
plan: dict = {}          # label -> number of first calls that should fail


def fake_make_model(platform, model_name, stub=False):
    label = "stub" if stub else f"{platform}:{model_name}"
    built[label] = LabelledStub(label, fail_first=plan.get(label, 0))
    return built[label], label


real_make_model = playground.make_model
playground.make_model = fake_make_model
saved_env = {k: os.environ.get(k) for k in ("OPENAI_API_KEY", "GROQ_API_KEY")}
os.environ["OPENAI_API_KEY"] = os.environ["GROQ_API_KEY"] = "test-key-not-real"
try:
    pg = Playground(db_path=str(db))
    pg.start("Plan a weekend in Montreal on a student budget", team=TEAM, max_turns=2,
             specify=False)
    check("the session's team is the configured team",
          [(s.name, s.role, s.model) for s in pg.team]
          == [(a["name"], a["role"], a["model"]) for a in TEAM]
          and pg.session.names == ["Planner", "Researcher", "Writer"])
    check("one model was built per configured model, and no other",
          sorted(built) == sorted([OPENAI, GROQ, "stub"]), ", ".join(sorted(built)))
    new = pg.run_turns(1)
    spoken = [(who, text) for who, text in new if who in pg.session.names]
    check("the agents move in the configured order",
          [who for who, _ in spoken] == ["Planner", "Researcher", "Writer"])
    check("each agent's move came from its own configured model",
          [text for _, text in spoken]
          == [f"[{OPENAI}] move 1", f"[{GROQ}] move 1", "[stub] move 1"],
          "; ".join(text for _, text in spoken))
    check("each agent's system prompt carries its configured role",
          all(a["role"] in built["stub" if a["model"] == STUB_MODEL else a["model"]].systems[0]
              and f"You are {a['name']}" in
              built["stub" if a["model"] == STUB_MODEL else a["model"]].systems[0]
              for a in TEAM))
    pg.run_turns(5)
    check("the configured max turns stops the run",
          pg.turn == 2 and pg.terminated.startswith("Turn limit reached (2 turns)"),
          f"turn {pg.turn}, {pg.terminated!r}")
    check("every model was called once per turn and no more",
          [built[k].calls for k in (OPENAI, GROQ, "stub")] == [2, 2, 2],
          str({k: m.calls for k, m in built.items()}))
    check("mixed models are named in the session's mode line",
          pg.mode.startswith("Mixed models:") and "Researcher" in pg.mode, pg.mode)

    # ----------------------------------------------------------------------
    print("Feature 1e: the configuration is saved with the session and reopened")
    built.clear()
    pg = Playground(db_path=str(db))
    pg.start("Write a field guide to city birds", team=TEAM, max_turns=7, specify=False)
    pg.run_turns(2)
    pg.guide("Keep every entry under fifty words")
    transcript_before, turn_before = list(pg.transcript), pg.turn

    store = SessionStore(db)
    row = store.get_session(pg.session_id)
    store.close()
    check("the store holds the team configuration and max turns",
          row["team"] == pg.team and row["max_turns"] == 7
          and team_from_json(row["team_config"]) == team_from_json(team_to_json(TEAM)))

    built.clear()
    pg2 = Playground.reopen(pg.session_id, str(db))
    check("reopen restores every agent's name, role, and model, in order",
          pg2.team == pg.team and [s.model for s in pg2.team] == [OPENAI, GROQ, STUB_MODEL])
    check("reopen restores max turns", pg2.max_turns == 7, f"max_turns {pg2.max_turns}")
    check("reopen restores the transcript and turn count",
          pg2.transcript == transcript_before and pg2.turn == turn_before,
          f"{len(pg2.transcript)} entries, turn {pg2.turn}")
    check("reopen rebuilds the configured models", sorted(built) == sorted([OPENAI, GROQ, "stub"]))
    check("the reopened session draws the same diagram",
          workflow_svg(pg2.team, pg2.max_turns, labels) == workflow_svg(pg.team, 7, labels))
    more = pg2.run_turns(1)
    check("the reopened session continues with the same team",
          pg2.turn == turn_before + 1
          and [w for w, _ in more if w in pg2.session.names] == ["Planner", "Researcher", "Writer"])
    check("the guidance note reaches the agents after reopen",
          "Keep every entry under fifty words" in str(
              pg2.session.agents["Planner"].memory.get_context()[0]))
    pg2.run_turns(20)
    check("the restored max turns still stops the run", pg2.turn == 7, f"turn {pg2.turn}")

    # A session saved before Phase 3: no team_config column at all.
    old_db = Path(tempfile.mkdtemp()) / "phase2.db"
    con = sqlite3.connect(old_db)
    con.executescript("""
        CREATE TABLE sessions (session_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, task_original TEXT NOT NULL,
            specified_task TEXT NOT NULL DEFAULT '', assistant_role TEXT NOT NULL,
            user_role TEXT NOT NULL, platform TEXT NOT NULL DEFAULT '',
            model_name TEXT NOT NULL DEFAULT '', mode TEXT NOT NULL DEFAULT '',
            concise INTEGER NOT NULL DEFAULT 1, turn INTEGER NOT NULL DEFAULT 0,
            max_turns INTEGER NOT NULL DEFAULT 12, status TEXT NOT NULL DEFAULT 'in_progress');
        CREATE TABLE messages (session_id INTEGER NOT NULL, seq INTEGER NOT NULL,
            speaker TEXT NOT NULL, text TEXT NOT NULL, PRIMARY KEY (session_id, seq));
        CREATE TABLE guidance (session_id INTEGER NOT NULL, seq INTEGER NOT NULL,
            turn INTEGER NOT NULL, text TEXT NOT NULL, PRIMARY KEY (session_id, seq));
        INSERT INTO sessions (created_at, updated_at, task_original, assistant_role, user_role,
            platform, model_name, mode, turn, max_turns)
            VALUES ('2026-11-20T10:00:00', '2026-11-20T10:00:00', 'Plan a trip', 'Travel Planner',
                    'Student', 'stub', 'STUB', 'STUB MODEL', 1, 9);
        INSERT INTO messages VALUES (1, 0, 'Student', 'Instruction: pick a city');
        INSERT INTO messages VALUES (1, 1, 'Travel Planner', 'Solution: Montreal');
    """)
    con.commit()
    con.close()
    old = Playground.reopen(1, str(old_db))
    check("a session saved before Phase 3 reopens as its two-agent team",
          [s.name for s in old.team] == ["Student", "Travel Planner"]
          and old.max_turns == 9 and old.turn == 1 and len(old.transcript) == 2)
    old.run_turns(1)
    check("and it continues", old.turn == 2)

    # ----------------------------------------------------------------------
    print("Feature 1f: Phase 2 behaviour holds on a configured team")
    os.environ.pop("GROQ_API_KEY")
    before = saved_count()
    pg_key = Playground(db_path=str(db))
    message = refused(lambda: pg_key.start("Plan a picnic", team=TEAM, max_turns=4, specify=False))
    check("preflight runs at start for every configured model",
          "Model setup check failed for Researcher" in message and "GROQ_API_KEY" in message
          and pg_key.session is None and saved_count() == before, message)
    os.environ["GROQ_API_KEY"] = "test-key-not-real"

    built.clear()
    pg3 = Playground(db_path=str(db))
    pg3.start("Draft a study plan", team=TEAM, max_turns=6, specify=False)
    pg3.run_turns(1)
    pg3.set_paused(True)
    check("a paused run makes no progress", pg3.run_turns(3) == [] and pg3.turn == 1)
    pg3.set_paused(False)
    pg3.run_turns(1)
    check("a resumed run continues", pg3.turn == 2)
    human = pg3.instruct("Summarise the plan in three bullet points")
    check("a human instruction is answered by the rest of the team, in order",
          [w for w, _ in human if w != "Narrator"] == ["Human", "Researcher", "Writer"]
          and pg3.turn == 3, str([w for w, _ in human]))

    stub_team = [dict(a, model=STUB_MODEL) for a in TEAM]
    playground.make_model = real_make_model     # the real stub repeats itself
    pg4 = Playground(db_path=str(db))
    pg4.start("Draft a study plan", team=stub_team, max_turns=6, specify=False)
    flagged = pg4.run_turns(1) + pg4.run_turns(1) + pg4.run_turns(1)
    check("Narrator progress flags fire on a configured team",
          any(w == "Narrator" and "repeating" in t for w, t in flagged)
          and any(w == "Narrator" and "stalled" in t for w, t in flagged),
          pg4.monitor.summary_line())
    playground.make_model = fake_make_model

    built.clear()
    plan[GROQ] = 1                               # Researcher's first call hits a rate limit
    real_retry = playground.call_with_retry
    playground.call_with_retry = lambda fn, on_retry=None: real_retry(
        fn, sleep=lambda s: None, on_retry=on_retry)
    pg5 = Playground(db_path=str(db))
    pg5.start("Draft a study plan", team=TEAM, max_turns=6, specify=False)
    recovered = pg5.run_turns(1)
    playground.call_with_retry = real_retry
    plan.clear()
    check("a transient provider failure is retried and the turn completes",
          pg5.turn == 1 and [w for w, _ in recovered if w in pg5.session.names]
          == ["Planner", "Researcher", "Writer"]
          and any(w == "System" and "being retried" in t for w, t in pg5.transcript),
          "; ".join(t for w, t in pg5.transcript if w == "System"))

    plan[GROQ] = 1
    built.clear()
    pg6 = Playground(db_path=str(db))
    pg6.start("Draft a study plan", team=TEAM, max_turns=6, specify=False)
    built[GROQ].error = "401 invalid api key"
    message = refused(lambda: pg6.run_turns(1))
    plan.clear()
    check("a rejected key fails fast and keeps what was already said",
          "401" in message and pg6.turn == 0
          and [w for w, _ in pg6.transcript] == ["Planner"], message)
finally:
    playground.make_model = real_make_model
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

# --------------------------------------------------------------------------
print("Feature 1g: the classic pair is a default configuration, not a second engine")
legacy = Playground(db_path=str(db))
legacy.start("Write a small trading bot in Python", "Python Programmer", "Stock Trader",
             None, None, True, False, max_turns=3)
check("the Phase 1 and 2 arguments build a two-agent configuration",
      [(s.name, s.model) for s in legacy.team]
      == [("Stock Trader", STUB_MODEL), ("Python Programmer", STUB_MODEL)]
      and legacy.team == default_team("Python Programmer", "Stock Trader", STUB_MODEL))
legacy.run_turns(1)
check("and it runs on the team engine",
      type(legacy.session).__name__ == "TeamSession" and legacy.turn == 1
      and not hasattr(playground, "RolePlaying"))

# --------------------------------------------------------------------------
print("Feature 1g2: the default lead delegates, and the goal is the team's assignment")
check("the default Task Owner role text is pinned", LEAD_ROLE == (
    "You are the task owner: you want the task done, and you delegate it. "
    "You do not do it. Your first message is the handoff, not an attempt: pass "
    "the task to the next agent in plain words, with any constraints that "
    "matter (length, audience, format). On every later move, follow up on what "
    "was delivered: give one clear instruction for the next piece or for one "
    "specific correction. You must not answer the task yourself: never write "
    "the explanation, the content, or the solution, not even a draft or an "
    "example. Declare CAMEL_TASK_DONE only after the expert has delivered a "
    "result that completes the task. If any revision was made along the way, "
    "your last instruction before declaring CAMEL_TASK_DONE asks the expert for "
    "the complete final version in a single message, and you declare it only "
    "once that full version is in the conversation."))
check("the default Expert Assistant role text is pinned", WORKER_ROLE == (
    "You are the expert who does the work. Carry out the latest instruction "
    "you were given with a specific, concrete result, then stop and wait for "
    "the next instruction. When you revise something you produced earlier, "
    "return the complete revised version in full: never just the part that "
    "changed, and never a description of the change."))
check("the default team's lead carries that role and the expert does the work",
      legacy.team[0].role == LEAD_ROLE and legacy.team[1].role == WORKER_ROLE)
OLD_ROLES = [AgentSpec("Task Owner", "You are the task owner (the wording saved earlier).", STUB_MODEL),
             AgentSpec("Expert Assistant", "You are the expert who does the work (saved earlier).",
                       STUB_MODEL)]
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as _tmp:
    _db = os.path.join(_tmp, "roles.db")
    _pg = Playground(db_path=_db)
    _pg.start("Explain tides", team=OLD_ROLES, max_turns=3, specify=False)
    _back = Playground.reopen(_pg.session_id, _db)
    check("a session saved with earlier role text reopens with that text, not the new default",
          [s.role for s in _back.team] == [s.role for s in OLD_ROLES]
          and _back.team[0].role != LEAD_ROLE and _back.team[1].role != WORKER_ROLE)
    del _pg, _back
FRAME = ("This assignment is addressed to the team as a whole, not to whoever "
         "speaks first. Producing the work it describes (the explanation, the "
         "content, or the solution) belongs to the agent whose role is to do "
         "that work; every other agent contributes only what its own role "
         "describes.")
check("the goal phrasing is pinned",
      team_assignment("Explain why the sky is blue.", 2)
      == "The team's assignment: Explain why the sky is blue.\n\n" + FRAME
      and team_assignment("Explain why the sky is blue.", 1)
      == "Your assignment: Explain why the sky is blue.")
sharp = Playground(db_path=str(db))
sharp._on_stub = lambda: False      # as on a real model: the stub alone skips sharpening
sharp.start("Explain why the sky is blue", "Expert Assistant", "Task Owner",
            None, None, True, True, max_turns=3)     # sharpening on (stub specifier)
rulebooks = {name: agent.system_message.content for name, agent in sharp.session.agents.items()}
check("a sharpened goal reaches every agent as the team's assignment",
      bool(sharp.specified_task) and all(
          f"The team's assignment: {sharp.specified_task}\n\n{FRAME}" in text
          and "The task:" not in text for text in rulebooks.values()),
      f"sharpened goal: {sharp.specified_task!r}")
plain = Playground(db_path=str(db))
plain.start("Explain why the sky is blue", "Expert Assistant", "Task Owner",
            None, None, True, False, max_turns=3)    # sharpening off
check("an unsharpened goal is framed the same way, and sharpening stays optional",
      plain.specified_task == "" and all(
          "The team's assignment: Explain why the sky is blue\n\n" + FRAME in a.system_message.content
          for a in plain.session.agents.values()))
check("the opening prompt asks for the role's move, not for the work",
      plain._prompt_for("Task Owner") == opening_prompt("Task Owner")
      == "The session is starting and you move first, Task Owner. Make your "
         "opening move exactly as your role describes."
      and "Begin working" not in opening_prompt("Task Owner"))

# --------------------------------------------------------------------------
print("Feature 1h: the panel in the app")
os.environ["PLAYGROUND_DB"] = str(db)
hosted = playground.build_ui(default_platform="openrouter", default_model="openrouter/free")
dropdowns = [b for b in hosted.blocks.values() if type(b).__name__ == "Dropdown"
             and b.label == "Model"]
offered = {value: label for label, value in dropdowns[0].choices}
check("with the hosted settings every agent defaults to openrouter/free",
      len(dropdowns) == MAX_AGENTS and all(d.value == FREE for d in dropdowns))
check("the panel offers the larger models, labelled as paid, beside the free one",
      all(k in offered and "uses paid API credits" in offered[k] for k in LARGER)
      and "free tier, uses no credits" in offered[FREE], offered[LARGER[0]])
ui = playground.build_ui(default_stub=True)
fns = {}
for f in ui.fns.values() if isinstance(ui.fns, dict) else ui.fns:
    fns.setdefault(getattr(f, "api_name", None) or f.name, f.fn)


def inside(block, label_start: str) -> bool:
    """Is this component inside an accordion whose label starts this way?"""
    parent = getattr(block, "parent", None)
    while parent is not None:
        if type(parent).__name__ == "Accordion" and str(parent.label).startswith(label_start):
            return True
        parent = getattr(parent, "parent", None)
    return False


blocks = list(ui.blocks.values())
by_label = {}
for blk in blocks:
    by_label.setdefault(str(getattr(blk, "label", None) or getattr(blk, "value", "")), blk)
settings = [blk for blk in blocks if type(blk).__name__ == "Accordion"
            and str(blk.label).startswith("Settings")]
team_parts = [blk for blk in blocks
              if str(getattr(blk, "label", "")).startswith(("Role (", "Model", "Max turns"))
              or str(getattr(blk, "label", "")).endswith(" name")
              or (type(blk).__name__ == "Button"
                  and blk.value in ("Add agent", "Remove", "Suggest a team for this task"))
              or (type(blk).__name__ == "HTML" and getattr(blk, "label", "") == "Team workflow")]
check("the team panel lives in one Settings fold that starts collapsed",
      len(settings) == 1 and settings[0].open is False
      and len(team_parts) == 4 * MAX_AGENTS + 4
      and all(inside(blk, "Settings") for blk in team_parts),
      f"{len(team_parts)} team controls, {sum(inside(b, 'Settings') for b in team_parts)} in Settings")
check("the main screen keeps the Phase 2 layout: task, Start, and the model check outside Settings",
      not inside(by_label["What should the agents work on?"], "Settings")
      and not inside(by_label["Start"], "Settings")
      and not inside(by_label["Check team and model setup"], "Settings")
      and any(type(blk).__name__ == "Markdown" and "Team ready" in str(blk.value)
              and not inside(blk, "Settings") for blk in blocks))
check("the app builds with the team panel",
      all(name in fns for name in ("team_add", "team_remove1", "start", "preflight", "draw")),
      ", ".join(sorted(str(n) for n in fns)))


def rows(agents):
    """The panel's flat field values for a list of agents."""
    pad = agents + [{"name": "", "role": "", "model": ""}] * (MAX_AGENTS - len(agents))
    return ([a["name"] for a in pad] + [a["role"] for a in pad] + [a["model"] for a in pad])


def value(update):
    return update.get("value") if isinstance(update, dict) else update


panel_team = [dict(a, model=STUB_MODEL) for a in TEAM[:2]]
added = fns["team_add"](2, *rows(panel_team))
check("Add agent shows one more row", added[0] == 3
      and [u.get("visible") for u in added[1:1 + MAX_AGENTS]] == [True] * 3 + [False] * 3)
svg_panel, verdict = fns["draw"](2, *rows(panel_team), "5")
check("the panel draws the diagram from its rows",
      svg_panel.count('class="agent-box"') == 2 and verdict.startswith("**Team ready:**"), verdict)
svg_added, verdict = fns["draw"](added[0], *[value(u) for u in added[1 + MAX_AGENTS:]], "5")
check("a new agent appears in the diagram, and its missing role is reported",
      svg_added.count('class="agent-box"') == 3 and "has no role" in verdict, verdict)
removed = fns["team_remove1"](2, *rows(panel_team))
check("Remove takes that agent out of the rows",
      removed[0] == 1 and value(removed[1 + MAX_AGENTS]) == "Researcher")
panel_messages = {
    "empty team": fns["draw"](0, *rows([]), "5")[1],
    "unknown model": fns["draw"](2, *rows([panel_team[0], dict(panel_team[1], model="gpt-nope")]), "5")[1],
    "bad max turns": fns["draw"](2, *rows(panel_team), "-1")[1],
}
check("the panel reports each configuration error as a message",
      "team is empty" in panel_messages["empty team"]
      and "does not know" in panel_messages["unknown model"]
      and "positive whole number" in panel_messages["bad max turns"]
      and all("**Fix before starting:**" in m for m in panel_messages.values()))
check("the preflight button reports a bad team instead of raising",
      "has no role" in fns["preflight"](2, *rows([panel_team[0], dict(panel_team[1], role="")]), "5"))
ok = fns["preflight"](2, *rows(panel_team), "5")
check("the preflight button checks the team's models", "Ready to start." in ok and "used by" in ok)

import gradio as gr  # noqa: E402

start = fns["start"]
message = ""
try:
    list(start(Playground(), "Plan a picnic", [], True, True, "5"))
except gr.Error as exc:
    message = str(exc)
check("Start with an empty team shows an error, not a crash", "team is empty" in message, message)
steps = list(start(Playground(), "Plan a picnic", panel_team, False, True, "5"))
final = steps[-1]
check("Start runs the panel's team and shows its diagram on the session screen",
      [s.name for s in final[0].team] == ["Planner", "Researcher"] and final[0].max_turns == 5
      and final[5].count('class="agent-box"') == 2 and "Planner" in final[3])

# --------------------------------------------------------------------------
print("Feature 1i: failure messages are red, ordinary messages are not")
red, is_red = model_config.error_text, model_config.is_error_text
check("error_text marks text red, and the page CSS carries the same colour",
      red("x") == '<span class="pg-error" style="color:#dc2626">x</span>'
      and is_red(red("x")) and not is_red("x")
      and ".pg-error" in playground.PAGE_CSS and "#dc2626" in playground.PAGE_CSS)
check("Gradio's error pop-ups are red too, and its warnings are left alone",
      ".toast-body.error .toast-message-text" in playground.PAGE_CSS
      and "warning" not in playground.PAGE_CSS and "info" not in playground.PAGE_CSS)
check("a refused team is reported in red on the main screen",
      all(is_red(m) and red("**Fix before starting:** ")[:-7] in m
          for m in panel_messages.values()), panel_messages["empty team"])
ready_line = fns["draw"](2, *rows(panel_team), "5")[1]
check("a ready team's summary line is not red",
      "**Team ready:**" in ready_line and not is_red(ready_line), ready_line)
bad_check = fns["preflight"](2, *rows([panel_team[0], dict(panel_team[1], role="")]), "5")
good_check = fns["preflight"](2, *rows(panel_team), "5")
check("the model check shows a team problem in red and a passing check plainly",
      is_red(bad_check) and red("**Fix the item above before starting.**") in bad_check
      and "Ready to start" in good_check and not is_red(good_check), good_check[:80])
no_key = preflight(PLATFORMS, "openrouter", "openrouter/free", env={}).render()
with_key = preflight(PLATFORMS, "openrouter", "openrouter/free",
                     env={"OPENROUTER_API_KEY": "test-key-not-real"}).render()
check("a failed preflight item and its closing line are red; passing items are not",
      red("**Fix the items above before starting.**") in no_key
      and all(is_red(line) == ("Needs attention" in line)
              for line in no_key.splitlines() if line.startswith("- "))
      and any(is_red(line) for line in no_key.splitlines() if line.startswith("- "))
      and not is_red(with_key), no_key)
chat = playground.to_chat_messages(
    [("System", "Narrator unavailable: the provider refused the call."),
     ("System", "Could not suggest next moves: the provider refused the call."),
     ("System", "Turn limit reached (5 turns)."),
     ("System", "Run paused by the human supervisor."),
     ("Narrator", "Narrator unavailable: quoted by the narrator, not a failure note."),
     ("Expert Assistant", "Here is the result.")], "Expert Assistant")
check("failure notes in the session chat are red; status notes and agent turns are not",
      [is_red(m["content"]) for m in chat] == [True, True, False, False, False, False])
check("the red wording is the same text as before",
      "Narrator unavailable: the provider refused the call." in chat[0]["content"]
      and chat[2]["content"] == "**System**\n\nTurn limit reached (5 turns).")

# --------------------------------------------------------------------------
print("Feature 1j: the page background is a local photo the app serves itself")
photo = playground.BACKGROUND_FILE
check("the photo is in the repo at demo/assets/background.jpg, a JPEG of a sensible size",
      photo == Path(playground.__file__).resolve().parent / "assets" / "background.jpg"
      and photo.is_file() and photo.read_bytes()[:3] == bytes([0xFF, 0xD8, 0xFF])
      and 50_000 < photo.stat().st_size < 1_000_000, f"{photo.stat().st_size} bytes")
check("the CSS points at the local file through Gradio's file route, with no outside URL",
      f"url('/gradio_api/file={photo.as_posix()}')" in playground.PAGE_CSS
      and "http://" not in playground.PAGE_CSS and "https://" not in playground.PAGE_CSS)
check("Gradio is allowed to serve the assets folder, and only that folder",
      playground.ALLOWED_PATHS == [str(photo.parent)])
check("the photo sits under a dark overlay and the content keeps a solid surface",
      "body, gradio-app {background: linear-gradient(rgba(15, 23, 42" in playground.PAGE_CSS
      and ".gradio-container {background: var(--body-background-fill) !important"
      in playground.PAGE_CSS)
check("the earlier styling is still in the page CSS",
      "footer {display: none !important}" in playground.PAGE_CSS
      and "max-width: 1040px" in playground.PAGE_CSS and ".pg-error" in playground.PAGE_CSS
      and ".toast-body.error .toast-message-text" in playground.PAGE_CSS
      and ".eval-table" in playground.PAGE_CSS)

# --------------------------------------------------------------------------
print("Feature 1k: a click outside the open sidebar closes it")
import inspect  # noqa: E402

script = playground.SIDEBAR_JS
check("the page script listens for clicks on the whole document, once",
      script.strip().startswith("() => {") and "window.__sidebarOutsideClick" in script
      and 'document.addEventListener("click"' in script and script.count("addEventListener") == 1)
check("it acts only when the sidebar is open and the click is outside it",
      'document.querySelector(".sidebar.open")' in script
      and 'if (event.target.closest(".sidebar")) { return; }' in script)
check("it closes the sidebar through the sidebar's own toggle button",
      'sidebar.querySelector(".toggle-button")' in script and "toggle.click()" in script)
check("the app is launched with that script, and still with its CSS and photo folder",
      "css=PAGE_CSS, js=PAGE_JS, allowed_paths=ALLOWED_PATHS"
      in inspect.getsource(playground.main)
      and playground.SIDEBAR_JS.strip() in playground.PAGE_JS)
check("the app has one sidebar, at the top level, outside both tabs",
      [type(b.parent).__name__ for b in blocks if type(b).__name__ == "Sidebar"] == ["Blocks"])

# --------------------------------------------------------------------------
print("Stress-test fixes: stub sharpening, done marker, reopen state, limits, deleted sessions")
import types  # noqa: E402

from session_store import SessionStore as _Store  # noqa: E402
from team_config import DONE_TOKEN, declares_done  # noqa: E402

PAIR = [dict(name="Task Owner", role="Lead the work.", model=STUB_MODEL),
        dict(name="Expert Assistant", role="Do the work.", model=STUB_MODEL)]


class Scripted:
    """Stands in for an agent: replies from a list (the last reply repeats)."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def step(self, prompt):
        text = self.replies[0] if len(self.replies) == 1 else self.replies.pop(0)
        return types.SimpleNamespace(terminated=False, info={},
                                     msgs=[types.SimpleNamespace(content=text)])


def fresh(max_turns=3, specify=False):
    pg = Playground(db_path=str(db))
    pg.start("Describe Mars, covering its diameter.", team=PAIR, max_turns=max_turns,
             specify=specify, known=KNOWN)
    return pg


def saved_row(pg):
    store = _Store(str(db))
    try:
        return store.get_session(pg.session_id)
    finally:
        store.close()


# G1: the stub cannot sharpen a task, so on the stub the task stays as typed.
g1 = fresh(specify=True)
check("on the stub, 'sharpen the task' is skipped and the goal stays the task as typed",
      g1.specified_task == "" and g1.task_original == "Describe Mars, covering its diameter."
      and all("Lorem Ipsum" not in a.system_message.content for a in g1.session.agents.values()))
check("... and the saved row and the progress monitor use the typed task",
      saved_row(g1)["specified_task"] == "" and "Lorem" not in g1.monitor.task_text)

# G4: only a closing done marker ends a run.
check("a closing done word, alone or after a sentence, declares done",
      all(declares_done(t) for t in (DONE_TOKEN, f"Thanks, that is all. {DONE_TOKEN}",
                                     f"{DONE_TOKEN}.", f"**{DONE_TOKEN}**", f"Good.\n{DONE_TOKEN}\n",
                                     f"The plan is complete: {DONE_TOKEN}", f"All finished, {DONE_TOKEN}!",
                                     f"{DONE_TOKEN}\nThank you, team.")))
check("a message that only mentions the done word does not",
      not any(declares_done(t) for t in (
          f"I will reply {DONE_TOKEN} once you have delivered the report. Please begin.",
          f"Do not say {DONE_TOKEN} yet; there is more to do.",
          f"Tell me when you are finished and I will say {DONE_TOKEN}.", "All done, thanks!", "", None)))
g4 = fresh(5)
g4.session.agents["Task Owner"] = Scripted(
    f"I will reply {DONE_TOKEN} once you have delivered. Please begin.", f"Good work. {DONE_TOKEN}")
g4.session.agents["Expert Assistant"] = Scripted("Mars is 6,779 km across.")
g4.run_turns(1)
check("a lead that mentions the done word in its instruction does not end the run",
      not g4.done and g4.turn == 1 and g4.transcript[1][0] == "Expert Assistant")
g4.run_turns(3)
check("... and its closing done marker on the next turn does",
      g4.done and saved_row(g4)["status"] == "done")

# G2: typed instructions respect the turn limit and a pause.
g2 = fresh(2)
g2.instruct("First instruction.")
g2.instruct("Second instruction.")
check("a human-led turn that uses up the limit stops the run like any other",
      g2.turn == 2 and g2.terminated == "Turn limit reached (2 turns)"
      and saved_row(g2)["status"] == "stopped"
      and sum(1 for w, t in g2.transcript if w == "System" and t.startswith("Turn limit reached")) == 1)
check("... and a further instruction is refused, leaving the turn count at the limit",
      "finished" in refused(lambda: g2.instruct("Third instruction.")) and g2.turn == 2)
g2p = fresh(5)
g2p.set_paused(True)
before = list(g2p.transcript)
check("an instruction typed while the run is paused is refused and nothing is added",
      "paused" in refused(lambda: g2p.instruct("Go on.")) and g2p.turn == 0
      and g2p.transcript == before)
paused_send = refused(lambda: list(fns["send"](g2p, "Go on.", "Instruction to the team")))
paused_card = (g2p.__setattr__("cards", ["Summarise so far"]),
               refused(lambda: list(fns["card1"](g2p))))[1]
check("the Send button and a suggestion card are refused while paused, saving nothing",
      "Press Resume first" in paused_send and "Press Resume first" in paused_card
      and g2p.turn == 0 and saved_row(g2p)["messages"] == before, f"{paused_send} / {paused_card}")
g2p.set_paused(False)
check("after Resume the same instruction runs", len(g2p.instruct("Go on.")) > 0 and g2p.turn == 1)

# G2: a reopened session comes back as it stood.
back = Playground.reopen(g2.session_id, str(db))
check("a session that stopped at its turn limit reopens stopped",
      back.terminated == "Turn limit reached (2 turns)" and not back.done
      and back.run_turns(1) == [] and "finished" in refused(lambda: back.instruct("More.")))
back.guide("A note added after reopening.")
check("... and adding a note keeps its saved status 'stopped'",
      saved_row(g2)["status"] == "stopped")
halted = fresh(5)
halted.session.agents["Expert Assistant"] = types.SimpleNamespace(step=lambda prompt: types.SimpleNamespace(
    terminated=True, info={"termination_reasons": ["max_tokens"]}, msgs=[]))
halted.run_turns(1)
back = Playground.reopen(halted.session_id, str(db))
check("a session an agent stopped reopens stopped, with the reason",
      back.terminated == "Expert Assistant stopped: " + playground.stop_reason(["max_tokens"])
      and "['max_tokens']" not in back.terminated and back.run_turns(1) == [])
errored = fresh(5)
errored.run_turns(1)
errored.mark_failed("Error code: 402 - more credits needed")
back = Playground.reopen(errored.session_id, str(db))
back.guide("A note on the failed run.")
check("a run that ended in error reopens as failed and a note keeps its status 'error'",
      back.failed == "Error code: 402 - more credits needed" and back.terminated
      and back.run_turns(1) == [] and saved_row(errored)["status"] == "error")
held = fresh(5)
held.run_turns(1)
held.set_paused(True)
back = Playground.reopen(held.session_id, str(db))
check("a paused session reopens paused and holds until resumed",
      back.paused and back.run_turns(1) == [] and back.turn == 1)
back.set_paused(False)
check("... then runs on after Resume, and a resumed session reopens unpaused",
      len(back.run_turns(1)) > 0 and not Playground.reopen(held.session_id, str(db)).paused)
running = fresh(5)
running.run_turns(1)
back = Playground.reopen(running.session_id, str(db))
check("a session still in progress reopens runnable, as before",
      not back.terminated and not back.paused and not back.done and len(back.run_turns(1)) > 0)

# M1: a session deleted elsewhere says so, and saves nothing more.
gone = fresh(5)
gone.run_turns(1)
kept = list(gone.transcript)
_s = _Store(str(db)); _s.delete_session(gone.session_id); _s.close()
message = refused(lambda: list(fns["send"](gone, "Carry on.", "Instruction to the team")))
check("sending to a session that was deleted in another tab says it was deleted",
      "This session was deleted" in message and "FOREIGN KEY" not in message, message)
_c = sqlite3.connect(str(db))
orphans = _c.execute("SELECT COUNT(*) FROM messages WHERE session_id = ?", (gone.session_id,)).fetchone()[0]
_c.close()
check("... the typed instruction is not kept as if it had been sent, and no row is written",
      gone.transcript == kept and orphans == 0 and saved_row(gone) is None)
check("... and the run is stopped: further turns and instructions are refused",
      gone.run_turns(1) == [] and "finished" in refused(lambda: gone.instruct("Again.")))

# M5: key-shaped text in a provider's error is hidden before it is shown.
shown = playground.friendly(RuntimeError(
    "Error code: 401 - Incorrect API key provided: sk-proj-FAKEFAKE00000000fake. Check it."))
check("a provider error that quotes an API key is shown with the key hidden",
      "FAKEFAKE" not in shown and "sk-[hidden]" in shown and "API key was rejected" in shown, shown)
check("ordinary error text is shown unchanged",
      playground.friendly(RuntimeError("The task-list desk-top is empty")) == "The task-list desk-top is empty")

# --------------------------------------------------------------------------
# Regression checks for the findings of the browser UI stress test.
# U1: HTML-like names and task text are shown as typed, not rendered.
lit = playground.literal
check("literal() makes the '<' of a tag an entity and leaves other text alone",
      lit("<script>alert(1)</script>") == "&lt;script>alert(1)&lt;/script>"
      and lit("<img src=x onerror=alert(2)>") == "&lt;img src=x onerror=alert(2)>"
      and lit("a < b, 3 <5, **bold**, O'Brien \"Q\" & co") == "a < b, 3 <5, **bold**, O'Brien \"Q\" & co")
check("literal() leaves code spans and fenced code as written",
      lit("use `<b>` here") == "use `<b>` here"
      and lit("```\n<div>x</div>\n```") == "```\n<div>x</div>\n```"
      and lit("`<i>` then <i>") == "`<i>` then &lt;i>")
TAGGY = [dict(name="<script>alert(1)</script>", role="Lead the work.", model=STUB_MODEL),
         dict(name="<img src=x onerror=alert(2)>", role="Do the work.", model=STUB_MODEL),
         dict(name="O'Brien <b>bold</b>", role="Check the work.", model=STUB_MODEL)]
ready_taggy = fns["draw"](3, *rows(TAGGY), "5")[1]
check("the Team ready line shows HTML-like agent names as text",
      "Team ready" in ready_taggy and "&lt;script>alert(1)&lt;/script>" in ready_taggy
      and "&lt;img src=x" in ready_taggy and "&lt;b>bold&lt;/b>" in ready_taggy
      and "<script" not in ready_taggy and "<img" not in ready_taggy and "<b>" not in ready_taggy,
      ready_taggy)
dup_taggy = fns["draw"](2, *rows([TAGGY[2], TAGGY[2]]), "5")[1]
check("... and so does the line naming a problem with such a name",
      "Fix before starting" in dup_taggy and "&lt;b>bold&lt;/b>" in dup_taggy and "<b>bold" not in dup_taggy,
      dup_taggy)
start_dup = refused(lambda: list(fns["start"](Playground(db_path=str(db)), "Describe Mars.",
                                              [TAGGY[1], TAGGY[1]], False, True, "2", False)))
check("... and the Start refusal for such a team",
      "Cannot start" in start_dup and "&lt;img src=x" in start_dup and "<img" not in start_dup, start_dup)
tag_pg = Playground(db_path=str(db))
tag_pg.start("Summarise <script>alert(1)</script> and <img src=x onerror=alert(2)> briefly.",
             team=TAGGY, max_turns=2, specify=False, known=KNOWN)
tag_pg.run_turns(1)
_, tag_strip, tag_chat, *_rest = fns["pause"](tag_pg)
check("the status strip shows an HTML-like goal and agent names as text",
      "Summarise &lt;script>alert(1)&lt;/script> and &lt;img src=x" in tag_strip
      and "**&lt;script>alert(1)&lt;/script>**" in tag_strip and "&lt;b>bold&lt;/b>" in tag_strip
      and "<script" not in tag_strip and "<img" not in tag_strip and "<b>bold" not in tag_strip,
      tag_strip[:400])
tag_chat_text = "\n".join(m["content"] for m in tag_chat)
check("the chat shows HTML-like speaker names and message text as text",
      "**&lt;script>alert(1)&lt;/script>**" in tag_chat_text and "**&lt;img src=x onerror=alert(2)>**" in tag_chat_text
      and "<script" not in tag_chat_text and "<img" not in tag_chat_text and "<b>bold" not in tag_chat_text)
check("... while the stored transcript and team keep the names exactly as typed",
      tag_pg.team[0].name == "<script>alert(1)</script>"
      and any(w == "<img src=x onerror=alert(2)>" for w, _t in tag_pg.transcript))
check("the session's workflow diagram still escapes such names once, not twice",
      "&amp;lt;" not in fns["draw"](3, *rows(TAGGY), "5")[0]
      and "&lt;script&gt;" in fns["draw"](3, *rows(TAGGY), "5")[0])

# U2: clearing a field redraws the verdict (the redraw also listens for change).
cleared = fns["draw"](2, *rows([dict(PAIR[0], name=""), PAIR[1]]), "5")
check("a cleared agent name is named as the problem by the redraw",
      "Fix before starting" in cleared[1] and "has no name" in cleared[1], cleared[1])
draw_events = [f for f in (ui.fns.values() if isinstance(ui.fns, dict) else ui.fns)
               if getattr(f.fn, "__name__", "") == "draw"]
name_box_ids = {blk._id for blk in blocks if str(getattr(blk, "label", "")) == "Agent 1 name"}
events_by_kind = {}
for f in draw_events:
    for target in getattr(f, "targets", []):
        if target[0] in name_box_ids:
            events_by_kind[target[1]] = True
check("the redraw runs on a name box's input and on its change, so emptying it redraws",
      events_by_kind.get("input") and events_by_kind.get("change"), str(sorted(events_by_kind)))

# U3: a refusal is not a failed step.
u3 = fresh(5)
u3.set_paused(True)
refused(lambda: list(fns["send"](u3, "Go on.", "Instruction to the team")))
check("a Send refused while paused does not mark the last step as failed",
      u3.last_error == "" and u3.paused)
check("... and the activity line still says paused",
      "Paused" in str(fns["activity"](u3)) and "Failed" not in str(fns["activity"](u3)), str(fns["activity"](u3))[:200])
u3.last_error = "left over"
fns["resume"](u3)
check("Resume clears any refusal left on the activity line", u3.last_error == "" and not u3.paused)
u3b = fresh(1)
u3b.run_turns(1)
refused(lambda: list(fns["send"](u3b, "More.", "Instruction to the team")))
check("a Send refused at the turn limit does not mark the last step as failed", u3b.last_error == "")

# U4: on the stub the suggestion cards are the built-in ones.
u4 = fresh(3)
u4.run_turns(1)
check("stub suggestion cards are the three built-in cards, with no canned text",
      u4.suggest_next() == ["Summarise what we have so far", "What is the most important next step?",
                            "Give me three concrete options to choose from"]
      and u4.cards == u4.suggest_next() and not any("Lorem" in c for c in u4.cards), str(u4.cards))

# --------------------------------------------------------------------------
# Regression checks for the findings of the hosted (Render) run.
# R2: an agent's stop is worded plainly; the engine's list is never shown.
check("a stop for length is worded plainly, with what was saved and what to try",
      playground.stop_reason(["length"]) == playground.stop_reason(["max_tokens_exceeded"])
      == playground.stop_reason("max_tokens")
      and "length limit" in playground.stop_reason(["length"])
      and "transcript so far is saved" in playground.stop_reason(["length"])
      and "fewer turns or agents, or a shorter task" in playground.stop_reason(["length"]))
check("other stop reasons are worded too, and none shows a list",
      "content filter" in playground.stop_reason(["content_filter"])
      and "returned no reply" in playground.stop_reason(None)
      and "returned no reply" in playground.stop_reason([])
      and "ended the conversation (tool calls)" in playground.stop_reason(["tool_calls"])
      and not any("[" in playground.stop_reason(r) or "'" in playground.stop_reason(r).replace("provider's", "")
                  for r in (["length"], ["content_filter"], None, [], ["tool_calls"], ["a", "b"])))
r2 = fresh(5)
r2.session.agents["Expert Assistant"] = types.SimpleNamespace(step=lambda prompt: types.SimpleNamespace(
    terminated=False, info={"termination_reasons": ["length"]}, msgs=[]))
r2.run_turns(1)
_, r2_strip, r2_chat, *_r = fns["pause"](r2)
r2_page = r2_strip + "\n".join(m["content"] for m in r2_chat)
check("a run a model stopped for length says so on the strip and in the chat, with no list",
      r2.terminated.startswith("Expert Assistant stopped: the model reached its length limit")
      and "length limit" in r2_strip and "['length']" not in r2_page and "&#x27;length" not in r2_page,
      r2.terminated)
check("... its transcript is saved with the status 'stopped', and it reopens stopped",
      saved_row(r2)["status"] == "stopped" and saved_row(r2)["messages"] == r2.transcript
      and Playground.reopen(r2.session_id, str(db)).terminated == r2.terminated)

# R1: a Narrator that returns nothing, or fails, is reported in plain words.
def narrated(step):
    """Run one burst with the Narrator's model call replaced by `step`."""
    pg = fresh(2)
    pg.make_checks()
    pg.narrator = types.SimpleNamespace(step=step)
    list(fns["runall"](pg))
    notes = [t for w, t in pg.transcript if w == "System" and t.startswith("Narrator unavailable:")]
    return pg, notes


empty_pg, empty_notes = narrated(lambda prompt: types.SimpleNamespace(msgs=[], terminated=False, info={}))
check("a Narrator reply with no message is reported without the index error",
      len(empty_notes) == 1 and "returned no summary this time" in empty_notes[0]
      and "list index out of range" not in empty_notes[0] and "saved as usual" in empty_notes[0],
      str(empty_notes))
check("... and the run is unaffected: it finished, was saved, and its checks were checked",
      empty_pg.turn == 2 and empty_pg.terminated == "Turn limit reached (2 turns)"
      and saved_row(empty_pg)["status"] == "stopped"
      and saved_row(empty_pg)["messages"] == empty_pg.transcript
      and bool(empty_pg.check_results.get("results")) and empty_pg.busy == "" and empty_pg.last_error == "")
blank_pg, blank_notes = narrated(lambda prompt: types.SimpleNamespace(
    msgs=[types.SimpleNamespace(content="   ")], terminated=False, info={}))
none_pg, none_notes = narrated(lambda prompt: types.SimpleNamespace(
    msgs=[types.SimpleNamespace(content=None)], terminated=False, info={}))
check("a blank or missing Narrator text is reported the same way",
      len(blank_notes) == 1 and "returned no summary this time" in blank_notes[0]
      and len(none_notes) == 1 and "returned no summary this time" in none_notes[0])


def _index_error(prompt):
    return [][0]


def _provider_error(prompt):
    raise RuntimeError("Error code: 429 - rate limit exceeded for key sk-proj-FAKEFAKE00000000fake")


broken_pg, broken_notes = narrated(_index_error)
check("an internal error while reading the Narrator's reply is not shown raw",
      len(broken_notes) == 1 and "list index out of range" not in broken_notes[0]
      and "could not read" in broken_notes[0], str(broken_notes))
limited_pg, limited_notes = narrated(_provider_error)
check("a provider failure in the Narrator gives the usual advice, with the key hidden",
      len(limited_notes) == 1 and "free-tier limit" in limited_notes[0]
      and "FAKEFAKE" not in limited_notes[0] and saved_row(limited_pg)["status"] == "stopped",
      str(limited_notes)[:200])
short_pg, short_notes = narrated(lambda prompt: types.SimpleNamespace(
    msgs=[types.SimpleNamespace(content="OK")], terminated=False, info={}))
check("a very short Narrator reply is shown as it is",
      short_notes == [] and ("Narrator", "OK") in short_pg.transcript)
check("reply_text() reads a reply's text and refuses an empty one in plain words",
      playground.reply_text(types.SimpleNamespace(msgs=[types.SimpleNamespace(content="Hello")])) == "Hello"
      and refused(lambda: playground.reply_text(types.SimpleNamespace(msgs=[]))) == playground.EMPTY_REPLY
      and refused(lambda: playground.reply_text(None)) == playground.EMPTY_REPLY)
check("friendly() never shows an index error's text",
      "list index out of range" not in playground.friendly(IndexError("list index out of range")))

# R3: progress labels carry no fraction (Gradio prints "label -25.0%").
class _Progress:
    def __init__(self):
        self.calls = []

    def __call__(self, value, desc=None, **_kw):
        self.calls.append((value, desc))


seen = _Progress()
list(fns["runall"](fresh(3), seen))
list(fns["send"](fresh(3), "Go on.", "Instruction to the team", seen))
check("a run and a typed instruction report progress as labels only, never a fraction",
      len(seen.calls) >= 5 and all(value is None and desc for value, desc in seen.calls),
      str(seen.calls))
all_events = list(ui.fns.values() if isinstance(ui.fns, dict) else ui.fns)
chat_ids = {blk._id for blk in blocks if type(blk).__name__ == "Chatbot"}
tracked = {getattr(f, "api_name", None): [getattr(c, "_id", c) for c in (getattr(f, "show_progress_on", None) or [])]
           for f in all_events}
check("the Start, run, Send and card events draw their progress on the chat, not over the status strip",
      all(set(tracked.get(name) or []) == chat_ids and chat_ids
          for name in ("start", "runall", "send", "card1", "card2", "card3")),
      str({k: tracked.get(k) for k in ("runall", "send", "card1")}))

# R4: opening the Evaluation tab reloads the dashboard.
tab_events = [f for f in all_events
              if any(t[1] == "select" and type(ui.blocks.get(t[0])).__name__ in ("Tab", "TabItem")
                     and getattr(ui.blocks.get(t[0]), "label", "") == "Evaluation"
                     for t in getattr(f, "targets", []))]
check("selecting the Evaluation tab runs the dashboard refresh",
      len(tab_events) == 1 and tab_events[0].fn.__name__ == "on_eval_refresh",
      str([f.fn.__name__ for f in tab_events]))
before_rows = tab_events[0].fn()[0]
r4 = fresh(2)
after_rows = tab_events[0].fn()[0]
_s = _Store(str(db)); _s.delete_session(r4.session_id); _s.close()
gone_rows = tab_events[0].fn()[0]
check("... which shows a session created since, and drops one deleted since",
      f"#{r4.session_id}<" in str(after_rows) and f"#{r4.session_id}<" not in str(before_rows)
      and f"#{r4.session_id}<" not in str(gone_rows))

# R5: a preflight result is marked out of date when the team changes.
stale_events = [f for f in all_events if getattr(f.fn, "__name__", "") == "stale_preflight"]
stale_fn = stale_events[0].fn if stale_events else None
check("a shown preflight result is replaced by an out-of-date note; an empty one stays empty",
      stale_fn is not None and "team changed after this check" in stale_fn("**Offline stub** ... Ready to start.")
      and "Ready to start" not in stale_fn("**Offline stub** ... Ready to start.")
      and stale_fn("") == "" and stale_fn(None) is None)
model_box_ids = {blk._id for blk in blocks if str(getattr(blk, "label", "")) == "Model"
                 and type(blk).__name__ == "Dropdown"}
stale_model_targets = {t[0] for f in stale_events for t in getattr(f, "targets", []) if t[1] == "input"}
chained = {getattr(ui.fns[f.trigger_after] if isinstance(ui.fns, dict) else None, "fn", None)
           for f in stale_events if getattr(f, "trigger_after", None) is not None}
check("the note is raised after Add, Remove and Suggest, and when any agent's model is changed",
      len(model_box_ids) == MAX_AGENTS and model_box_ids <= stale_model_targets
      and len([f for f in stale_events if getattr(f, "trigger_after", None) is not None]) == MAX_AGENTS + 2,
      f"{len(stale_events)} events")

# --------------------------------------------------------------------------
print("Audit fixes: a run stops when the user leaves its session")


def saved_count(pg):
    return len(saved_row(pg)["messages"])


left = fresh(6)
gen = fns["runall"](left)
next(gen), next(gen)                      # the first turn has run and is on screen
count = left_count = saved_count(left)
out = fns["new_session"](left)
check("New session hands the page a fresh session and marks the old one as left",
      isinstance(out[0], Playground) and out[0] is not left and out[0].session is None
      and left.abandoned and not out[0].abandoned)
rest = list(gen)
check("the run that was going sends the page nothing more and saves nothing more",
      rest == [] and saved_count(left) == count and left.busy == ""
      and saved_row(left)["status"] == "in_progress",
      f"{len(rest)} updates, {saved_count(left)} messages (was {count})")
check("... and it takes no further turn, whoever asks",
      left.run_turns(3) == [] and left.turn == 1 and saved_count(left) == count)
reset_out = fns["reset"](fresh(2))
check("the session screen's own New session button does the same",
      isinstance(reset_out[0], Playground) and reset_out[0].session is None)

flying = fresh(6)
flying.run_turns(1)
count = saved_count(flying)


def leaves_mid_reply(prompt):
    flying.abandoned = True               # New session is pressed while this reply is on its way
    return types.SimpleNamespace(terminated=False, info={},
                                 msgs=[types.SimpleNamespace(content="A late reply.")])


flying.session.agents[flying.team[0].name].step = leaves_mid_reply
late = flying.run_turns(1)
check("a reply that arrives after the user left is discarded, not saved",
      saved_count(flying) == count and "A late reply." not in str(flying.transcript)
      and flying.turn == 1 and saved_row(flying)["status"] == "in_progress", str(late))

walked = Playground(db_path=str(db))
walked.abandoned = True
_s = _Store(str(db)); sessions_before = len(_s.all_sessions(500)); _s.close()
walked.start("Describe Mars.", team=PAIR, max_turns=2, specify=False, known=KNOWN)
_s = _Store(str(db)); sessions_after = len(_s.all_sessions(500)); _s.close()
check("a setup the user walked away from saves no session",
      walked.session_id is None and sessions_after == sessions_before)

other, running = fresh(2), fresh(6)
gen = fns["runall"](running)
next(gen), next(gen)
count = saved_count(running)
opened = list(fns["reopen"](running, other.session_id))
check("Open selected mid-run shows the session that was opened and leaves the running one",
      opened[-1][0].session_id == other.session_id and opened[-1][0] is not running
      and running.abandoned and not opened[-1][0].abandoned)
check("the run left behind cannot flip the page back, and saves nothing more",
      list(gen) == [] and saved_count(running) == count)

staying = fresh(3)
gen = fns["runall"](staying)
next(gen)
list(fns["reopen"](staying, None))        # Open pressed with nothing picked: the view is kept
finished = list(gen)
check("pressing Open with nothing picked does not stop the run in flight",
      not staying.abandoned and finished and staying.turn == 3
      and saved_row(staying)["status"] == "stopped", f"turn {staying.turn}")

doomed = fresh(6)
gen = fns["runall"](doomed)
next(gen), next(gen)
deleted_out = fns["delete_session"](doomed, doomed.session_id)
check("deleting the open session mid-run ends its run quietly, with a fresh setup",
      doomed.abandoned and list(gen) == [] and deleted_out[0] is not doomed
      and deleted_out[0].session is None and saved_row(doomed) is None)
bystander, keeper = fresh(2), fresh(3)
gen = fns["runall"](keeper)
next(gen)
fns["delete_session"](keeper, bystander.session_id)
check("deleting another session leaves the run in flight alone",
      not keeper.abandoned and list(gen) and keeper.turn == 3 and saved_row(bystander) is None)

restart = list(fns["start"](left, "Describe Venus.", PAIR, False, True, "2", False))
check("Start never reuses a session that was left: it begins a fresh one",
      restart[-1][0] is not left and not restart[-1][0].abandoned
      and restart[-1][0].session_id not in (None, left.session_id)
      and saved_row(restart[-1][0])["task_original"] == "Describe Venus."
      and saved_count(left) == left_count and left.turn == 1)
leaving = {getattr(f, "api_name", None): [type(c).__name__ for c in getattr(f, "inputs", [])]
           for f in all_events}
check("both New session buttons tell the app which session is being left",
      leaving.get("reset") == ["State"] and leaving.get("new_session") == ["State"],
      str({k: leaving.get(k) for k in ("reset", "new_session")}))

# --------------------------------------------------------------------------
print("Audit fixes: the done marker's other spellings, names in the strip, small scripts")
from evaluation import outcome_of  # noqa: E402
from team_config import declares_done  # noqa: E402

check("the done marker in angle brackets, CAMEL's own spelling of it, is recognised",
      declares_done("<CAMEL_TASK_DONE>") and declares_done("**<CAMEL_TASK_DONE>**")
      and declares_done("The brief is complete. <CAMEL_TASK_DONE>")
      and outcome_of("in_progress", [("Task Owner", "Thanks. <CAMEL_TASK_DONE>")], "Task Owner")[0] == "done")
check("the marker opening a line, with a closing remark after it, is recognised",
      declares_done("CAMEL_TASK_DONE. Thank you for the thorough brief!")
      and declares_done("CAMEL_TASK_DONE - the task is complete.")
      and declares_done("Thanks for the revision.\nCAMEL_TASK_DONE! Great work."))
check("a mention is still not a declaration, in either spelling",
      not declares_done("I will say <CAMEL_TASK_DONE> once you have delivered. Please begin.")
      and not declares_done("Then I will say <CAMEL_TASK_DONE>.")
      and not declares_done("CAMEL_TASK_DONE will follow once the brief is complete.")
      and not declares_done("CAMEL_TASK_DONE once you finish, please.")
      and not declares_done("CAMEL_TASK_DONE_NOW. Thanks.")
      and not declares_done("CAMEL_TASK_DONE.md is the file to write next.")
      and not declares_done("CAMEL_TASK_DONE-style endings are not needed yet."))

mixed = fresh(2)
mixed.mode = ("Mixed models: Task Owner: STUB MODEL; <img src=x onerror=alert(1)>"
              "<b>Bold Expert</b>: openrouter/free via openrouter")
strip = str(fns["activity"](mixed))
check("an agent's name in the strip's Mixed models line is shown as text, not as markup",
      "Mixed models" in strip and "<img" not in strip and "<b>Bold" not in strip
      and "&lt;img src=x" in strip and "&lt;b>Bold Expert" in strip)
check("the app sends Gradio no usage statistics", ui.analytics_enabled is False)

import check_env  # noqa: E402

here = Path(__file__).resolve().parent
submodule = here.parent / "camel"
commit = check_env.camel_commit(submodule)
check("check_env names CAMEL's commit only for a real checkout of the submodule",
      check_env.camel_commit(here).startswith("not available")       # a plain folder inside this repo
      and ((submodule / ".git").exists() and len(commit) >= 7 and all(c in "0123456789abcdef" for c in commit)
           or commit.startswith("not available")), commit)
check("a placeholder from an example file is not reported as a key",
      not check_env.real_key("sk-your-key-here") and not check_env.real_key("  ")
      and check_env.real_key("abc123"))
example = (here.parent / ".env.example").read_text(encoding="utf-8")
check("the example .env sets nothing until a line is uncommented",
      not [line for line in example.splitlines() if line.strip() and not line.lstrip().startswith("#")])
import subprocess  # noqa: E402

zero = subprocess.run([sys.executable, str(here / "role_playing_demo.py"), "--stub", "--turns", "0"],
                      capture_output=True, text=True, timeout=600,
                      env={**os.environ, "PYTHONUTF8": "1"})
check("the stub demo with --turns 0 ends cleanly instead of crashing",
      zero.returncode == 0 and "Finished after 0 turn(s)." in zero.stdout, zero.stderr[-200:])

# --------------------------------------------------------------------------
print("Audit fixes: Ollama is local only")
ollama_built = {}
model_config.build_model(lambda **kw: ollama_built.update(kw), "ollama", "llama3.1:8b")
check("Ollama is always built with an explicit local address",
      ollama_built.get("url") == model_config.OLLAMA_URL == "http://localhost:11434/v1"
      and ollama_built["model_config_dict"] == {"max_tokens": 4096}, str(ollama_built))
HOSTED = {"PORT": "10000"}
OLLAMA_KEY = "ollama:llama3.1:8b"
blocked = model_config.preflight(PLATFORMS, "ollama", "llama3.1:8b", env=HOSTED)
check("a hosted copy with no local server does not offer Ollama, and preflight says why",
      OLLAMA_KEY in known_models(PLATFORMS, env={})
      and OLLAMA_KEY not in known_models(PLATFORMS, env=HOSTED)
      and OLLAMA_KEY in known_models(PLATFORMS, env={**HOSTED, "OLLAMA_BASE_URL": "http://10.0.0.5:11434/v1"})
      and not blocked.ok and model_config.LOCAL_ON_HOST in blocked.render()
      and model_config.preflight(PLATFORMS, "ollama", "llama3.1:8b", env={}).ok)
_saved_port = os.environ.get("PORT")
os.environ["PORT"] = "10000"
try:
    try:
        model_config.build_model(lambda **kw: None, "ollama", "llama3.1:8b")
        refused = ""
    except ValueError as exc:
        refused = str(exc)
finally:
    if _saved_port is None:
        os.environ.pop("PORT", None)
    else:
        os.environ["PORT"] = _saved_port
check("... and it cannot be built there at all, so no prompt can go anywhere else",
      refused == model_config.LOCAL_ON_HOST, refused)

# --------------------------------------------------------------------------
print("Audit fixes: the console model chooser, the environment check and the demo script")
import builtins  # noqa: E402
import contextlib  # noqa: E402
import getpass as _getpass  # noqa: E402
import io  # noqa: E402

FAKE_KEY = "sk-or-v1-FAKEFAKE-typed-at-the-hidden-prompt"
KEY_VARS = [var for var, _default in PLATFORMS.values() if var] + ["MISTRAL_API_KEY", "MODEL_PLATFORM", "MODEL_NAME"]


def chooser(*args, answers=(), secret="", make=None, env=None, **kwargs):
    """Run playground.choose_model with scripted console answers. `make` stands in
    for make_model when the check is about the chooser's own logic. Returns what
    came back (or the exception), everything printed, the prompts shown, and what
    make_model was asked to build (with the key it would have found)."""
    todo, prompts, built = list(answers), [], []
    real_input, real_getpass, real_make = builtins.input, _getpass.getpass, playground.make_model

    def scripted_input(prompt=""):
        prompts.append(prompt)
        return todo.pop(0)

    def scripted_getpass(prompt=""):
        prompts.append(prompt)
        return secret

    def recording_make(platform, model_name, stub=False):
        key_var = PLATFORMS.get(platform, (f"{(platform or '').upper()}_API_KEY", None))[0]
        built.append((platform, model_name, stub, os.environ.get(key_var, "") if key_var else None))
        return make(platform, model_name, stub)

    builtins.input, _getpass.getpass = scripted_input, scripted_getpass
    if make is not None:
        playground.make_model = recording_make
    os.environ.update(env or {})
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            try:
                result = playground.choose_model(*args, **kwargs)
            except Exception as exc:
                result = exc
    finally:
        builtins.input, _getpass.getpass, playground.make_model = real_input, real_getpass, real_make
        for name in KEY_VARS:                 # as at the top of this file: no key outlives a check
            os.environ[name] = ""
    return result, printed.getvalue(), prompts, built


built_ok = lambda platform, model_name, stub: ("MODEL", f"{model_name} via {platform}")  # noqa: E731
names = list(PLATFORMS)

result, printed, prompts, built = chooser(stub=True)
check("the chooser's stub switch returns the offline stub and asks nothing",
      "STUB MODEL" in result[1] and prompts == [] and printed == "")
missing, _printed, prompts, _built = chooser(interactive=False)
from_env, *_ = chooser(interactive=False, env={"MODEL_PLATFORM": "groq"})
from_arg, *_ = chooser("openrouter", interactive=False, env={"MODEL_PLATFORM": "groq"})
check("without a console it never asks: the default is openai, and a missing key is named",
      isinstance(missing, ValueError) and "OPENAI_API_KEY is not set" in str(missing) and prompts == [])
check("MODEL_PLATFORM picks the provider, and an argument overrides it",
      isinstance(from_env, ValueError) and "GROQ_API_KEY is not set" in str(from_env)
      and isinstance(from_arg, ValueError) and "OPENROUTER_API_KEY is not set" in str(from_arg))

fourth = names[3]
result, printed, prompts, built = chooser(answers=["4"], secret=FAKE_KEY, make=built_ok)
check("at a console it lists every provider and takes the choice by number",
      all(name in printed for name in names) and built[0][:3] == (fourth, PLATFORMS[fourth][1], False)
      and result == ("MODEL", f"{PLATFORMS[fourth][1]} via {fourth}"), str(built[0][:3]))
check("the key is asked for at a hidden prompt, used for the build, and never printed",
      built[0][3] == FAKE_KEY and any("(hidden)" in p and PLATFORMS[fourth][0] in p for p in prompts)
      and FAKE_KEY not in printed and not any(FAKE_KEY in p for p in prompts)
      and os.environ.get(PLATFORMS[fourth][0]) == "")
result, printed, prompts, built = chooser(answers=["nope", "0", "OpenRouter"], secret=FAKE_KEY, make=built_ok)
check("an unknown provider is asked again, and a name works as well as a number",
      printed.count("is not a known platform, try again.") == 2 and built[0][0] == "openrouter")
result, printed, prompts, built = chooser(answers=["x", "y", "z"], secret=FAKE_KEY, make=built_ok)
check("after three unknown answers it falls back to openai and says so",
      "Falling back to openai." in printed and built[0][:2] == ("openai", PLATFORMS["openai"][1]))
result, printed, prompts, built = chooser("mistral", answers=["mistral-small-latest"], secret=FAKE_KEY, make=built_ok)
check("a provider with no default model asks for the model name",
      "Model name on mistral: " in prompts and built[0][:2] == ("mistral", "mistral-small-latest")
      and built[0][3] == FAKE_KEY)
result, printed, prompts, built = chooser("ollama", make=built_ok)
check("a local provider is not asked for a key",
      built[0][:2] == ("ollama", PLATFORMS["ollama"][1]) and built[0][3] is None
      and not any("hidden" in p for p in prompts))


def needs_sdk(platform, model_name, stub):
    raise ImportError("No module named 'mistralai'")


result, *_ = chooser("mistral", "mistral-small-latest", secret=FAKE_KEY, make=needs_sdk)
check("a backend whose own package is missing is reported with what to install",
      isinstance(result, ImportError) and "'mistral' backend needs an extra package" in str(result)
      and "mistralai" in str(result))

report = io.StringIO()
with contextlib.redirect_stdout(report):
    env_code = check_env.main()
check("check_env runs to the end with no key: package ready, real-model demos blocked",
      env_code == 0 and "CAMEL version" in report.getvalue() and "CAMEL commit" in report.getvalue()
      and "OPENAI_API_KEY: NOT SET" in report.getvalue() and "BLOCKED" in report.getvalue(),
      f"exit code {env_code}")
import role_playing_demo  # noqa: E402

real_argv, demo_out = sys.argv, io.StringIO()
sys.argv = ["role_playing_demo.py", "--stub", "--turns", "1"]
try:
    with contextlib.redirect_stdout(demo_out):
        role_playing_demo.main()
finally:
    sys.argv = real_argv
check("the demo script's stub run takes one turn and says it finished",
      "Finished after 1 turn(s)." in demo_out.getvalue()
      and demo_out.getvalue().count("[turn 1]") == 2 and "[turn 2]" not in demo_out.getvalue())

# --------------------------------------------------------------------------
print()
if FAILURES:
    print(f"RESULT: {len(FAILURES)} check(s) failed: {FAILURES}")
    sys.exit(1)
print("RESULT: all checks passed")
