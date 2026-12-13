# SENG 691 – Group 3 – CAMEL Multi-Agent Framework (Phases 1 to 3)

Phase 3 (due **Sunday, Dec 13, 2026, 11:59 PM EST**) adds two features to the
Phase 2 Playground:

1. **Visual multi-agent workflow and team configuration**, including the
   orchestrator that proposes specialists for a task.
2. **Session evaluation and model comparison dashboard**, including the
   correctness screen.

The `main` branch holds the Phase 3 build. **Phase 3 quick start** below has
the exact setup, run and test commands; the two feature sections after it
describe what was built and its limits.

Phase 2 (submitted Sunday, Nov 15, 2026) implemented the three
enhancements the Phase 1 future plan proposed: persistent sessions, progress
monitoring with run controls, and model configuration with preflight checks
and automatic retry. See **Phase 2 enhancements** below for what was built
and how it was verified. Statements in the Phase 2 and Phase 1 sections
describe those phases as submitted and are labelled where Phase 3 changed
something.

Phase 1 (submitted Tuesday, Oct 27, 2026) built and deployed the CAMEL agent
framework in a working environment, with a reproducible demo of its main
behaviour (two LLM agents role-playing to solve a task) and the future plan
that Phase 2 then implemented. The Phase 1 material below is kept as the
reproduction and design record for that work.

This repository contains **our setup, demo scripts and notes**. The upstream
CAMEL source is included as a git submodule pinned to an exact commit, so the
team can read the framework code for the report without us copying 2,000+
upstream files into our own history.

## Phase 3 quick start

Everything in this section runs on CAMEL's offline stub model. No API key is
needed, nothing is charged, and no model provider is contacted: the test
suites blank every provider key before they start, so a key in your shell or
in a `.env` file is never used by them. Only the setup step needs the
internet, to download the packages.

### 1. Set up

Prerequisites: `git` and [`uv`](https://docs.astral.sh/uv/), both on PATH
(`git --version` and `uv --version` must each print a version). `uv`
downloads Python 3.10 itself.

```bash
git clone https://github.com/jamelski1/camel.git
cd camel
./setup.sh                  # Linux / macOS
```

```powershell
git clone https://github.com/jamelski1/camel.git
cd camel
powershell -ExecutionPolicy Bypass -File .\setup.ps1     # Windows
```

Windows PowerShell blocks local scripts by default ("running scripts is
disabled on this system"); the command above lifts that rule for this one
run only and changes no setting. In PowerShell 7 (`pwsh`) plain
`.\setup.ps1` also works.

The script runs five commands: fetch the pinned CAMEL submodule
(`git submodule update --init --depth 1 camel`), install Python 3.10, create
`.venv`, install CAMEL from the submodule in editable mode, and install
Gradio 6.30.0. Both installs take every package version from
`constraints.txt`, so a later clone gets the environment the suites were
verified on. Without `uv`, use Python 3.10 or 3.11 and
`pip install -r requirements.txt -c constraints.txt` in a virtual
environment (CAMEL then comes from PyPI at the same version, and the
submodule is not needed).

The commands below use `.venv/bin/python`. On Windows use
`.venv\Scripts\python.exe` instead.

### 2. Run the app in stub mode

```bash
.venv/bin/python demo/check_env.py             # prints Python, CAMEL 0.2.91a7, and whether a key is set
.venv/bin/python demo/playground.py --stub     # opens http://127.0.0.1:7860
```

`--stub` makes every agent default to CAMEL's offline stub model, which
replies with canned text. It exercises the whole app (team panel, workflow
diagram, orchestrator, saved sessions, Evaluation tab, correctness screen)
without calling any model provider, and the app sends Gradio no usage
statistics. It is a plumbing test, not a demonstration of model quality. Add `--no-browser` to stop the app opening a browser tab, and
`--port N` to use another port.

### 3. Run the offline tests

```bash
.venv/bin/python demo/test_phase2.py         # Phase 2 enhancements: 26 checks
.venv/bin/python demo/test_phase3.py         # Feature 1, team configuration and workflow: 211 checks
.venv/bin/python demo/test_orchestrator.py   # Feature 1, orchestrator: 63 checks
.venv/bin/python demo/test_evaluation.py     # Feature 2, evaluation and comparison dashboard: 83 checks
.venv/bin/python demo/test_correctness.py    # Feature 2, correctness screen: 134 checks
.venv/bin/python demo/test_activity.py       # activity indicator: 51 checks
.venv/bin/python demo/benchmark_phase2.py    # Phase 2 benchmarks (prints tables, ends with DONE)
```

Each suite is a plain Python script: it prints one `[PASS]` or `[FAIL]` line
per check, ends with `RESULT: all checks passed`, and exits 0 only when every
check passed. The counts are the `[PASS]` lines of the Phase 3 build (568 in
all, 0 failed, on 2026-12-13; 454 before the 114 checks added for the fixes
from the pre-submission stress tests, the hosted trial run and the final
code audit, and for the console model chooser the suites had not
exercised). The suites use temporary databases and never
touch `data/sessions.db`. They blank every provider key variable before
anything is imported and count tokens locally, so they need no network at
all, whatever keys the shell or a `.env` file holds. On 2026-12-13 both
setup scripts were run from a fresh clone, `setup.ps1` on Windows 11 and
`setup.sh` on Ubuntu 26.04 (WSL 2), and all 568 checks passed on each. `test_phase2.py` had 19 checks when Phase 2 was
submitted; Phase 3 added five for pause and resume on a live run and two
for hiding key-shaped text in error messages.

### 4. Environment variables

None is needed for stub mode or the tests. For a real model, copy
`.env.example` to `.env`, uncomment the key line for your provider and put
your own key on it (every line in the example is commented out, so an
unedited copy sets nothing); `.env` is ignored by git and must never be
committed.

| Variable | Used for |
|---|---|
| `MODEL_PLATFORM` | provider the app and demo default to (`openai` when unset; the hosted app sets `openrouter`) |
| `MODEL_NAME` | model on that provider (each provider has a default) |
| `OPENAI_API_KEY` | key for OpenAI models |
| `OPENROUTER_API_KEY` | key for OpenRouter models, free and paid |
| `GROQ_API_KEY`, `GEMINI_API_KEY`, `CEREBRAS_API_KEY`, `ANTHROPIC_API_KEY` | other providers, demo script and notebook only |
| `OLLAMA_BASE_URL` | address of a local Ollama server (default `http://localhost:11434/v1`); a hosted copy offers Ollama only when this is set |
| `PLAYGROUND_DB` | path of the saved-session database (default `data/sessions.db`) |
| `PLAYGROUND_USER`, `PLAYGROUND_PASSWORD` | login for a hosted copy; no login is asked when the password is unset |
| `PORT` | set by the host; the app then listens on `0.0.0.0:$PORT` |

### 5. Dependencies

| Component | Version | Source |
|---|---|---|
| Python | 3.10 (`uv` installs the newest 3.10 patch release: 3.10.19 on our Windows machine and 3.10.22 on Linux on 2026-12-13; the hosted copy uses 3.11.9) | installed by `uv` |
| CAMEL (`camel-ai`) | 0.2.91a7 | `camel/` submodule at upstream commit `797296a`, editable install |
| Gradio | 6.30.0 | PyPI |
| python-dotenv | 1.2.4 | installed with CAMEL |
| openai SDK | 2.54.0 | installed with CAMEL |
| SQLite | Python standard library `sqlite3` | no install |
| notebook | 7.6.3 | optional, only for the two notebooks |

`requirements.txt` and `requirements-render.txt` pin the same CAMEL and
Gradio versions for a plain `pip` install and for the hosted copy.
`constraints.txt` pins every installed package, CAMEL's own dependencies
included (186 exact versions, with markers for Windows, Linux and macOS);
`setup.sh` and `setup.ps1` install from it.

### 6. Phase 3 limitations

- The stub model returns canned text, so stub runs fail the correctness
  checks and say nothing about model quality. On the stub the "Sharpen the
  task first" step is skipped (the stub cannot sharpen anything), so the goal
  and the checks stay the task as typed.
- The correctness screen grades the last message of the second agent in run
  order (the only agent of a one-agent team), skipping a message that is only
  the done signal. A team ordered so that a later agent writes the result, or
  a follow-up question answered after the run, is graded on that message.
- A run ends as done only when the lead closes a message with
  `CAMEL_TASK_DONE`, puts it alone on a line, or opens a line with it as a
  sentence of its own (`CAMEL_TASK_DONE. Thank you!`); angle brackets around
  it (`<CAMEL_TASK_DONE>`) are accepted. Mentioning the word inside a
  sentence does not end the run.
- Leaving a session while it is running (New session, Open selected, or
  deleting the open session) stops that run: the reply still on its way is
  discarded, nothing more is saved, and the session stays `in_progress` as
  it stood, so it can be reopened and continued. A model call already in
  flight cannot be interrupted, so the next Start or Run all begins once
  that call has returned. There is no separate Stop button; Pause holds a
  run without leaving it.
- Ollama models run on the user's own machine. The app always calls the
  local address (`OLLAMA_BASE_URL`, default `http://localhost:11434/v1`),
  and a hosted copy does not offer Ollama unless that variable is set.
- With a real model, CAMEL downloads a tokenizer file the first time it
  counts tokens. Stub runs and the test suites do not need it.
- The Evaluation tab covers the newest 200 saved sessions and the sidebar
  lists the 50 most recently updated.
- The dashboard's numbers describe what a session did. They are not a
  quality score, and tokens, cost and response time are not saved.
- Correctness checks are written by a model, so a wrong expected value can
  fail a correct answer. Comparison runs write no correctness checks.
- Paid models are used only when a user picks one and supplies a key with
  credit. The offline suites do not call them.
- On the hosted copy the saved-session list is shared by all visitors and is
  wiped when the service restarts.
- The app runs one **Run all turns** at a time across all visitors: a second
  visitor's run waits until the first one's ends (checked locally with two
  browsers).
- A team has at most six agents, and the orchestrator adds at most two
  specialists.

## Try it live

**Hosted Playground: https://camel-playground.onrender.com** (login name
`group3`; the password is shared with the team and the course staff). Type any
task, press Start, and watch a team of CAMEL agents (two by default) work on
it, or take the instruction seat yourself. It runs on Render's free plan, so the first visit
after a quiet period takes up to a minute to wake.

**Demo video (Phase 1):** https://drive.google.com/file/d/1jsQBaKJzxOgjVpOkQbZcRezwolk6Fwi-/view
(Google Drive) walks through the notebook run and the Playground.

**Phase 2 demo video:** https://drive.google.com/file/d/1i9ZylyeT1iwc3myuymWmPxV66DeHX-xR/view
(Google Drive) walks through the three enhancements running in the app's
offline test mode. It is also submitted with the Phase 2 report through
Blackboard.

No account needed to read the demo: the notebook
[demo/role_playing_demo.ipynb](demo/role_playing_demo.ipynb) is committed with
the outputs of a real 5-turn run, or
[open it in Colab](https://colab.research.google.com/github/jamelski1/camel/blob/main/demo/role_playing_demo.ipynb)
to run it with your own key.

## Phase 3, Feature 1: visual multi-agent workflow and team configuration

This is the Phase 3 code on `main`. It was developed on a `phase3` branch of
the team's private working repository; this public repository has `main`
only.
Phases 1 and 2 ran a fixed pair of agents. Feature 1 lets the user define the
team on screen and see it as a diagram before running it.

**The main screen stays as simple as in Phase 2**: the task box, one collapsed
fold, Start, and the model check. The fold is **Settings: team, models, max
turns, and run options**; the team panel, the workflow diagram and the run
options are all inside it, one click away. A one-line summary of the team (or
of the problem to fix) stays above Start.

**Team configuration panel** (in Settings, `demo/playground.py`). Add or
remove agents (one to six), and give each a name, a role (its system prompt),
and a model chosen from the models `demo/model_config.py` knows: the default
model of every provider in the platform table, the deployment's own
`MODEL_NAME` / `--model`, and the offline stub. Set the session's **max
turns** in the same panel. Agents move in the order listed, once each per
turn; agent 1 leads, opens every turn, and decides when the task is done.
**Suggest a team for this task** asks the orchestrator (below) to propose
specialists to add to the core pair.

**Workflow diagram** (`demo/team_config.py`). An inline SVG drawn from the
panel's rows and nothing else: your task, one box per agent in run order with
its role and model, an arrow from each to the next, the loop back for the next
turn with the max turns, and the Narrator. It redraws on every edit, and the
session screen shows the same diagram for the running (or reopened) session.
No front-end framework was added.

**The run uses the configuration.** Start runs exactly the agents, roles,
models and turn limit on the panel. The engine is one `ChatAgent` per
configured agent, each on its own model; there is no second, fixed team. The
pair from Phases 1 and 2 is the panel's default team, and the old
`Playground.start(task, assistant_role, user_role, ...)` call builds that same
two-agent configuration.

**Saved with the session.** `demo/session_store.py` stores the team as JSON
in a new `team_config` column (older databases are migrated in place), so a
reopened session comes back with its agents, roles, models and max turns. A
session saved before Phase 3 reopens as its two-agent team.

**Errors are messages, not crashes.** An empty team, an agent with no name
or no role, a model name the configuration does not know, and a max turns
value that is not a positive whole number are each reported in the one-line
summary above Start as you edit, and again by Start, which refuses to run and saves nothing.

Every Phase 2 behaviour runs on the configured team: preflight at Start (now
for every model the team uses), save and reopen, pause and resume, Narrator
progress flags, and retry.

### Bigger models, one click away

Infrastructure does not replace capability: a weak model with a good team
around it still fails. So each agent's model list offers four larger models
next to the free tier, all through OpenRouter (the platform the hosted app
uses, so the one `OPENROUTER_API_KEY` covers them):

| Model (OpenRouter id) | What it is | Cost |
|---|---|---|
| `openrouter/free` | OpenRouter's router over its free models; **the default** | free tier, uses no credits |
| `anthropic/claude-sonnet-5.5` | Anthropic Sonnet class | paid API credits |
| `openai/gpt-6.2-sol` | OpenAI GPT class | paid API credits |
| `openai/gpt-4o` | GPT-4 class (GPT-4o; OpenRouter no longer serves the original `openai/gpt-4`) | paid API credits |
| `meta-llama/llama-4-maverick` | large open model | paid API credits |

The panel labels each of the four "larger model ..., uses paid API credits"
and the free one "free tier, uses no credits". No default changed:
`openrouter/free` is still what the hosted app and OpenRouter's entry in the
platform table start with. The ids were checked against OpenRouter's public
model catalog on 2026-12-06 (the list is `LARGER_MODELS` in
`demo/model_config.py`; catalogs change, so re-check an id that starts
failing). The orchestrator picks specialist models from the same list: by
default the session's model, and for a demanding task it may give one
stronger model to the one specialist whose work carries the result, in which
case its reason line says so.

**Completion token limit.** Every model the Playground builds asks for at
most `MAX_COMPLETION_TOKENS` (4096) completion tokens, on every provider.
Without a limit a request asks for the model's own maximum, and OpenRouter
refuses a paid call (error 402) unless the balance covers the whole requested
amount. The constant, and `COMPLETION_TOKEN_OVERRIDES` for a provider or model
that needs another value, are in `demo/model_config.py`.

### The orchestrator

`demo/orchestrator.py`. The CAMEL pair, the **Task Owner** who delegates and
the **Expert Assistant** who does the work, is always the core of the team.
The orchestrator is an agent that reads the task before the session starts
and proposes specialists to add to that pair, only when the task calls for
them. In Settings, **Suggest a team for this task** runs it on the task in
the box, using the model selected for agent 1.

Its rules are conservative, stated in its instructions and enforced in code:

- The core pair is always present and never renamed or duplicated.
- A specialist is proposed only for a distinct skill the task clearly needs:
  verifying factual claims, critiquing long-form writing, planning a
  multi-part task, or testing code.
- A simple or single-step task gets no additions.
- One case is not left to judgement: a task that explicitly asks for its
  facts to be checked, verified, fact-checked or double-checked, or asks for
  a list of claims to verify, gets a Fact Checker whose job is to actually
  check the claims in the result, not merely list them.
- Never more than two additions, never two with the same specialty, and never
  a second generalist.

The orchestrator writes each specialist's role itself. The code then
completes it with the duties every specialist has: it speaks after the Expert
Assistant, addresses only its specialty, hands back a stated result (a
checker: the claims verified and any it could not verify; a critic: the
specific changes it recommends), and never redoes the expert's work. The
model is asked for strict JSON and the answer is read defensively: a proposal
with an unknown model, a reserved or duplicate name, an empty role, or a role
that tells the specialist to redo the work is dropped and the reason shown. If
the answer cannot be read at all, the core pair is kept and the panel says so.

**You approve the team before anything runs.** The proposal only fills the
agent rows in Settings (core pair first, then the specialists), and the
orchestrator's reasons appear above the diagram, including when the answer is
"no additions" and why. Edit or remove any row, then press Start. Nothing is
added silently, nothing starts on its own, and the session saves the team
that actually ran. With the offline stub model the orchestrator uses a
documented keyword stand-in instead of a model call, so the flow works with
no key; its message on the panel says so.

```bash
.venv/bin/python demo/playground.py --stub     # offline: every agent defaults to the stub model
.venv/bin/python demo/test_phase3.py           # Feature 1 checks, offline, no key
.venv/bin/python demo/test_orchestrator.py     # orchestrator checks, offline, no key
.venv/bin/python demo/test_phase2.py           # the Phase 2 suite still passes (19 checks at Phase 2, 26 now)
```

On Windows use `.venv\Scripts\python.exe` in place of `.venv/bin/python`.
The sections below describe Phase 2 and Phase 1 as submitted; where they
mention the provider dropdown, the model box, or the turn-limit slider, the
Phase 3 build has the team panel instead.

## Phase 3, Feature 2: evaluation and model comparison

The **Evaluation** tab sits beside the Playground tab; the setup and session
screens are unchanged. It is an evaluation instrument: its job is to put the
same task, run under different configurations, side by side on equal footing
(the core pair against the orchestrator's team; the free model against a
larger one).

**What it measures.** Everything is read or counted from what a session
already saves (`demo/evaluation.py`):

- **Outcome:** declared done, stopped at the turn limit, stopped by the user
  (paused and not resumed), or ended in error. Two more exist because the
  data has them: stopped for another reason (an agent ended the run), and
  not finished (a session simply left where it was).
- **Turns** completed against the session's own limit, and **messages per
  agent**.
- **Team shape:** the core pair, or the pair plus specialists, with the
  models used.
- **Verification specialist messages**, where a fact checker was on the team.
- **Transcript size in words**, as a rough stand-in for cost.
- **Aggregates** per model and per team shape: sessions, how many were
  declared done, and the average turns of those.

The tab shows the saved sessions newest first, the two aggregate tables, and
a side-by-side comparison of any two sessions you pick.

**How a comparison run works.** Under "Run a comparison", type one task and
pick two configurations. A configuration is a team (the core pair, or the
team the orchestrator proposes for that task) and one model that every agent
in it uses. Both runs default to the free model, the plan above the button
names the models and says which ones use paid credits, and nothing runs
until you press **Run both and compare**. The app then runs the task under
A, then under B, through the same engine as any session, and saves both as
ordinary sessions tagged as one comparison, selected for you in the
side-by-side view. To keep the two runs equal, the task is run as typed (no
sharpening step) and without the Narrator. If a run fails, the failure is
saved as that run's outcome and shown in red, and the other run still
completes.

**The honest limit.** These numbers describe what the sessions did. They are
not a quality score: a session that was declared done in two turns is not
shown to be better than one that took five, and "declared done" means the
Task Owner said so, not that the result is correct. Read the transcripts to
judge the results. Tokens, cost, and response time are not shown because the
app does not save them. Only comparison runs record a failure as an outcome;
an ordinary session that hits an error stays "not finished".

**Data.** One field was added to the session row: `run_group`, the tag the
two sessions of a comparison share (empty for every other session), migrated
in place like `team_config`. A failed comparison run is saved with the
status `error`.

```bash
.venv/bin/python demo/test_evaluation.py       # evaluation checks, offline, no key
```

### The correctness screen

The dashboard's metrics describe what a session did. The correctness screen
asks a different question of one run: does the deliverable say what the task
called for? It works like a unit test report (`demo/correctness.py`).

- **Spec-first.** At Start, before any agent has spoken, one call on the
  run's selected model (the first agent's) writes at most 8 checks from the
  task text alone: the sharpened goal when sharpening ran, otherwise the task
  as typed. The checks never see the transcript or an answer, so they cannot
  be fitted to what the team produced. A malformed check is dropped with the
  reason kept; if the call fails, the run has no checks and goes on as before.
- **Two kinds of check.** A *value* check names a quantity, the expected
  number, its unit, and a tolerance (2 percent when none is given). A
  *coverage* check is a requirement from the task's wording. The test maker
  is required to add a definition check for any quantity with more than one
  standard definition (a day as a rotation period or a solar day, say): a
  coverage check that the deliverable states which definition it used.
- **Guaranteed by the system.** Coverage checks for the elements the task
  explicitly asks for (the items it lists after "covering" or "including",
  and anything it says to list or end with) are guaranteed by the system, not
  left to the model's choice. The code reads those elements from the task.
  An element counts as covered by a matching coverage check or by a value
  check on the same quantity, and the system writes a coverage check of its
  own only when neither is present. When the suite is over 8, value checks
  are left out first (the last returned going first, and never one that
  stands for an element of the task), then the model's other coverage
  checks, then definition checks; the task-explicit coverage checks are
  never left out.
- **Checking.** When the run ends (declared done, an agent stopped, or the
  turn limit), the Expert Assistant's final message is checked. Value checks
  are done by code: it finds the figure beside the check's keywords, converts
  common units (km and miles, hours and Earth days, AU, temperatures), and
  compares inside the tolerance. A value check grades only a figure stated
  for its own quantity (in a sentence that has one of the check's quantity
  words, not just a unit or a general word), and records that no figure was
  found when the deliverable does not state one. Each coverage check takes
  one judge call,
  which must quote the sentence it relied on. A check that cannot be
  evaluated is recorded as failed with the reason, never passed. The
  "Check correctness" button on the session screen runs the checks again,
  including on a reopened session.
- **Display.** The session screen's Correctness panel lists the checks as
  pending after Start, then shows a summary line ("Correctness: 7 of 8 checks
  passed") and one row per check: a green check mark or a red X, the expected
  value beside what was found, and the evidence sentence under the row. The
  Evaluation tab's session table shows the score ("7/8") for sessions that
  have results and nothing for those that do not.
- **Data.** Two columns were added to the session row, `correctness_checks`
  and `correctness_results`, migrated in place like `team_config`. Sessions
  saved before this have no checks and show none.

**The limit.** The checks are generated, so they carry the beliefs of the
model that wrote them. A wrong expected value fails a correct brief in red.
That is why the expected value is always shown beside what was found: a
person can spot a bad test. The value check also reads words and numbers,
not grammar, so when one sentence states two figures of the same kind it
passes if either is right. This is a verification harness, not ground truth.

**Comparison runs are not covered.** The comparison runner skips sharpening
by design and, in this build, writes no checks, so its two sessions have no
correctness score.

With the offline stub, the checks come from a documented rule instead of a
model (reference figures when the task names Mars or Venus; the coverage
checks for the task's listed elements come from the same code path as on a
real model), so the whole flow can
be tried with no key. The stub agents reply with canned text, so their runs
fail the checks. Sharpening is skipped on the stub, so the checks are always
written from the task as typed there.

```bash
.venv/bin/python demo/test_correctness.py      # correctness checks, offline, no key
```

**Activity indicator.** The session screen's status strip ends with a live
indicator (`demo/activity.py`) in place of the old static "Working:" line. It
is driven by the run's real state: while a call is in flight it names the
activity (which agent is replying, the Narrator summing up), cycles a verb
every few seconds, and counts the seconds of that activity as mm:ss; when the
run is done, stopped, paused, or a step failed, it says that and never keeps
saying it is working. The page re-reads the state from the server every few
seconds, a long call shows as a climbing timer (and "still waiting on the
model" after 90 seconds), and if the server stops answering the indicator
says so. `demo/test_activity.py` checks it offline.

**Background photo.** The page background (`demo/assets/background.jpg`,
served by the app itself) is "macro photography of black circuit board" by
Alexandre Debiève on Unsplash, used under the Unsplash License:
<https://unsplash.com/photos/macro-photography-of-black-circuit-board-FO7JIlwjOtU>.

## Phase 2 enhancements

Phase 2 keeps the Phase 1 Playground and adds the three enhancements from the
Phase 1 future plan. All three live in `demo/` next to `playground.py`, and
Phase 2 added **no new third-party dependencies** (the session store uses
SQLite from the Python standard library).

**1. Persistent sessions** (`demo/session_store.py`). In Phase 1 a session
lived only in the app's memory; a restart lost the task, the roles, the
transcript and the settings. Now every session is written through to a SQLite
database as it runs, with three tables (`sessions`, `messages`, `guidance`)
taken from the Phase 1 design. The sidebar lists saved sessions; selecting one
and pressing **Open selected** restores all ten setup fields and the full
transcript exactly, rebuilds the agents' memories from that transcript, and
lets the conversation continue. **Delete selected** removes a session with its
messages and guidance. Sessions are stored in `data/sessions.db` (set
`PLAYGROUND_DB` to use a different path).

**2. Progress monitoring and run controls** (`demo/progress_monitor.py`). The
CAMEL paper catalogues how agent conversations break down (repetition, loops,
flake replies); the paper prevents them by prompt design, but nothing detects
them during a run. Our monitor is a small deterministic checker, not another
model call: after every turn it flags repetition (a message 80% similar to one
the same agent sent recently), stalls (two turns adding almost no new words),
drift (exchanges that barely mention the task's keywords) and possible
completion. Flags appear in the chat as Narrator "Progress check:" lines and
are counted in the status strip. Run controls: **AI User: run all turns** is
the main autonomous control; the turn limit is 12 by default and adjustable
from 4 to 40; **Pause** and **Resume** hold and continue a run; and **agent
mode** at setup runs the whole session with no human input.

**3. Model configuration, preflight and retry** (`demo/model_config.py`).
In Phase 1 a setup mistake (a missing key, a mistyped model name) only
surfaced after Start, when the first model call failed mid-run. A preflight
check now validates the setup first: the provider is known, the model name
resolves, the API key is present, and the model object can be constructed.
When a call fails during a run, the error is classified (rate limit, rejected
key, unknown model, timeout, connection problem, unrecognized), each category
carries one line of plain guidance, and the temporary categories are retried
up to three attempts with backoff (0.5 s, then 1 s) while permanent errors
fail at once. The Playground's provider dropdown offers only **OpenAI** and
**OpenRouter**, the two providers implemented and tested end to end in the
app.

**Verification as submitted for Phase 2 (all offline, no API key needed).**
`demo/test_phase2.py` ran 19 end-to-end checks of the three enhancements and
all passed (the Phase 3 build of that file has 26; see Phase 3 quick start). `demo/benchmark_phase2.py` reports: monitor accuracy on 15
hand-labelled transcripts (all 11 planted flags caught on the exact labelled
turn, no false positives; precision, recall and F1 all 1.00 on this small
suite, which shows the detector implements its stated rules rather than that
the thresholds are optimal); persistence at scale (50 sessions of 40 messages
each, 2,000 messages, saved and reopened cold with every field and message
exact, reopening in about 0.1 ms per session); and error handling (12 of 12
sample provider errors classified correctly). Code metrics across the six
implementation files: measured code lines grew from 689 (Phase 1) to 1,405,
while Lizard's average cyclomatic complexity per function fell from 6.7 to
5.4, because the new behaviour lives in three small focused modules.

**Known limitations.** On the hosted copy, Render's free plan has an
ephemeral filesystem, so saved sessions there are wiped whenever the service
restarts or redeploys, and the saved list is shared by everyone who opens the
hosted site; run locally, the database persists. The two conversation agents
are built with no tools, so they can only talk; wiring a CAMEL toolkit into
the agents is a Phase 3 candidate, as are a visual workflow view and a
dashboard for comparing sessions and models.

## What CAMEL is (one paragraph for the report)

CAMEL ("Communicative Agents for 'Mind' Exploration of Large Language Model
Society") is an open-source framework for building societies of
LLM-powered agents that talk to each other to complete a task. Its core idea,
*role-playing*, pairs an **AI User** agent (plays the human asking for
something, e.g. a "Stock Trader") with an **AI Assistant** agent (e.g. a
"Python Programmer"). A third **task-specifier** agent first rewrites a vague
task into a concrete one, then the two agents take turns until the user agent
emits `CAMEL_TASK_DONE`. Analogy: a client and a contractor on a phone call,
with a project manager who first clarifies the brief; each party has a script
("system message") describing its role, and the framework passes the call
back and forth. The method is from Li et al., *CAMEL: Communicative Agents for
"Mind" Exploration of Large Language Model Society*, NeurIPS 2023
(arXiv:2303.17760). Code: https://github.com/camel-ai/camel, docs:
https://docs.camel-ai.org.

## Data model: the implemented schema and the Phase 1 proposal

Phase 2 implemented the core of the persistent data model Phase 1 proposed.
The schema as built is written by `demo/session_store.py` to a SQLite
database (`data/sessions.db`); it has three tables:

```mermaid
erDiagram
    SESSIONS ||--o{ MESSAGES : "has"
    SESSIONS ||--o{ GUIDANCE : "has"
    SESSIONS {
        int session_id PK
        string created_at
        string updated_at
        string task_original "what the human typed"
        string specified_task "sharpened by the task-specifier"
        string assistant_role
        string user_role
        string platform
        string model_name
        string mode
        int concise
        int turn
        string status "in_progress or done"
    }
    MESSAGES {
        int session_id FK
        int seq PK "order within the session"
        string speaker
        string text
    }
    GUIDANCE {
        int session_id FK
        int seq PK "order within the session"
        int turn
        string text
    }
```

This diagram is the Phase 2 schema. The Phase 3 build keeps the same three
tables and relationships and has five more columns on `sessions`, each
migrated in place: `max_turns` (the Phase 2 feedback fix), `team_config`
(Feature 1, the team as JSON), `run_group` (Feature 2, the tag two comparison
runs share), and `correctness_checks` and `correctness_results` (Feature 2,
the checks and their results as JSON). They are columns, not separate tables.

The Phase 2 report carries this schema as a rendered diagram. The original
proposal lives in the written Phase 1 deliverables in `docs/`:

- **[CAMEL_Technical_Report.docx](docs/CAMEL_Technical_Report.docx)**: how the
  system works, code and technology analysis, demonstration and evaluation,
  lessons learned, references.
- **[CAMEL_Playground_ER_Diagram_and_Future_Plan.docx](docs/CAMEL_Playground_ER_Diagram_and_Future_Plan.docx)**:
  the proposed **persistent data model** for a future version of the Playground
  (users, tasks, agent sessions, model configurations, messages, guidance) with
  the ER diagram below as a figure, followed by the phased future development plan.

![Proposed logical ER diagram for the CAMEL Playground](docs/er_diagram_proposed.png)

That diagram is the Phase 1 proposal, drawn when the demo kept everything in
memory and had no database; its users and accounts tables were not built.
The next section shows the same system from the other side, the objects that
exist at runtime today, and ends with a table mapping one onto the other.

## How the pieces fit together (runtime object diagram)

This section describes the Phase 2 runtime and is kept as that record. Phase 3
changed two things it shows: the Playground no longer drives CAMEL's
`RolePlaying` society but runs its own turn loop over one `ChatAgent` per
configured agent (one to six, each on its own model), and five modules were
added beside `playground.py`: `team_config`, `orchestrator`, `evaluation`,
`correctness` and `activity`. The orchestrator runs before a session starts
and only proposes a team; it is not part of the turn loop.

This diagram describes the
runtime objects and how they relate, in the same box-and-line notation as the
ER diagram above so the two can be read together. Boxes from `ROLE_PLAYING_SESSION`
down to `MESSAGE` are upstream CAMEL; `PLAYGROUND`, `NARRATOR_AGENT`,
`COACH_AGENT`, `NEXT_MOVE_CARD` and `HUMAN_INPUT` are our additions in
`demo/playground.py`. Phase 2 added `SESSION_STORE`, `PROGRESS_MONITOR` and
`MODEL_CONFIG` in their own modules next to `playground.py`: the session and
its messages are written through to the store as the run goes, so a run no
longer lives only in memory. GitHub renders the diagram; the source is plain Mermaid.

```mermaid
erDiagram
    TASK {
        string original_prompt "what the human typed"
        string specified_prompt "sharpened by the task-specifier"
        bool done "set when the AI User emits CAMEL_TASK_DONE"
    }
    TASK_SPECIFY_AGENT {
        string task_type "ai_society"
    }
    ROLE_PLAYING_SESSION {
        string assistant_role_name "e.g. Python Programmer"
        string user_role_name "e.g. Stock Trader"
        string task_prompt "the task both agents see"
        int turn "turns completed so far"
    }
    CHAT_AGENT {
        string role "AI User or AI Assistant"
        string system_message "the rulebook for that role"
    }
    MEMORY {
        int token_limit "context window kept per agent"
    }
    MESSAGE {
        string role_name "who said it"
        string content "Instruction / Input or Solution"
        int turn "when it was said"
    }
    MODEL_BACKEND {
        string platform "openai, groq, gemini, openrouter, ollama, ..."
        string model_name "e.g. gpt-4.1-mini"
        string api_key_env "env var the key is read from"
    }
    PLAYGROUND {
        string mode "model label or stub"
        bool concise "short-reply style rule on or off"
        string pending_guidance "human note for the next turn"
    }
    NARRATOR_AGENT {
        string kind "a ChatAgent with its own system message"
    }
    COACH_AGENT {
        string kind "a ChatAgent created per suggestion"
    }
    NEXT_MOVE_CARD {
        string text "a suggested instruction or question"
    }
    HUMAN_INPUT {
        string type "card tap, instruction, note or question"
        string text
    }
    SESSION_STORE {
        string database "SQLite, data/sessions.db"
        string tables "sessions, messages, guidance"
    }
    PROGRESS_MONITOR {
        string kind "deterministic checker, not an agent"
        string flags "repetition, stall, drift, completion"
    }
    MODEL_CONFIG {
        string preflight "validates the setup before a run"
        string retry "classifies errors, retries temporary ones"
    }

    TASK_SPECIFY_AGENT ||--o| TASK : "sharpens"
    ROLE_PLAYING_SESSION ||--|| TASK : "works on"
    ROLE_PLAYING_SESSION ||--|{ CHAT_AGENT : "pairs two of (AI User, AI Assistant)"
    CHAT_AGENT ||--|| MEMORY : "keeps"
    MEMORY ||--o{ MESSAGE : "stores"
    CHAT_AGENT ||--o{ MESSAGE : "produces one per turn"
    CHAT_AGENT }o--|| MODEL_BACKEND : "calls"
    TASK_SPECIFY_AGENT }o--|| MODEL_BACKEND : "calls"

    PLAYGROUND ||--|| ROLE_PLAYING_SESSION : "drives step by step"
    PLAYGROUND ||--|| NARRATOR_AGENT : "owns"
    PLAYGROUND ||--o{ COACH_AGENT : "creates after each turn"
    COACH_AGENT ||--|{ NEXT_MOVE_CARD : "proposes three"
    PLAYGROUND ||--o{ HUMAN_INPUT : "accepts"
    HUMAN_INPUT }o--o| MESSAGE : "becomes, in the user or assistant agent's memory"
    NARRATOR_AGENT }o--|| MODEL_BACKEND : "calls"
    COACH_AGENT }o--|| MODEL_BACKEND : "calls"
    PLAYGROUND ||--|| SESSION_STORE : "writes through"
    SESSION_STORE ||--o{ MESSAGE : "persists"
    PLAYGROUND ||--|| PROGRESS_MONITOR : "consults after every turn"
    PLAYGROUND ||--|| MODEL_CONFIG : "checks setup, wraps calls"
```

Reading the diagram: one session owns one task and exactly two `ChatAgent`s.
Each agent has its own memory of messages and its own system message, but in
our setup all agents share one model backend, chosen per team member through
`.env`. The task-specifier runs once, before the session, and may rewrite the
task. The Playground wraps the session: after every turn a coach agent
proposes three cards, a narrator agent summarises bursts, and anything the
human types is written into an agent's memory as a message so the agents stay
coherent. Phase 2 wraps the same objects with persistence and supervision:
the Playground writes each session and message through to the session store,
asks the progress monitor to check the conversation after every turn, and
routes model setup and calls through the model configuration module, which
checks the setup before the run and classifies and retries failures during
it. Upstream CAMEL also supports an optional critic agent and task
planner (fields on `RolePlaying`); we do not use them, so they are omitted.

How the runtime objects map onto the proposed schema in
`docs/CAMEL_Playground_ER_Diagram_and_Future_Plan.docx`:

| Runtime object (this diagram) | Proposed table (ER diagram above) | Note |
|---|---|---|
| `ROLE_PLAYING_SESSION` | `AGENT_SESSION` | one row per run; `turn_count`, `status` and `is_stub` are the session's `turn`, `done` and mode |
| `TASK` | `TASK` | `original_task` / `specified_task` are the same two fields |
| `CHAT_AGENT` | `AGENT` + `SESSION_AGENT` | the schema splits the reusable role (`AGENT`) from its use in one session (`SESSION_AGENT`) |
| `MESSAGE` | `MESSAGE` | `speaker` is the `session_agent_id`; `created_at` replaces the turn number |
| `MODEL_BACKEND` | `MODEL_CONFIG` | `provider`, `model_name`, `is_local` (Ollama) |
| `HUMAN_INPUT` | `GUIDANCE` | `guidance_type` is our card tap / instruction / note / question |
| `NARRATOR_AGENT`, `COACH_AGENT`, `NEXT_MOVE_CARD` | not stored | derived from the messages each time, so they need no table |
| `SESSION_STORE` | `sessions`, `messages`, `guidance` (schema above) | the implemented Phase 2 store |
| `PROGRESS_MONITOR`, `MODEL_CONFIG` | not stored | derived checks and call handling, so they need no table |
| none | `APP_USER` | the Playground has no accounts yet; this is the future-plan part |
| `MEMORY` | none | an in-process cache of `MESSAGE` rows; the table replaces it |

## Repository layout

```
.
├── README.md                 <- this file
├── setup.sh                  <- one-shot reproduction of the environment (Linux/macOS)
├── setup.ps1                 <- same steps for Windows PowerShell
├── .env.example              <- API key template (copy to .env, never commit .env)
├── .gitignore                <- excludes .env, .venv, caches
├── .gitmodules               <- pins upstream CAMEL as a submodule
├── requirements.txt          <- plain-pip alternative to setup.sh (CAMEL from PyPI, same version)
├── requirements-render.txt   <- dependencies of the hosted Playground
├── constraints.txt           <- exact version of every installed package; the setup scripts install from it
├── render.yaml               <- Render.com blueprint for the hosted Playground
├── camel/                    <- upstream CAMEL source (submodule, unmodified)
├── demo/
│   ├── check_env.py          <- verifies Python, CAMEL import, key presence
│   ├── role_playing_demo.py  <- the Phase 1 demo (adapted upstream example)
│   ├── role_playing_demo.ipynb <- same demo as a notebook, with a saved real run, plus the Playground
│   ├── phase2_demo.ipynb     <- Phase 2: self-contained demo notebook of the three enhancements
│   ├── playground.py         <- interactive web UI: team panel, saved sessions, run controls, Evaluation tab (changed in Phases 2 and 3)
│   ├── assets/background.jpg <- Phase 3: page background photo
│   ├── session_store.py      <- Phase 2: SQLite write-through store (sessions, messages, guidance); Phase 3 added columns
│   ├── progress_monitor.py   <- Phase 2: deterministic repetition / stall / drift / completion checks
│   ├── model_config.py       <- Phase 2: preflight checks, error classification, retry with backoff; Phase 3 added the model list
│   ├── test_phase2.py        <- Phase 2: offline verification suite (19 checks as submitted, 26 now)
│   ├── team_config.py        <- Phase 3 Feature 1: team configuration, validation, and the workflow diagram (SVG)
│   ├── test_phase3.py        <- Phase 3 Feature 1: offline verification suite
│   ├── orchestrator.py       <- Phase 3 Feature 1: proposes specialist agents to add to the core pair
│   ├── test_orchestrator.py  <- Phase 3 Feature 1: offline verification suite for the orchestrator
│   ├── evaluation.py         <- Phase 3 Feature 2: session metrics, aggregates, comparison tables
│   ├── test_evaluation.py    <- Phase 3 Feature 2: offline verification suite
│   ├── activity.py           <- Phase 3: the live activity indicator's state mapping
│   ├── test_activity.py      <- Phase 3: offline verification suite for the indicator
│   ├── correctness.py        <- Phase 3 Feature 2: the correctness screen (spec-first checks)
│   ├── test_correctness.py   <- Phase 3 Feature 2: offline verification suite for it
│   └── benchmark_phase2.py   <- Phase 2: offline benchmarks (monitor accuracy, persistence, error handling)
├── data/                     <- created at runtime: sessions.db, the Phase 2 session store (not committed)
└── docs/
    ├── CAMEL_Technical_Report.docx                      <- Phase 1 technical report
    ├── CAMEL_Playground_ER_Diagram_and_Future_Plan.docx <- proposed data model and future plan
    ├── er_diagram_proposed.png                          <- the ER diagram from that document
    ├── SETUP_NOTES.md        <- Phase 1: every command run, every error, every fix
    └── demo_output/          <- Phase 1: captured logs proving what ran
```

The private working repository also keeps the Phase 2 report sources in
`docs/` (`CAMEL_Phase2_IEEE.tex` and its Overleaf archive).

## Versions installed

This table and the note under it record the Phase 1 Linux setup. The current
dependency list is in Phase 3 quick start.

| Component | Version | Where |
|---|---|---|
| Python | 3.10.20 (uv-managed CPython) | `.venv/` (project root) |
| CAMEL (`camel-ai`) | 0.2.91a7, installed **from source, editable** | `camel/` submodule, upstream commit `797296a` |
| uv (installer) | 0.11.32 | system |
| openai SDK | 2.54.0 | `.venv/` |

Python note: CAMEL declares `requires-python >=3.10,<3.15`, but every upstream
CI workflow runs 3.10. The machine's default interpreter was 3.13.17 (3.11 and
3.12 also present, 3.10 absent). 3.13 is inside the supported range, but to
match upstream's tested configuration we installed 3.10 with `uv`.

## Setup (reproduce from a fresh clone)

Quick path:

```bash
git clone --recurse-submodules https://github.com/jamelski1/camel.git
cd camel
./setup.sh
```

Manual path (what `setup.sh` does; since Phase 3 the script also passes
`-c constraints.txt` to both installs):

```bash
git submodule update --init --depth 1 camel      # fetch upstream CAMEL source
uv python install 3.10                           # CAMEL CI's Python
uv venv --python 3.10 .venv                      # isolated environment
uv pip install --python .venv/bin/python -e ./camel   # CAMEL from source (editable)
uv pip install --python .venv/bin/python gradio==6.30.0   # Playground and test suites (added to setup.sh in Phase 3)
```

Fallback if the source install fails on your machine:
`uv pip install --python .venv/bin/python camel-ai` (PyPI wheel; we did **not**
need this, the source install succeeded first try).

Without `uv`: `python3.10 -m venv .venv && .venv/bin/pip install -e ./camel gradio==6.30.0`.
Without the submodule at all: `pip install -r requirements.txt` installs the
same CAMEL version from PyPI, plus Gradio and Jupyter for the Playground and
the notebook.

Windows (PowerShell): run `powershell -ExecutionPolicy Bypass -File .\setup.ps1`
(plain `.\setup.ps1` in PowerShell 7), or the same commands with the venv
interpreter at `.venv\Scripts\python.exe` instead of `.venv/bin/python`.

## Activate the environment

```bash
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell
python demo/check_env.py         # should print CAMEL 0.2.91a7 on Python 3.10.20
```

## API key (required for any real LLM run)

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...   (your own key, from platform.openai.com)
```

* `.env` is in `.gitignore`. **Never commit, paste, or screenshot a real key.**
* The demo reads the key with `python-dotenv`; CAMEL's `ModelFactory` also
  reads `OPENAI_API_KEY` from the environment directly, so a key already set
  as an environment variable works without a `.env` file (that is how the
  Windows run in log 07 was done).
* Default model is `gpt-4.1-mini-2025-04-14` on OpenAI. See the next section
  to use a different provider or model.

## Using a different model or provider (per team member)

This section is Phase 1 background, researched on 2026-10-24; provider
limits and default models change often. The Playground itself now offers
only OpenAI and OpenRouter (see the Phase 2 note below); the wider backend
choice described here applies to the demo script and the notebook.

CAMEL is not tied to OpenAI. The demo script and notebook accept any model
backend CAMEL supports, and each team member can pick their own without
touching code: put two lines in your private `.env`.

```
MODEL_PLATFORM=groq                 # openai (default), groq, gemini, openrouter, cerebras, anthropic, ollama, ...
MODEL_NAME=llama-3.3-70b-versatile  # optional; each platform has a sensible default
GROQ_API_KEY=...                    # the key for *that* platform
```

The same choice can be made per run with `--platform` / `--model` on the
script, or with `PLATFORM` / `MODEL` in the notebook's settings cell
(precedence: flag or cell > `.env` > default). `--list-platforms` prints
every platform name CAMEL knows.

Phase 2 note: the Playground's own provider dropdown offers only `openai`
and `openrouter`, the two providers implemented and tested end to end in the
app. The demo script and notebook still accept the other CAMEL backends in
the table below.

| Platform | Key variable | Default model here | Cost |
|---|---|---|---|
| `openai` | `OPENAI_API_KEY` | `gpt-4.1-mini-2025-04-14` | paid |
| `groq` | `GROQ_API_KEY` | `openai/gpt-oss-120b` | free tier (Groq retired its Llama 3.x models on 2026-08-16) |
| `gemini` | `GEMINI_API_KEY` | `gemini-2.5-flash` | free tier |
| `cerebras` | `CEREBRAS_API_KEY` | `gpt-oss-120b` | $5 trial credits that expire after 30 days; no permanent free tier |
| `openrouter` | `OPENROUTER_API_KEY` | `openrouter/free` (auto-routes to a free model) | free models, 50 requests/day until $10 of credit is bought, then 1,000/day |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` | paid |
| `ollama` | none (local server) | `llama3.1:8b` | free, runs on your machine; not on Colab or the hosted Playground |

In the notebook, if none of this is preset, the imports cell asks: a numbered
menu of providers, then a model name only for providers without a default,
then the key in a hidden box. Nothing typed into those prompts is saved in the
notebook.

### Free-tier limits and what the Playground costs per click

Checked against the providers' own pages on 2026-10-24 (they change often):

| Provider | Free limit | Source |
|---|---|---|
| OpenRouter `:free` models | 20 requests/min; **50 requests/day** with under $10 of credit ever bought, **1,000/day** once $10 has been bought (the credit itself is not consumed by free models) | openrouter.ai/docs/api-reference/limits |
| Groq | Free plan numbers are behind a login; the published table shows 30 requests/min, 1,000/day, 8K tokens/min for `openai/gpt-oss-120b` | console.groq.com/docs/rate-limits |
| Google Gemini | 2.5 Flash and Flash-Lite are "free of charge"; per-model request limits are shown only inside AI Studio after login | ai.google.dev/gemini-api/docs/pricing |
| Cerebras | No permanent free tier: $5 of trial credit that expires after 30 days | inference-docs.cerebras.ai/support/rate-limits |

Playground calls per action: Start = 3 (roles, task-specifier, cards); tap a
card or send an instruction = 2 (assistant, new cards); "AI User: run all
turns" costs about 2 agent calls per turn, plus the Narrator summary and
fresh cards after each turn. A ten-minute
session is therefore 30 to 50 calls, which is why OpenRouter's 50/day cap is
hit in one sitting. Options, in order of least hassle:

1. Stay on OpenRouter and buy $10 of credit once: the free models then allow
   1,000 requests/day, and the credit also lets `MODEL_NAME` fall back to a
   cheap paid model. No change to the repo or Render.
2. Switch to Groq (`MODEL_PLATFORM=groq`, `GROQ_API_KEY`): no card, about
   1,000 requests/day, but a low tokens-per-minute cap may slow 3-turn bursts.
3. Gemini (`MODEL_PLATFORM=gemini`, `GEMINI_API_KEY`): free, limits visible
   only in AI Studio.

When a limit is hit the Playground now says so in plain words (wait a minute,
or switch provider under Advanced) instead of showing a raw error.

Notes: only the OpenAI path has been run end to end by us (logs 07 and the
notebook); the others are wired through CAMEL's own backends and verified to
fail cleanly when their key is missing. The platforms in the table need no
extra packages; a few others (for example `mistral`, `aws-bedrock`) need
their own SDK, and the script and notebook say which package when that
happens. Smaller open models follow CAMEL's
role rules less strictly than gpt-4.1-mini, so the AI User may drift from the
`Instruction:` / `Input:` format. Default model names are current as of
2026-10-24 and may need updating if a provider retires one.

## Run the demo

```bash
source .venv/bin/activate
python demo/role_playing_demo.py --turns 5        # real LLM run (needs key)
python demo/role_playing_demo.py --stub           # offline smoke test, no key
python camel/examples/ai_society/role_playing.py  # the unmodified upstream example
```

### Notebook version (easiest way to run and read the demo)

`demo/role_playing_demo.ipynb` mirrors the Playground: a short settings cell,
a setup cell, then **Quick start** (the Playground app opens under the cell)
and a **Walkthrough** that drives the same `Playground` class one step at a
time on a fixed task: sharpened goal, collapsed rulebooks, the turns with one
heading per instruction, then the Narrator's summary. It is committed **with
the outputs of a real 5-turn walkthrough** so it can be read on GitHub
without running anything.

```bash
uv pip install --python .venv/bin/python notebook     # one-time; Windows: .venv\Scripts\python.exe
.venv/bin/jupyter notebook demo/role_playing_demo.ipynb   # Windows: .venv\Scripts\jupyter.exe
```

Pick the venv's Python as the kernel, edit the settings cell, then Run All.
Set `STUB = True` to run offline without a key. To regenerate the saved
outputs from the command line:

**Google Colab (no local setup at all):**
[Open in Colab](https://colab.research.google.com/github/jamelski1/camel/blob/main/demo/role_playing_demo.ipynb),
or upload the notebook by hand (File > Upload notebook). Add your key in the
Secrets panel (key icon, left sidebar) as a secret named `OPENAI_API_KEY`
with notebook access on, then Runtime > Run all.
The setup cell detects that CAMEL is missing and installs `camel-ai==0.2.91a7`
from PyPI, the same version as the pinned submodule. Without a Colab secret
the notebook asks for the key with a hidden prompt; it is never printed or
saved into the notebook.

```bash
.venv/bin/python -m nbconvert --to notebook --execute --inplace demo/role_playing_demo.ipynb
```

### Playground: an interactive UI for any task

`demo/playground.py` is a small web app (Gradio) on top of the same CAMEL
machinery, for people who want to *play* with the agents rather than read a
script. It is the last cell of the notebook (renders inline on Colab) and also
runs standalone:

```bash
.venv/bin/python demo/playground.py                 # opens http://127.0.0.1:7860 in your browser
.venv/bin/python demo/playground.py --stub          # click around offline, no key
```

How it works, in two screens:

1. **One box, one button.** Type any task and press Start. A model names the
   two roles for you; roles, provider, model and the offline test mode live
   under *Advanced* and can be ignored.
2. **The conversation.** A strip above the chat always shows the goal (the
   task-specifier's sharpened version), who does the work, who instructs, the
   turn count, and whether the task has been declared done. Under the run
   button, a collapsible *Or steer it yourself* section holds **three cards**
   that suggest the next move: short instructions or questions a
   coaching agent proposes from the goal and the latest exchanges, each pushing
   in a different direction (on the offline stub, three built-in cards are
   shown instead). Tap one and you take the instruction-giver's seat
   for that turn: your instruction goes to the assistant and is recorded in
   the AI User's memory so the agents stay coherent afterwards. Or type your
   own in the box below (default: to the assistant; or a note both agents see
   before the next turn). Prefer to watch? **AI User: run all turns** runs the
   session hands free up to the turn limit (12 by default, adjustable from 4 to
   40 under Advanced): CAMEL's own user agent instructs, each turn appears as it
   lands, the progress monitor posts its checks in the chat, and the
   **Narrator**, a third `ChatAgent`, sums up the burst in four plain-English
   lines: what just happened, how it is going (including "they are repeating
   themselves"), done or not, and a nudge. **Pause** and **Resume** hold and
   continue a run, and ticking **agent mode** at setup runs the whole session
   with no human input at all. Fresh cards appear after every turn. Sessions
   are saved automatically: the sidebar lists them, and **Open selected**
   restores one exactly where it left off. **New session** starts over with the
   task and role fields cleared.

By default both agents work under a short style rule (at most about 80 words
per message, code only when asked for), added after the task-specifier has
run; untick *Concise replies* under Advanced to see CAMEL's default, much
longer, style. Pressing Start switches to the conversation screen immediately
with a "Setting up" notice, since the first two model calls can take up to a
minute on free models.

On Colab only the notebook is uploaded, so the Playground cell opens a file
picker and asks for `demo/playground.py`; upload it once per session.

### Hosted Playground on Render (no setup, redeploys from `main`)

`render.yaml` describes a free Render web service that builds the Playground
from this repo and redeploys on every push to `main`. One-time setup by
whoever owns the Render account:

1. At render.com: **New > Blueprint**, connect GitHub, pick this repo (grant
   Render access to it). Render reads `render.yaml`.
2. When prompted, paste an `OPENROUTER_API_KEY` (free at openrouter.ai/keys).
   The hosted app defaults to OpenRouter's `openrouter/free`, which routes
   each request to a model that is currently free, so the demo costs nothing.
   Render generates `PLAYGROUND_PASSWORD`; read it from the service's
   **Environment** tab and share it with the team (login name `group3`).
   To use OpenAI instead, set `MODEL_PLATFORM=openai`, `MODEL_NAME` blank,
   and `OPENAI_API_KEY` in the Environment tab.
3. First build takes a few minutes (`pip install -r requirements-render.txt`,
   CAMEL from PyPI at the same pinned version as the submodule). The URL is
   shown at the top of the service page; ours is https://camel-playground.onrender.com.

After that: push to `main`, Render rebuilds and restarts automatically. Each
visitor gets their own conversation (per-browser session) and the login stops
strangers from using the key, but Phase 2's saved-session list is stored on
the server and is shared by everyone who opens the hosted site, and it is
wiped whenever the service restarts or redeploys (see Known limitations
under Phase 2 enhancements). Free OpenRouter models are rate-limited (a
daily request cap per key, and slower than paid models); if the Narrator or an
agent returns an error about limits, wait a minute or pick a specific free
model in the Playground's model box (for example `google/gemma-4-31b-it:free`).

Known limits: the free plan sleeps after about 15 idle minutes, so the first
visit can take a minute; long bursts (5 turns on a slow model) may hit the
free plan's request timeout, in which case use 1 or 2 turns per click.
Python on Render is 3.11 (`PYTHON_VERSION`), which we verified locally with
the same requirements file; local development stays on 3.10.

How the human input works, for the report: guidance is appended to the message
that the user agent reads next, tagged as a note from the human supervisor;
a direct question is sent to the assistant agent's own `ChatAgent.step`, and
its reply becomes the next message the user agent reacts to. Upstream CAMEL
is unmodified; everything is in `demo/playground.py`.

`--turns` caps the dialogue (upstream default is 50 turns, which costs real
money). `--stub` swaps in CAMEL's built-in `StubModel`, which returns the
canned text "Lorem Ipsum": it exercises the full pipeline (task specifier,
two agents, turn loop, termination checks) without any network call. It is a
plumbing test, **not** a demonstration of agent intelligence.

### Phase 2 tests and benchmarks (offline, no key needed)

```bash
.venv/bin/python demo/test_phase2.py        # end-to-end checks for the three enhancements (19 at Phase 2 submission, 26 now)
.venv/bin/python demo/benchmark_phase2.py   # monitor accuracy, persistence at scale, error handling
```

Both run entirely offline against CAMEL's stub model and simulated provider
errors, so their results do not depend on any provider.

## Status at Phase 2 submission (as of 2026-11-15)

This table is the Phase 2 record and is not updated. Phase 3 test results are
in Phase 3 quick start.

| Check | Result | Evidence |
|---|---|---|
| Phase 2 verification suite, 19 checks (persistence, monitor, preflight, retry) | PASS | `demo/test_phase2.py` (offline) |
| Phase 2 benchmarks (monitor accuracy, persistence at scale, error handling) | PASS | `demo/benchmark_phase2.py` (offline) |
| **Real LLM-backed run, 5 turns, `gpt-4.1-mini-2025-04-14`** | **PASS** | `docs/demo_output/07_demo_real_llm_5_turns.txt` |
| Notebook version, executed end to end (stub mode and a second real 5-turn run) | PASS | outputs saved inside `demo/role_playing_demo.ipynb` |
| CAMEL imports, version reported | PASS | `docs/demo_output/02_check_env.txt` |
| Role-playing pipeline, offline stub model, 3 turns | PASS | `docs/demo_output/04_demo_stub_offline.txt` |
| Environment reproduced on a second machine (Windows 11, Python 3.10.19) | PASS | `docs/demo_output/05_check_env_windows.txt`, `06_demo_stub_offline_windows.txt` |
| Upstream example with no key | fails cleanly: `ValueError: Missing ... OPENAI_API_KEY` | `docs/demo_output/01_upstream_example_no_key.txt` |
| Our demo with no key | exits early with instructions | `docs/demo_output/03_demo_no_key.txt` |

Phase 2's checks are offline by design: a session is started, run, saved
and reopened; the monitor is fed scripted transcripts that repeat and stall;
the retry logic is driven through simulated provider failures. In the
persistence benchmark, 50 sessions of 40 messages each (2,000 messages) were
saved and reopened cold with every field and every message exact.

The Phase 1 real run (log 07) shows the three CAMEL behaviours: the
task-specifier rewrote the task into a concrete spec, the AI User issued one
instruction per turn, and the AI Assistant answered each with code and
explanation. The dialogue was capped at 5 turns by `--turns`, so the user
agent never reached `CAMEL_TASK_DONE`; that is expected. Earlier logs
(01–04) were captured on Linux before any key was available; the stub
output is labelled as such.

## Errors encountered and fixes

Full detail in `docs/SETUP_NOTES.md`. Summary:

1. **Python 3.10 not installed** (only 3.11/3.12/3.13). Fix: `uv python install 3.10`.
2. **`OPENAI_API_KEY` missing** so `examples/ai_society/role_playing.py`
   raised `ValueError`. Not fixable without a key; we added a stub-mode demo
   and an early, clear error instead.
3. **Nested git repo**: cloning CAMEL inside our repo would have been recorded
   as an untracked "embedded repository". Fix: registered it as a submodule.
4. `uv` prints a deprecation warning about `UV_NATIVE_TLS`; harmless, ignored.

## Upstream modifications

**None.** `camel/` is the unmodified upstream checkout at commit `797296a`.
Our only code is in `demo/`, `setup.sh` and `setup.ps1`.

## AI assistance disclosure

As required by the course policy on AI tools: this repository was developed
with **Claude Code** (Anthropic's command-line coding agent, model Claude Fable
5.1) used as a pair programmer throughout Phase 1. Specifically, Claude Code
was used to

- write and iterate on our code: `demo/role_playing_demo.py`,
  `demo/playground.py`, `demo/check_env.py`, the notebook, `setup.sh`,
  `setup.ps1` and the requirements files;
- draft this README and `docs/SETUP_NOTES.md`, and help diagnose the setup
  errors listed above;
- check the repository for secrets and private references before it was
  published.

The Phase 1 commits made with Claude Code carry a
`Co-Authored-By: Claude` trailer (16 commits; the full count is at the end
of this section). All code was run by team members on Linux
and Windows; the logs in `docs/demo_output/` and the outputs saved in the
notebook come from those real runs. The upstream CAMEL framework (the `camel/`
submodule) is unmodified and was written by its own authors, not by us or by
an AI tool on our behalf.

Phase 2 (the three enhancements in `demo/session_store.py`,
`demo/progress_monitor.py` and `demo/model_config.py`, their changes in
`demo/playground.py`, the verification suite and benchmarks, and this README
update) was developed with **Muse** (Meta's personal AI agent) assisting in
the same pair-programming role. Every Phase 2 claim above is verified by the
offline suite in `demo/test_phase2.py` and `demo/benchmark_phase2.py`, whose
outputs are reproducible from this repository.

Phase 3 (the two features in `demo/team_config.py`, `demo/orchestrator.py`,
`demo/evaluation.py`, `demo/correctness.py` and `demo/activity.py`, their
changes in `demo/playground.py`, `demo/session_store.py` and
`demo/model_config.py`, the five new offline suites, and this README update)
was developed with **Claude Code** (model Claude Fable 5.2) in the same
pair-programming role. Every Phase 3 commit in the private working repository
(every commit since 2026-12-06) carries a `Co-Authored-By: Claude` trailer.

Counted on 2026-12-13, just before the final Phase 3 commit: 42 of the 77
commits on the private working repository's `main` branch carry that
trailer, namely the 16 Phase 1 commits of 2026-10-24 and the 26 Phase 3
commits made from 2026-12-06 to 2026-12-12. Commits made after that count,
the final one included, carry it too. The 35 without it are the
repository's initial commit, two uploads made through the GitHub website and
one notebook saved from Colab (2026-10-24 to 2026-10-27); the 30 Phase 2
commits of 2026-11-14 and 2026-11-15 (three of them web uploads and one a
merge); and one Phase 2 feedback fix on 2026-11-28.

## Phase 1 checklist

- [x] Framework built in an isolated environment
- [x] Installed from source with pinned, inspectable code
- [x] Demo script + offline verification
- [x] Real LLM demo run captured (5 turns, `docs/demo_output/07_demo_real_llm_5_turns.txt`)
- [x] Repository pushed to GitHub: https://github.com/jamelski1/camel
- [x] Project report (`docs/CAMEL_Technical_Report.docx`)
- [x] ER diagram (`docs/CAMEL_Playground_ER_Diagram_and_Future_Plan.docx`, also embedded in this README)
- [x] Demo video: https://drive.google.com/file/d/1jsQBaKJzxOgjVpOkQbZcRezwolk6Fwi-/view
- [x] Future plan section (in `docs/CAMEL_Playground_ER_Diagram_and_Future_Plan.docx`)

## Phase 2 checklist

- [x] Persistent sessions (SQLite store, sidebar open and delete, exact restore)
- [x] Progress monitoring (repetition, stall, drift, completion) with run-all, turn limit, pause/resume and agent mode
- [x] Model configuration preflight, error classification and retry with backoff
- [x] Offline verification suite (19 checks at submission) and benchmarks, all passing
- [x] Code merged to `main` in this repository and redeployed to the hosted Playground
- [x] Phase 2 report and demo video: both complete, submission through Blackboard (not stored in this repo); video at https://drive.google.com/file/d/1i9ZylyeT1iwc3myuymWmPxV66DeHX-xR/view

## Phase 3 checklist

- [x] Feature 1: visual multi-agent workflow and team configuration, including the orchestrator
- [x] Feature 2: session evaluation and model comparison dashboard, including the correctness screen
- [x] Offline verification suites for both features, all passing (counts in Phase 3 quick start)
- [x] Code merged to `main` in this repository
- The Phase 3 report and demo video go to the instructor through Blackboard and are not stored in this repo. The code as submitted is the commit tagged `phase3-final` in the public repository.
