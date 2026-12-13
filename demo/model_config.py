"""Centralized model configuration, preflight checks, and error recovery
(SENG 691 Phase 2, Enhancement 3).

Phase 1 resolved the provider, model, and API key in two different places
(`make_model` and `choose_model`), and a configuration mistake only surfaced
after the user pressed Start and the first model call failed mid-run. This
module puts the checks in one place:

  * `preflight` validates the resolved configuration before a run starts:
    the provider is known, a model name resolves, the API key is present,
    and (optionally) the model object can be constructed. Each check reports
    pass or fail with the fix, so a bad configuration is caught on the setup
    screen instead of mid-run.
  * `classify_error` and `guidance_for` turn provider errors into a category
    (rate limit, rejected key, unknown model, timeout, connection) and one
    line of advice, the same wording the Playground has always shown.
  * `call_with_retry` retries the transient categories (rate limit, timeout,
    connection) with exponential backoff and reports each retry through a
    callback, while permanent errors (a rejected key, an unknown model) fail
    at once with their guidance instead of being retried pointlessly.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

TRANSIENT = ("rate_limit", "timeout", "connection")

# ----- Failure messages are shown in red --------------------------------------
# Every message that reports a failure to the user goes through error_text, so
# a failure stands out from ordinary status text at a glance. Appearance only:
# the wording and the behaviour around it are unchanged.
ERROR_COLOR = "#dc2626"
ERROR_CLASS = "pg-error"


def error_text(text: str) -> str:
    """One line of message text (Markdown allowed) marked up as a failure."""
    return f'<span class="{ERROR_CLASS}" style="color:{ERROR_COLOR}">{text}</span>'


# Provider and library errors sometimes quote the API key they were given.
# Anything shaped like a key is hidden before error text is shown or saved.
_KEY_SHAPES = re.compile(
    r"\b(sk-|gsk_|csk-|AIza|xai-)[A-Za-z0-9_\-*]{8,}"
    r"|\b(Bearer\s+)[A-Za-z0-9_\-.]{12,}")


def mask_secrets(text) -> str:
    """`text` with anything shaped like an API key replaced by its prefix
    and [hidden]. Other text is returned unchanged."""
    return _KEY_SHAPES.sub(lambda m: (m.group(1) or m.group(2)) + "[hidden]", str(text))


def is_error_text(text: str) -> bool:
    """Whether a message contains text marked up as a failure."""
    return f'class="{ERROR_CLASS}"' in (text or "")

# ----- The completion token limit every Playground model call carries --------
# Without a limit a request asks for the model's own maximum (65,536 tokens for
# some), and a provider that bills against the requested amount, as OpenRouter
# does, refuses the call unless the balance covers all of it (error 402). A
# chat turn or a side call in this app never needs that much, so every model
# the Playground builds carries this cap. Tune it here.
MAX_COMPLETION_TOKENS = 4096
# A provider or a single model that genuinely needs another value:
# {"provider": tokens} or {"provider:model name": tokens}; the model entry
# wins. None means "send no limit" for that entry.
COMPLETION_TOKEN_OVERRIDES: dict = {}


def completion_token_limit(platform: str, model_name: str):
    """The completion token limit for one model: its own override, else its
    provider's, else MAX_COMPLETION_TOKENS."""
    platform = (platform or "").lower()
    for key in (f"{platform}:{model_name or ''}", platform):
        if key in COMPLETION_TOKEN_OVERRIDES:
            return COMPLETION_TOKEN_OVERRIDES[key]
    return MAX_COMPLETION_TOKENS


def model_settings(platform: str, model_name: str) -> dict:
    """The settings a model is built with (CAMEL's model_config_dict)."""
    limit = completion_token_limit(platform, model_name)
    return {} if limit is None else {"max_tokens": int(limit)}


# Ollama is the one provider that runs on the user's own machine and needs no
# key. Its address is always passed explicitly: left to itself, CAMEL tries
# to start a server and, when that fails, builds a client with no address at
# all, which would send the conversation to OpenAI's endpoint instead.
OLLAMA_URL = "http://localhost:11434/v1"
LOCAL_ON_HOST = ("Ollama runs on your own computer, and this hosted copy has no local "
                 "model server. Choose another model, or run the Playground locally.")


def local_blocked(platform: str, env: dict | None = None) -> bool:
    """Whether `platform` is the local provider on a copy that cannot reach
    one: a hosted copy (the host sets PORT) that was not given the local
    server's address (OLLAMA_BASE_URL)."""
    env = os.environ if env is None else env
    return ((platform or "").lower() == "ollama" and bool(env.get("PORT"))
            and not (env.get("OLLAMA_BASE_URL") or "").strip())


def build_model(create, platform: str, model_name: str):
    """Build a model with the Playground's settings. `create` is the factory
    (CAMEL's ModelFactory.create); every model the app calls is built here,
    so the cap reaches chat turns, the Narrator, sharpening, the orchestrator,
    and the setup check alike."""
    extra = {}
    if (platform or "").lower() == "ollama":
        if local_blocked(platform):
            raise ValueError(LOCAL_ON_HOST)
        extra["url"] = (os.environ.get("OLLAMA_BASE_URL") or "").strip() or OLLAMA_URL
    return create(model_platform=platform, model_type=model_name,
                  model_config_dict=model_settings(platform, model_name), **extra)


def classify_error(exc: Exception) -> str:
    """Bucket a provider error: rate_limit, auth, model_not_found, timeout,
    connection, or unknown. Mirrors the cases playground.friendly() handles."""
    low = str(exc).lower()
    if any(s in low for s in ("429", "rate limit", "rate_limit", "quota",
                              "too many requests")):
        return "rate_limit"
    if any(s in low for s in ("401", "invalid api key", "incorrect api key",
                              "unauthorized", "403", "forbidden")):
        return "auth"
    if any(s in low for s in ("404", "model not found", "does not exist",
                              "no endpoints")):
        return "model_not_found"
    if "timed out" in low or "timeout" in low:
        return "timeout"
    if "connection" in low or "connect" in low:
        return "connection"
    return "unknown"


def guidance_for(category: str) -> str:
    """One line of advice per error category, for a non-developer reader."""
    return {
        "rate_limit": ("The model provider's free-tier limit was reached. Wait a "
                       "minute and try again, or pick another model on the team panel "
                       "(free limits: OpenRouter 50 requests/day until $10 of "
                       "credit is bought, then 1,000/day; Groq about 1,000/day)."),
        "auth": "The API key was rejected. Check the key for the chosen provider.",
        "model_not_found": ("That model name is not available on this provider; "
                            "choose another model on the team panel."),
        "timeout": "The provider did not answer in time. Try again.",
        "connection": "The provider could not be reached. Check the connection and try again.",
        "unknown": "Something went wrong calling the model. See the details below.",
    }.get(category, "Something went wrong calling the model.")


# ----- Phase 3, Feature 1: the models an agent can be assigned ----------------
# The team configuration panel lets each agent pick its own model. The choices
# are the models this configuration knows: the default model of every provider
# in the shared platform table, the offline stub, and any model the deployment
# names itself (MODEL_PLATFORM / MODEL_NAME, or --platform / --model). A model
# is identified by one key string, "provider:model name", or "stub".
STUB_MODEL = "stub"

# Larger models, one click away. Infrastructure does not replace capability: a
# weak model with a good team around it still fails, so the panel offers
# genuinely capable models next to the free tier. All three go through
# OpenRouter, the platform the hosted app already uses, so the one
# OPENROUTER_API_KEY covers them; unlike openrouter/free they draw on the
# account's paid credits. One per family: (platform, model id, what it is).
# The ids were checked against OpenRouter's public model catalog on
# 2026-12-06; only the Llama id is also in the pinned CAMEL ModelType enum.
# GPT-4o stands in for the original GPT-4: OpenRouter still has a record for
# openai/gpt-4 but no provider serves it, so that id could not run. GPT-4o is
# a strong model that does not spend completion tokens on reasoning, so it
# works inside MAX_COMPLETION_TOKENS with no override.
LARGER_MODELS = (
    ("openrouter", "anthropic/claude-sonnet-5.5", "Anthropic Sonnet class"),
    ("openrouter", "openai/gpt-6.2-sol", "OpenAI GPT class"),
    ("openrouter", "openai/gpt-4o", "GPT-4 class"),
    ("openrouter", "meta-llama/llama-4-maverick", "large open model"),
)
# Models that cost nothing to call: (platform, model id).
FREE_MODELS = (("openrouter", "openrouter/free"),)


@dataclass(frozen=True)
class ModelChoice:
    key: str               # "provider:model name", or "stub"
    platform: str
    model_name: str
    label: str             # the short name the diagram shows
    key_var: str | None    # the environment variable holding the API key
    stub: bool = False
    larger: bool = False   # one of LARGER_MODELS: stronger, and paid
    cost: str = ""         # "free", "paid", or "" when not stated
    note: str = ""         # for a larger model, what it is

    @property
    def panel_label(self) -> str:
        """The label in the panel's model list, which says what a choice costs."""
        if self.larger:
            return f"{self.label} · larger model ({self.note}), uses paid API credits"
        if self.cost == "free":
            return f"{self.label} · free tier, uses no credits"
        return self.label


def model_key(platform: str, model_name: str) -> str:
    return f"{(platform or '').lower()}:{model_name or ''}"


def split_model_key(key: str) -> tuple[str, str]:
    """'provider:model name' -> (provider, model name). Model names may
    themselves contain ':' (llama3.1:8b), so only the first one splits."""
    platform, _, model_name = (key or "").partition(":")
    return platform, model_name


def known_models(platforms: dict, env: dict | None = None,
                 extra: tuple = ()) -> dict:
    """Every model an agent may be assigned, as {key: ModelChoice}.

    `platforms` is the shared table {name: (key_env_var, default_model)}.
    `extra` is a sequence of (platform, model_name) pairs the caller has
    configured itself (the command line's --platform / --model). The list
    is: each provider's default model, the deployment's own model, the
    larger models (LARGER_MODELS), and the offline stub."""
    env = os.environ if env is None else env
    out: dict = {}

    notes = {(p, m): note for p, m, note in LARGER_MODELS}

    def add(platform: str, model_name: str) -> None:
        platform = (platform or "").lower()
        if not platform or not model_name or local_blocked(platform, env):
            return
        key = model_key(platform, model_name)
        if key not in out:
            key_var = platforms.get(platform, (f"{platform.upper()}_API_KEY", None))[0]
            larger = (platform, model_name) in notes
            out[key] = ModelChoice(
                key, platform, model_name, f"{model_name} via {platform}", key_var,
                larger=larger,
                cost="paid" if larger else
                     ("free" if (platform, model_name) in FREE_MODELS else ""),
                note=notes.get((platform, model_name), ""))

    for platform, (_key_var, default_model) in platforms.items():
        add(platform, default_model)
    if env.get("MODEL_NAME"):
        add(env.get("MODEL_PLATFORM") or "openai", env.get("MODEL_NAME"))
    for platform, model_name in extra:
        add(platform, model_name)
    for platform, model_name, _note in LARGER_MODELS:
        add(platform, model_name)
    out[STUB_MODEL] = ModelChoice(STUB_MODEL, "stub", "STUB",
                                  "Offline stub (canned replies, no key)", None, True)
    return out


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


@dataclass
class PreflightResult:
    checks: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    def render(self) -> str:
        lines = ["**Model setup check**"]
        for c in self.checks:
            line = f"{c.name}: {'OK' if c.ok else 'Needs attention'}. {c.detail}"
            lines.append(f"- {line if c.ok else error_text(line)}")
        lines.append("**Ready to start.**" if self.ok
                     else error_text("**Fix the items above before starting.**"))
        return "\n".join(lines)


def preflight(platforms: dict, platform: str | None, model_name: str | None,
              stub: bool = False, env: dict | None = None, create=None) -> PreflightResult:
    """Validate a resolved model configuration before a run starts.

    `platforms` is the shared table {name: (key_env_var, default_model)}.
    `create`, when given, is called as create(platform, model_name) to prove
    the model object can be constructed; it spends no tokens.
    """
    env = os.environ if env is None else env
    result = PreflightResult()
    if stub:
        result.checks.append(Check(
            "Offline stub", True,
            "Offline test mode is on: canned replies, no key or provider needed."))
        return result

    platform = (platform or env.get("MODEL_PLATFORM") or "openai").lower()
    known = platform in platforms
    key_var, default_model = platforms.get(platform, (f"{platform.upper()}_API_KEY", None))
    resolved_model = model_name or env.get("MODEL_NAME") or default_model

    result.checks.append(Check(
        "Provider", known or bool(resolved_model),
        f"'{platform}' is a configured provider." if known
        else f"'{platform}' is not in the provider table; it will be used as a "
             "custom platform with the model name given."))
    result.checks.append(Check(
        "Model name", bool(resolved_model),
        f"Model resolves to '{resolved_model}'." if resolved_model
        else "No model name given and this provider has no default. "
             "Enter a model name."))
    if key_var is None:
        result.checks.append(Check(
            "API key", True, "This provider needs no API key (local model)."))
        if local_blocked(platform, env):
            result.checks.append(Check("Local model", False, LOCAL_ON_HOST))
    else:
        present = bool((env.get(key_var) or "").strip())
        result.checks.append(Check(
            "API key", present,
            f"{key_var} is set." if present
            else f"{key_var} is not set. Put it in .env, or choose the offline "
                 "stub model to try the UI without a key."))
    if create is not None and result.ok:
        try:
            create(platform, resolved_model)
            result.checks.append(Check(
                "Model object", True,
                "The model object was constructed. The key itself is verified "
                "by the provider on the first call."))
        except Exception as exc:  # construction failed: report, do not raise
            result.checks.append(Check(
                "Model object", False,
                f"{guidance_for(classify_error(exc))} Details: {mask_secrets(exc)[:200]}"))
    return result


def call_with_retry(fn, attempts: int = 3, base_delay: float = 0.5,
                    max_delay: float = 8.0, sleep=time.sleep, on_retry=None):
    """Call fn(), retrying transient provider errors with exponential backoff.

    `on_retry(attempt, category, exc)` is called before each retry so the
    caller can tell the user what happened. Permanent errors raise at once.
    """
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            category = classify_error(exc)
            if category not in TRANSIENT or attempt == attempts:
                raise
            if on_retry is not None:
                on_retry(attempt, category, exc)
            sleep(min(base_delay * 2 ** (attempt - 1), max_delay))
    raise last_exc  # pragma: no cover - the loop always returns or raises
