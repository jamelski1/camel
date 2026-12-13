#!/usr/bin/env bash
# One-shot environment setup for SENG 691 Group 3 - CAMEL (Phases 1 to 3).
# Steps 1-4 are the Phase 1 steps recorded in docs/SETUP_NOTES.md; step 5 adds
# Gradio, which the Playground (demo/playground.py) and the offline test
# suites import.
# Requires: git, and uv (https://docs.astral.sh/uv/) on PATH.
# Every package version comes from constraints.txt, so a later clone installs
# the same environment the suites were verified on.
set -euo pipefail
cd "$(dirname "$0")"

echo "[1/5] Fetching CAMEL source (git submodule, pinned commit)..."
git submodule update --init --depth 1 camel

echo "[2/5] Ensuring Python 3.10 is available (CAMEL CI uses 3.10)..."
uv python install 3.10

echo "[3/5] Creating virtual environment .venv ..."
uv venv --python 3.10 .venv

echo "[4/5] Installing CAMEL from source in editable mode (versions pinned by constraints.txt)..."
uv pip install --python .venv/bin/python -e ./camel -c constraints.txt

echo "[5/5] Installing Gradio (Playground UI and test suites)..."
uv pip install --python .venv/bin/python gradio==6.30.0 -c constraints.txt

echo
echo "Done. Next steps (all offline, no API key needed):"
echo "  .venv/bin/python demo/check_env.py"
echo "  .venv/bin/python demo/playground.py --stub     # the app, on the offline stub model"
echo "  .venv/bin/python demo/test_phase3.py           # see README.md for the full test list"
echo "For a real model: cp .env.example .env, then put your own key in .env"
