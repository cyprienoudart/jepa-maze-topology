#!/usr/bin/env bash
# Contrôles propres au projet, appelés par tools/ci/checks.sh (étape [projet], bloquante).
# Lancé à la racine du dépôt, en CI (CI=true) comme en local. Sortie non nulle = échec.
# Environnement Python géré par uv (pyproject.toml, uv.lock) ; .venv est local, ignoré par git.
set -euo pipefail
uv sync --frozen --quiet
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen pytest -q
