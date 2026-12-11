#!/bin/sh
# Hook PreToolUse (Bash) : les gestes que CLAUDE.md interdit sur l'arbre partagé, refusés par la machine.
# La logique est dans garde.py ; la table de cas dans garde.test.sh (lancée par tools/ci/checks.sh).
#   echo '{"tool_input":{"command":"git add -A"},"cwd":"."}' | sh tools/git/garde.sh   # essai à la main
exec python3 "$(dirname "$0")/garde.py"
