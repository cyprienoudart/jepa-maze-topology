#!/bin/sh
# Poster un commentaire de journal sur une tâche (CLAUDE.md, « Journal »), sans fabriquer de JSON à la main.
#   sh tools/clickup/journal.sh <id> <fichier>      le texte du fichier (multi-ligne, guillemets, accents)
#   sh tools/clickup/journal.sh <id> - < fichier    depuis stdin
#   sh tools/clickup/journal.sh <id> "[PROGRESS] …" un texte court en argument
# Le texte doit commencer par un marqueur ([START], [PROGRESS], [RESULT]…). Sortie 1 si ClickUp ne confirme pas.
set -eu
ici=$(cd "$(dirname "$0")" && pwd)
[ $# -eq 2 ] || { sed -n '2,6p' "$0"; exit 1; }
CU="$ici/cu.sh" exec python3 - "$1" "$2" <<'PY'
import json, os, re, subprocess, sys
tache, source = sys.argv[1], sys.argv[2]
if not re.fullmatch(r"[a-z0-9]{6,}", tache.removeprefix("CU-")):
    sys.exit(f"id de tâche illisible : {tache}")
tache = tache.removeprefix("CU-")
texte = sys.stdin.read() if source == "-" else (open(source).read() if os.path.isfile(source) else source)
texte = texte.strip()
if not re.match(r"\[[A-Z-]+\]", texte):
    sys.exit("le commentaire doit commencer par un marqueur : [START], [PROGRESS], [RESULT], [DECISION]…")
r = subprocess.run(["sh", os.environ["CU"], "POST", f"/task/{tache}/comment",
                    json.dumps({"comment_text": texte, "notify_all": False})], capture_output=True, text=True)
try:
    ok = "id" in json.loads(r.stdout)
except ValueError:
    ok = False
if not ok:
    sys.exit(f"ClickUp n'a pas confirmé le commentaire : {r.stdout[:200]} {r.stderr[:200]}")
print(f"commentaire posté sur CU-{tache} : {texte.splitlines()[0][:80]}")
PY
