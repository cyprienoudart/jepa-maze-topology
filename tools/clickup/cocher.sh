#!/bin/sh
# Cocher les éléments de checklist d'une tâche (CLAUDE.md, « Checklists »), par un motif de leur nom.
#   sh tools/clickup/cocher.sh <id>               liste les éléments et leur état, sans rien cocher
#   sh tools/clickup/cocher.sh <id> "<motif>" …   coche chaque élément dont le nom contient un motif (casse ignorée)
# Sortie 1 si un motif ne correspond à aucun élément, ou à plus d'un élément encore ouvert (il faut le préciser).
set -eu
ici=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] || { sed -n '2,5p' "$0"; exit 1; }
CU="$ici/cu.sh" exec python3 - "$@" <<'PY'
import json, os, subprocess, sys
tache, motifs = sys.argv[1].removeprefix("CU-"), sys.argv[2:]
def cu(*a):
    r = subprocess.run(["sh", os.environ["CU"], *a], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except ValueError:
        sys.exit(f"ClickUp : réponse illisible : {r.stdout[:200]}")
elements = [(cl, it) for cl in cu("GET", f"/task/{tache}").get("checklists", []) for it in cl["items"]]
if not motifs:
    for cl, it in elements:
        print(f"[{'x' if it['resolved'] else ' '}] {cl['name']} · {it['name']}")
    sys.exit(0)
erreur = 0
for m in motifs:
    pris = [(cl, it) for cl, it in elements if m.lower() in it["name"].lower()]
    ouverts = [(cl, it) for cl, it in pris if not it["resolved"]]
    if not pris:
        print(f"aucun élément ne contient « {m} »"); erreur = 1; continue
    if len(ouverts) > 1:
        print(f"« {m} » désigne {len(ouverts)} éléments ouverts : préciser"); erreur = 1; continue
    for cl, it in ouverts:
        cu("PUT", f"/checklist/{cl['id']}/checklist_item/{it['id']}", json.dumps({"resolved": True}))
        print(f"coché : {cl['name']} · {it['name'][:80]}")
    if not ouverts:
        print(f"déjà coché : « {m} »")
sys.exit(erreur)
PY
