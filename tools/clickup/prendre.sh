#!/bin/sh
# Prendre une tâche ClickUp (CLAUDE.md, « Une session ») :
#   sh tools/clickup/prendre.sh                 les tâches libres, dans l'ordre où les prendre
#   sh tools/clickup/prendre.sh suivante        prend la première tâche libre et imprime sa fiche
#   sh tools/clickup/prendre.sh <id>            prend cette tâche, quel que soit son type (refus si elle n'est pas
#                                               libre : statut, assigné, dépendances) et imprime sa fiche
#   sh tools/clickup/prendre.sh lire <id>       imprime la fiche sans rien prendre
# Libre : `to do` sans assigné, ou `changes requested` (à reprendre par n'importe quelle session) ; tag `agent-ok` ;
# aucun tag `info`, `pilote`, `humain`, `décision`, pas un milestone ; palier en cours (premier milestone ouvert)
# ou en retard, ou `anticipable` ;
# dépendances toutes `complete`. Ordre : changes requested d'abord, puis priorité, palier, numéro.
# Toutes les sessions sont le même utilisateur ClickUp : l'assigné ne distingue pas deux sessions.
# La prise passe donc par un verrou local atomique (mkdir), puis relit le statut juste avant d'écrire.
set -eu
ici=$(cd "$(dirname "$0")" && pwd)
CU="$ici/cu.sh" CONFIG="$ici/config.json" VERROUS="/private/tmp/claude-$(id -u)/jepa-maze-topology-prises" exec python3 - "$@" <<'PY'
import json, os, re, subprocess, sys, time

c = json.load(open(os.environ["CONFIG"]))
def cu(*a):
    r = subprocess.run(["sh", os.environ["CU"], *a], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except ValueError:
        sys.exit(f"ClickUp : réponse illisible pour {a[:2]} : {r.stdout[:200]} {r.stderr[:200]}")

EXCLUS = {"info", "pilote", "humain", "décision"}
MOI = []
def moi():
    if not MOI: MOI.append(cu("GET", "/user")["user"]["id"])
    return MOI[0]

def palier_en_cours():
    # Un palier = un milestone ClickUp (custom_item_id 1) tagué palier-<n> : le premier qui n'est pas complete.
    ouverts = []
    for liste in c["lists"].values():
        r = cu("GET", f"/list/{liste}/task?custom_items%5B%5D=1")
        if "tasks" not in r: sys.exit(f"ClickUp : {r}")
        ouverts += [palier(t) for t in r["tasks"] if palier(t) < 99]
    if not ouverts: sys.exit("Aucun milestone de palier ouvert (tag palier-<n>). Demander au pilote.")
    return min(ouverts)

def palier(t):
    for g in t["tags"]:
        m = re.fullmatch(r"palier-(\d+)", g["name"])
        if m: return int(m.group(1))
    return 99

def numero(t):
    m = re.match(r"(\d+)\.(\d+)\b", t["name"])
    return tuple(int(x) for x in m.groups()) if m else (99, 999)

def statut(t): return t["status"]["status"]

def libre(t, courant, motif=False, choisie=False):
    tags = {g["name"] for g in t["tags"]}
    raisons = []
    if statut(t) == "to do":
        if t["assignees"]: raisons.append("déjà assignée")
    elif statut(t) == "changes requested":
        if any(x["id"] != moi() for x in t["assignees"]): raisons.append("assignée à quelqu'un d'autre")
    else: raisons.append(f"statut {statut(t)}")
    if tags & {"info"}: raisons.append("tag info")
    if t.get("custom_item_id") == 1: raisons.append("milestone (un palier ne se prend pas)")
    # Une tâche nommée par l'humain se prend quel que soit son type ; seule la file automatique trie.
    if not choisie and "agent-ok" not in tags: raisons.append("pas agent-ok")
    if not choisie and tags & EXCLUS - {"info"}: raisons.append("tag " + ", ".join(sorted(tags & EXCLUS - {"info"})))
    if not choisie and palier(t) > courant and "anticipable" not in tags: raisons.append(f"palier-{palier(t)} > palier en cours ({courant}), pas anticipable")
    if not raisons:
        for d in t.get("dependencies") or []:
            if d.get("task_id") == t["id"]:
                s = cu("GET", f"/task/{d['depends_on']}")
                if s.get("status", {}).get("status") != "complete":
                    raisons.append(f"attend CU-{d['depends_on']} ({s.get('status', {}).get('status', '?')})")
    return raisons if motif else not raisons

def candidates():
    courant = palier_en_cours()
    taches = []
    for liste in c["lists"].values():
        page = 0
        while True:
            r = cu("GET", f"/list/{liste}/task?subtasks=true&page={page}&statuses[]=to%20do&statuses[]=changes%20requested")
            if "tasks" not in r: sys.exit(f"ClickUp : {r}")
            taches += r["tasks"]
            if r.get("last_page", True): break
            page += 1
    ordre = lambda t: (statut(t) != "changes requested", int((t.get("priority") or {}).get("id") or 4), palier(t), numero(t))
    return courant, [t for t in sorted(taches, key=ordre) if libre(t, courant)]

def fiche(tid):
    t = cu("GET", f"/task/{tid}?include_markdown_description=true&include_subtasks=true")
    if "id" not in t: sys.exit(f"ClickUp : {t}")
    p = (t.get("priority") or {}).get("priority", "aucune")
    print(f"# {t['name']}  (CU-{t['id']})\n{t['url']}")
    print(f"statut : {statut(t)} · priorité : {p} · tags : {', '.join(g['name'] for g in t['tags'])} · assignés : {', '.join(a['username'] for a in t['assignees']) or 'personne'}")
    if t.get("parent"):
        par = cu("GET", f"/task/{t['parent']}?include_markdown_description=true")
        print(f"\n## Parente : {par.get('name')} (CU-{t['parent']}) : sa fiche vaut pour cette sous-tâche\n{par.get('markdown_description') or ''}")
    print("\n## Fiche\n" + (t.get("markdown_description") or "(vide)"))
    for cl in t.get("checklists", []):
        print(f"\n## Checklist « {cl['name']} »")
        for it in cl["items"]:  # orderindex vaut None : l'API rend déjà l'ordre
            print(f"- [{'x' if it['resolved'] else ' '}] {it['name']}")
    for d in t.get("dependencies") or []:
        autre = d["depends_on"] if d["task_id"] == t["id"] else d["task_id"]
        s = cu("GET", f"/task/{autre}")
        sens = "attend" if d["task_id"] == t["id"] else "bloque"
        print(f"\nDépendance : {sens} CU-{autre} — {s.get('name')} [{s.get('status', {}).get('status')}]")
    for s in (t.get("subtasks") or []):
        print(f"Sous-tâche : CU-{s['id']} — {s['name']} [{s['status']['status']}]")
    com = cu("GET", f"/task/{tid}/comment").get("comments", [])
    print(f"\n## Journal ({len(com)} commentaires, du plus ancien au plus récent)")
    for m in sorted(com, key=lambda m: int(m["date"])):
        print("- " + m["comment_text"].strip().replace("\n", "\n  "))

def prendre(t, courant, choisie=False):
    raisons = libre(t, courant, motif=True, choisie=choisie)
    if raisons: sys.exit(f"Refusé : CU-{t['id']} n'est pas libre ({'; '.join(raisons)}).")
    # Le verrou ne couvre que l'instant entre la relecture et l'écriture ; ensuite le statut protège.
    # Plus vieux que 2 minutes, il vient d'une prise finie (ou ratée) : on le reprend.
    os.makedirs(os.environ["VERROUS"], exist_ok=True)
    v = os.path.join(os.environ["VERROUS"], t["id"])
    try:
        if time.time() - os.stat(v).st_mtime > 120: os.rmdir(v)
    except FileNotFoundError:
        pass
    try:
        os.mkdir(v)
    except FileExistsError:
        return False
    frais = cu("GET", f"/task/{t['id']}")
    if libre(frais, courant, motif=True, choisie=choisie): return False
    r = cu("PUT", f"/task/{t['id']}", json.dumps({"status": "in progress", "assignees": {"add": [moi()]}}))
    if r.get("status", {}).get("status") != "in progress": sys.exit(f"ClickUp : prise non confirmée : {r}")
    print(f"Prise : CU-{t['id']} — {t['name']} → in progress, assignée. Reste à poster [START].\n")
    return True

a = sys.argv[1:]
if not a:
    courant, ts = candidates()
    for t in ts:
        print(f"CU-{t['id']}  [{statut(t)}] p{(t.get('priority') or {}).get('id', '-')}  {t['name']}")
    print(f"{len(ts)} tâche(s) libre(s) · palier en cours : palier-{courant}.")
elif a[0] == "lire" and len(a) == 2:
    fiche(a[1].removeprefix("CU-"))
elif a[0] == "suivante":
    courant, ts = candidates()
    for t in ts:
        if prendre(t, courant):
            fiche(t["id"]); break
    else:
        sys.exit("Aucune tâche libre : rien à prendre.")
elif len(a) == 1:
    tid = a[0].removeprefix("CU-")
    t = cu("GET", f"/task/{tid}")
    if "id" not in t: sys.exit(f"ClickUp : {t}")
    if not prendre(t, palier_en_cours(), choisie=True): sys.exit(f"Refusé : CU-{tid} vient d'être prise par une autre session.")
    fiche(tid)
else:
    sys.exit("usage : sh tools/clickup/prendre.sh [suivante | <id> | lire <id>]")
PY
