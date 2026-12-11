#!/usr/bin/env python3
"""Verdict du verificateur sur une PR, lu par `finir.sh fusion`.

  gh pr view <n> --json comments --jq '[.comments[].body]' | python3 tools/git/verdict.py <sha>

Sortie 0 si le DERNIER rapport (`<!-- verification -->`) qui cite le commit `<sha>` sur sa ligne
« Commit vérifié » porte le titre `### Vérification — PRÊTE` ; 1 sinon, ou sans rapport. Seule la ligne de
titre compte : un rapport « À CORRIGER » qui cite la chaîne du titre PRÊTE dans son texte reste « À CORRIGER ».
Un À CORRIGER posté après un PRÊTE sur le même commit bloque donc la fusion.
Cas éprouvés : tools/git/garde.test.sh.
"""
import json
import re
import sys

MARQUEUR = "<!-- verification -->"


def verdict(corps, sha):
    """Le titre du dernier rapport sur `sha` (« PRÊTE », « À CORRIGER »…), ou None."""
    court = re.escape(sha[:8])
    dernier = None
    for c in corps:
        if MARQUEUR not in c:
            continue
        rapport = c.split(MARQUEUR, 1)[1]
        if not re.search(r"Commit vérifié\W*`?" + court, rapport):
            continue
        # Le titre est la première ligne non vide qui suit le marqueur, sans rien d'autre.
        lignes = [l.strip() for l in rapport.splitlines() if l.strip()]
        m = re.fullmatch(r"### Vérification — (.+)", lignes[0]) if lignes else None
        dernier = m.group(1).strip() if m else "(titre illisible)"
    return dernier


def main():
    if len(sys.argv) != 2 or len(sys.argv[1]) < 8:
        sys.stderr.write("usage : … | python3 verdict.py <sha>\n")
        return 2
    v = verdict(json.load(sys.stdin), sys.argv[1])
    print(v or "(aucun rapport sur ce commit)")
    return 0 if v == "PRÊTE" else 1


if __name__ == "__main__":
    sys.exit(main())
