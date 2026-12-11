#!/usr/bin/env python3
"""Hook PreToolUse (Bash) : les gestes que CLAUDE.md interdit sur l'arbre partagé, refusés par la machine.

Lu sur stdin : le JSON du hook ({"tool_input": {"command": …}, "cwd": …}). Code 2 = refus, message sur
stderr renvoyé à l'agent ; 0 = laisse passer (y compris une entrée illisible : un hook ne bloque pas
une session sur sa propre panne). Cas éprouvés : tools/git/garde.test.sh (lancé par tools/ci/checks.sh).

L'analyse suit la grammaire du shell autant qu'il le faut : corps de heredoc ignorés, lignes de
continuation jointes, guillemets respectés, `bash -c` (`-lc`, `-ec`…) / `sh -c` / `eval` et `$( … )` analysés.
"""
import json
import os
import re
import subprocess
import sys

# Fichiers partagés entre sessions (CLAUDE.md, « Zones partagées ») : `checkout`/`restore` de l'un d'eux est refusé.
PARTAGES = re.compile(r"(^|/)(package(-lock)?\.json|\.env\.example|README\.md|pyproject\.toml|requirements[^/]*\.txt|uv\.lock)$")
SEPARATEURS = {";", "&", "|", "&&", "||", "(", ")", "\n", "$(", "`"}
ENVELOPPES = {"sudo", "time", "command", "exec", "nohup", "nice", "xargs"}
SHELLS = {"sh", "bash", "zsh", "dash"}


class Refus(Exception):
    pass


def refus(pourquoi, quoi_faire):
    raise Refus(f"Refusé par tools/git/garde.sh : {pourquoi}.\n{quoi_faire}")


# ---------------------------------------------------------------- lecture du shell

def sans_heredocs(texte):
    """Retire le corps des heredocs (`<<EOF … EOF`, `<<-'X' … X`) : c'est du texte, pas des commandes."""
    sortie, lignes, i = [], texte.split("\n"), 0
    while i < len(lignes):
        ligne = lignes[i]
        sortie.append(ligne)
        fins = re.findall(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1", ligne)
        i += 1
        for _, fin in fins:
            while i < len(lignes) and lignes[i].strip() != fin:
                i += 1
            i += 1  # la ligne de fin
    return "\n".join(sortie)


def jetons(texte):
    """Découpe en jetons en respectant les guillemets ; rend les séparateurs comme jetons à part."""
    texte = re.sub(r"\\\n", " ", sans_heredocs(texte))
    out, cur, i, n = [], [], 0, len(texte)
    def pousser():
        if cur:
            out.append("".join(cur)); cur.clear()
    while i < n:
        c = texte[i]
        if c == "'":
            j = texte.find("'", i + 1)
            j = n if j < 0 else j
            cur.append(texte[i + 1:j]); i = j + 1; continue
        if c == '"':
            j, morceau = i + 1, []
            while j < n and texte[j] != '"':
                if texte[j] == "\\" and j + 1 < n:
                    morceau.append(texte[j + 1]); j += 2; continue
                morceau.append(texte[j]); j += 1
            # Une substitution `$( … )` dans des guillemets s'exécute : on l'analyse à part.
            for sub in re.findall(r"\$\(([^()]*)\)", "".join(morceau)):
                out.append(("SUB", sub))
            cur.append("".join(morceau)); i = j + 1; continue
        if c == "\\" and i + 1 < n:
            cur.append(texte[i + 1]); i += 2; continue
        if c == "#" and not cur and (i == 0 or texte[i - 1] in " \t\n;&|("):
            while i < n and texte[i] != "\n":
                i += 1
            continue
        if c in " \t":
            pousser(); i += 1; continue
        if texte.startswith("$(", i):
            pousser(); out.append("$("); i += 2; continue
        for sep in ("&&", "||", ";", "&", "|", "(", ")", "\n", "`"):
            if texte.startswith(sep, i):
                pousser(); out.append(sep); i += len(sep); break
        else:
            cur.append(c); i += 1
    pousser()
    return out


def segments(texte):
    seg, subs = [], []
    for t in jetons(texte):
        if isinstance(t, tuple):
            subs.append(t[1]); continue
        if t in SEPARATEURS:
            if seg: yield seg
            seg = []
        else:
            seg.append(t)
    if seg: yield seg
    for s in subs:
        yield from segments(s)


# ---------------------------------------------------------------- état de la machine

def branche(args_git, rep):
    r = subprocess.run(["git", *args_git, "branch", "--show-current"], cwd=rep, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def build_en_cours():
    """Le processus du build se renomme `next-build (v…)` ; avant, c'est `node …/next build`.
    GARDE_PS (un fichier) remplace la sortie de `ps` : la table de cas ne dépend pas des voisins."""
    faux = os.environ.get("GARDE_PS")
    if faux:
        lignes = open(faux).read().splitlines()
    else:
        lignes = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True).stdout.splitlines()
    for l in lignes:
        if l.startswith("next-build") or re.match(r"\S*node\S*\s+\S*/next\s+build\b", l):
            return l[:100]
    return ""


# ---------------------------------------------------------------- règles

def git(seg, rep):
    g, globaux = seg[1:], []
    while g and g[0].startswith("-"):
        o = g.pop(0)
        if o in ("-C", "-c", "--git-dir", "--work-tree", "--namespace") and g:
            v = g.pop(0)
            if o == "-C":
                rep = os.path.join(rep, os.path.expanduser(v)); continue
            if o == "-c" and re.match(r"core\.hooksPath", v, re.I):
                refus("contourner le pre-commit par core.hooksPath", "Corriger ce que le pre-commit signale.")
            globaux += [o, v]
        elif o.startswith(("--git-dir=", "--work-tree=")):
            globaux.append(o)
    if not g:
        return
    sub, args = g[0], g[1:]
    courtes = "".join(a[1:] for a in args if re.fullmatch(r"-[A-Za-z]+", a))
    if sub in ("commit", "push", "merge", "cherry-pick", "revert", "am", "pull") and "--no-verify" in args:
        refus("--no-verify contourne le pre-commit", "Corriger ce que le pre-commit signale, puis recommencer.")
    if sub == "add" and any(a in ("-A", "--all", ".", "./", ":/", "*", "-u", "--update") for a in args):
        refus("on n'indexe que ses propres fichiers", "git add <chemin> … explicitement, puis git diff --cached --stat.")
    if sub == "commit":
        valeurs, i, drapeaux = {"-m", "-F", "-C", "-c", "--message", "--file", "--author", "--date"}, 0, ""
        while i < len(args):
            a = args[i]
            if a in valeurs:
                i += 2; continue
            if re.fullmatch(r"-[A-Za-z]+", a):
                drapeaux += a[1:].split("m")[0].split("F")[0]  # ce qui suit m/F est leur valeur
            i += 1
        if "a" in drapeaux or "--all" in args:
            refus("git commit -a indexe le travail des autres sessions", "git add <chemin> … puis git commit sans -a.")
        if "n" in drapeaux:
            refus("-n (--no-verify) contourne le pre-commit", "Corriger ce que le pre-commit signale.")
        if branche(globaux, rep) == "main":
            refus("on ne commite jamais sur main", "bash tools/git/tache.sh new <prenom>/<zone>-<sujet>, puis EnterWorktree.")
    if sub == "push":
        if "f" in courtes or any(a.startswith("--force") or a == "--mirror" for a in args):
            refus("jamais de push --force", "git fetch origin main && git merge origin/main, puis git push.")
        if "--tags" in args or "--follow-tags" in args:
            refus("le pilote seul publie les versions", "Ne pas pousser de tag.")
        refs = [a for a in args if not a.startswith("-")]
        courante = branche(globaux, rep)
        if len(refs) <= 1 and courante == "main":
            refus("on ne pousse jamais sur main", "Pousser la branche de la tâche (bash tools/git/finir.sh pr …).")
        for r in refs[1:]:
            if r.startswith("+"):
                refus("jamais de push --force (+ref)", "git merge origin/main, puis git push.")
            dest = r.split(":", 1)[-1].removeprefix("refs/heads/")
            if dest == "HEAD":
                dest = courante
            if dest == "main":
                refus("on ne pousse jamais sur main", "Pousser la branche de la tâche, puis PR (bash tools/git/finir.sh pr …).")
    if sub == "pull" and ("--rebase" in args or "r" in courtes or any(a.startswith("--rebase=") and a != "--rebase=false" for a in args)):
        refus("jamais de rebase", "git pull --ff-only, ou git merge origin/main dans le worktree.")
    if sub == "rebase" and not any(a in ("--abort", "--quit", "--continue", "--skip") for a in args):
        refus("jamais de rebase (CLAUDE.md, Fusion)", "git fetch origin main && git merge origin/main dans le worktree.")
    if sub == "stash" and not (args and args[0] in ("list", "show")):
        refus("git stash est une pile commune à toutes les sessions", "Un commit de travail sur sa branche à la place.")
    if sub == "tag" and args and not any(a in ("-l", "--list", "-n", "--contains", "--points-at", "--merged") for a in args):
        refus("le pilote seul pose les tags", "Ne pas poser de tag.")
    if sub in ("checkout", "restore"):
        if "--staged" in args and "--worktree" not in args and "-W" not in args:
            return  # désindexer : l'arbre n'est pas touché
        if any(a in ("--ours", "--theirs", "-b", "-B", "--orphan", "-c", "-C", "--detach") for a in args):
            return  # résoudre un conflit, ou créer une branche
        # Sans `--`, git lit chaque argument qui n'est pas une option comme une ref ou un chemin :
        # `checkout <fichier>` et `checkout <ref> <fichier>` rendent le fichier à la ref, comme après `--`.
        chemins = args[args.index("--") + 1:] if "--" in args else args
        chemins = [c for c in chemins if not c.startswith("-")]
        if any(c in (".", "./", ":/", "*") for c in chemins):
            refus(f"git {sub} . efface le travail non commité de tout l'arbre", "Nommer ses propres fichiers.")
        if any(PARTAGES.search(c) for c in chemins):
            refus("rendre un fichier partagé à HEAD efface le travail des voisins",
                  "Retirer seulement ses propres hunks (git diff, puis édition), jamais le fichier entier.")


def npm(seg, env):
    a, i = seg[1:], 0
    while i < len(a) and a[i].startswith("-"):
        i += 2 if a[i] in ("--prefix", "-C", "-w", "--workspace") else 1
    sub = a[i] if i < len(a) else ""
    if sub in ("i", "in", "ins", "inst", "insta", "instal", "install", "isnt", "add", "ci", "clean-install",
               "install-clean", "it", "uninstall", "un", "unlink", "remove", "rm", "r", "update", "up", "upgrade") \
            and env.get("JEPA_MAZE_TOPOLOGY_INSTALL") != "1":
        refus("npm install/ci réécrit node_modules sous les serveurs des autres sessions",
              "Le dire d'abord à l'humain, puis relancer préfixé de JEPA_MAZE_TOPOLOGY_INSTALL=1.")
    if sub in ("run", "run-script") and a[i + 1:i + 2] == ["build"]:
        b = build_en_cours()
        if b:
            refus("un next build tourne déjà sur la machine (un seul à la fois)", f"En cours : {b}\nAttendre sa fin, puis relancer.")


def analyser(texte, rep, profondeur=0):
    segs = list(segments(texte))
    progs = []
    for seg in segs:
        env = {}
        while seg:
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", seg[0]):
                k, _, v = seg.pop(0).partition("="); env[k] = v
            elif os.path.basename(seg[0]) == "env":
                seg.pop(0)
                while seg and seg[0].startswith("-"):
                    seg.pop(0)
            elif os.path.basename(seg[0]) in ENVELOPPES:
                seg.pop(0)
                while seg and seg[0].startswith("-"):
                    seg.pop(0)
            else:
                break
        if not seg:
            continue
        prog = os.path.basename(seg[0])
        progs.append(prog)
        if prog == "cd" and len(seg) > 1:
            rep = os.path.join(rep, os.path.expanduser(seg[1])); continue
        if prog in SHELLS or prog == "eval":
            # `-c` seul ou groupé avec d'autres drapeaux courts (`bash -lc`, `sh -ec`, `zsh -ic`).
            drap = [k for k, a in enumerate(seg[1:-1], 1) if re.fullmatch(r"-[A-Za-z]*c[A-Za-z]*", a)]
            corps = " ".join(seg[1:]) if prog == "eval" else (seg[drap[0] + 1] if drap else None)
            if corps is not None and profondeur < 3:
                analyser(corps, rep, profondeur + 1)
            continue
        if prog in ("pkill", "killall"):
            refus("on ne tue jamais un processus par motif", "Trouver le pid exact (lsof -i :<port>, ps), vérifier qu'il est le sien, puis kill <pid>.")
        if prog == "npx":
            a = [x for x in seg[1:] if not x.startswith("-")]
            if a and a[0] in ("next", "tsc"):
                refus(f"jamais npx {a[0]}", f"Depuis le dossier du projet Node : ./node_modules/.bin/{a[0]} … ou npm run <script>.")
        if prog == "npm":
            npm(seg, env)
        if prog == "next" or seg[0].endswith("/next"):
            if seg[1:2] == ["build"] and build_en_cours():
                refus("un next build tourne déjà sur la machine (un seul à la fois)", "Attendre sa fin, puis relancer.")
        if prog == "git":
            git(seg, rep)
    if "kill" in progs and ("pgrep" in progs or re.search(r"\bpgrep\b", texte)):
        refus("tuer ce que rend pgrep, c'est tuer par motif", "Trouver le pid exact, vérifier qu'il est le sien, puis kill <pid>.")


def main():
    try:
        d = json.load(sys.stdin)
        cmd = d.get("tool_input", {}).get("command", "") or ""
        cwd = d.get("cwd") or os.getcwd()
    except Exception:
        return 0
    try:
        analyser(cmd, cwd)
    except Refus as r:
        sys.stderr.write(str(r) + "\n")
        return 2
    except Exception:
        return 0  # panne du hook : on ne bloque pas la session
    return 0


if __name__ == "__main__":
    sys.exit(main())
