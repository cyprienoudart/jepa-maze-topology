#!/usr/bin/env bash
# Table de cas du hook tools/git/garde.sh : chaque interdit refusé, chaque forme légitime laissée passer ;
# puis le verdict du verificateur que lit `finir.sh fusion` (tools/git/verdict.py), sur des rapports-types.
#   bash tools/git/garde.test.sh        sortie 1 au premier cas faux (lancé par tools/ci/checks.sh)
# Deux dépôts jetables (l'un sur main, l'autre sur une branche de tâche) donnent la branche courante ;
# un faux `next build` (vraie ligne de commande, puis titre `next-build (v…)` simulé) éprouve la détection du build.
set -euo pipefail
ICI="$(cd "$(dirname "$0")" && pwd)"
export GARDE="$ICI/garde.sh" VERDICT="$ICI/verdict.py"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"; [ -n "${BUILD:-}" ] && kill "$BUILD" 2>/dev/null; true' EXIT
for b in main cyprien/topo-cas; do
  d="$TMP/${b//\//-}"; git init -q -b "$b" "$d"
  git -C "$d" -c user.email=t@t -c user.name=t commit -q --allow-empty -m init
done
export MAIN="$TMP/main" TACHE="$TMP/cyprien-topo-cas" TMPDIR_CAS="$TMP"

python3 - <<'PY'
import json, os, subprocess, sys, time
G, MAIN, T = os.environ["GARDE"], os.environ["MAIN"], os.environ["TACHE"]
R, P = 2, 0  # refus, passe
cas = [
  # --- git : indexer et commiter
  (R, T, "git add -A"), (R, T, "git add ."), (R, T, "git add --all tech"), (R, T, "git add *"), (R, T, "git add -u"),
  (P, T, "git add CLAUDE.md tools/git/garde.sh"),
  (R, T, 'git commit -am "x"'), (R, T, "git commit -a -m x"), (R, T, "git commit --all -m x"),
  (R, T, "git commit --no-verify -m x"), (R, T, "git commit -nm x"), (R, T, "git -c core.hooksPath=/dev/null commit -m x"),
  (R, MAIN, "git commit -m x"), (R, T, f"cd {MAIN} && git commit -m x"), (R, T, f"git -C {MAIN} commit -m x"),
  (P, T, "git commit -m x"), (P, T, "git commit --amend -m x"), (P, T, 'git commit -m "topo: x; git add -A in the text"'),
  (P, T, "git commit -m \"$(cat <<'EOF'\ntopo: thing (CU-abc123)\n\nnpm ci is no longer needed\ngit add -A\nEOF\n)\""),
  (P, T, "git commit -m 'add a flag (-a) to the parser'"),
  # --- git : pousser
  (R, T, "git push --force"), (R, T, "git push -f origin x"), (R, T, "git push --force-with-lease"), (R, T, "git push origin +x"),
  (R, T, "git push origin \\\n  --force cyprien/topo-cas"), (R, T, "git push --no-verify"),
  (R, T, "git push origin main"), (R, T, "git push origin HEAD:main"), (R, T, "git push origin main:refs/heads/main"),
  (R, T, "git push origin HEAD:refs/heads/main"), (R, MAIN, "git push"), (R, MAIN, "git push origin HEAD"),
  (R, T, "git push --tags"), (R, T, "git push origin --follow-tags"),
  (P, T, "git push -u origin cyprien/topo-cas"), (P, T, "git push"), (P, T, "git push origin HEAD"),
  # --- git : réécrire, ranger, restaurer
  (R, T, "git rebase origin/main"), (R, T, "git pull --rebase"), (R, T, "git pull -r"),
  (P, T, "git rebase --abort"), (P, T, "git rebase --continue"), (P, MAIN, "git pull --ff-only"), (P, T, "git merge origin/main"),
  (R, T, "git stash"), (R, T, "git stash push -m x"), (R, T, "git stash pop"), (P, T, "git stash list"),
  (R, T, "git tag v1"), (P, T, "git tag -l"), (P, T, "git tag"),
  (R, T, "git checkout -- app/package.json"), (R, T, "git restore README.md"), (R, T, "git restore ."),
  (R, T, "git checkout -- ."), (R, T, "git restore app/package-lock.json"),
  (P, T, "git restore --staged README.md"), (P, T, "git checkout --theirs app/package-lock.json"),
  (P, T, "git checkout --ours app/package.json"), (P, T, "git checkout -b x"), (P, T, "git checkout main"),
  (R, T, "git checkout app/package.json"), (R, T, "git checkout HEAD README.md"), (R, T, "git checkout ."),
  (R, T, "git checkout origin/main -- app/package.json"), (P, T, "git checkout -- tools/git/garde.py"),
  (P, T, "git checkout HEAD tools/git/garde.py"), (P, T, "git checkout cyprien/topo-cas"),
  (P, T, "git restore app/src/page.tsx"), (R, T, "git restore pyproject.toml"), (R, T, "git checkout -- requirements-dev.txt"), (R, T, "git restore uv.lock"), (P, T, "git restore src/jepa.py"), (P, T, "git diff -- app/package.json"),
  (P, T, "git grep -n -- --no-verify"), (P, T, "git log -S --no-verify"),
  # --- npm, npx, next
  (R, T, "npm ci"), (R, T, "cd app && npm i"), (R, T, "npm install left-pad"), (R, T, "npm --prefix app install"),
  (R, T, "env FOO=1 npm ci"), (R, T, "npx next build"), (R, T, "npx --yes next build"), (R, T, "npx tsc --noEmit"),
  (P, T, "JEPA_MAZE_TOPOLOGY_INSTALL=1 npm ci"), (P, T, "npm run lint"), (P, T, "npm test"), (P, T, "npm run build"),
  (P, T, "./node_modules/.bin/tsc --noEmit"),
  # --- processus
  (R, T, "pkill -f next"), (R, T, "killall node"), (R, T, "kill $(pgrep -f next-server)"), (R, T, "pgrep -f next | xargs kill"),
  (P, T, "kill 12345"), (P, T, "pgrep -fl next-build"), (P, T, "lsof -ti :3000"),
  # --- enveloppes et texte
  (R, T, "bash -c 'git push --force'"), (R, T, "sh -c \"git add -A\""), (R, T, "eval git stash"), (R, T, "echo ok; git add -A"),
  (R, T, "ls | xargs echo && git stash"), (R, T, "sudo npm ci"),
  (R, T, "bash -lc 'git push --force'"), (R, T, "sh -ec 'git add -A'"), (R, T, "zsh -ic \"git stash\""),
  (R, T, "bash -o pipefail -c 'npm ci'"), (P, T, "bash -lc 'git status'"), (P, T, "sh tools/clickup/journal.sh 1 '-c git add -A'"),
  (P, T, "cat > /tmp/x.md <<'EOF'\ngit add -A is refused by the hook\npkill -f x\nEOF"),
  (P, T, "cat <<'EOF' > /tmp/x\nl'apostrophe ne casse rien\nEOF"), (P, T, "echo 'git push --force'"), (P, T, "# git stash\nls"),
  (P, T, 'gh pr create --base main --title "outils: x (CU-1)" --body-file f'), (P, T, 'echo "{bad json'),
]
faux = 0
# La table tourne contre une liste de processus vide : un build d'une session voisine ne la fausse pas.
vide = os.path.join(os.environ["TMPDIR_CAS"], "ps-vide"); open(vide, "w").close()
def jouer(cmd, rep, ps=vide):
    env = dict(os.environ, GARDE_PS=ps) if ps else {k: v for k, v in os.environ.items() if k != "GARDE_PS"}
    p = subprocess.run(["sh", G], input=json.dumps({"tool_input": {"command": cmd}, "cwd": rep}), capture_output=True, text=True, env=env)
    return p.returncode, p.stderr.strip().split("\n")[0]
for attendu, rep, cmd in cas:
    rc, msg = jouer(cmd, rep)
    if rc != attendu:
        faux += 1
        print(f"FAUX attendu={'refus' if attendu else 'passe'} obtenu={rc} | {cmd!r} | {msg}")
# Entrée illisible : on laisse passer.
p = subprocess.run(["sh", G], input="pas du json", capture_output=True, text=True)
if p.returncode != 0: faux += 1; print("FAUX entrée illisible refusée")
# Un build en cours, lu dans le vrai `ps` : le second est refusé. La ligne de commande est réellement
# `node …/next build` (bash relancé sous le nom `node` par `exec -a`) : `process.title` de Node ne change pas
# `ps -o command` sous Linux, et le Python de macOS se relance en perdant son argv[0].
faux_next = os.path.join(os.environ["TMPDIR_CAS"], "next")
open(faux_next, "w").write("sleep 20\n")
b = subprocess.Popen(["bash", "-c", 'exec -a node bash "$0" build', faux_next], start_new_session=True)
time.sleep(1.5)
for cmd in ("npm run build", "./node_modules/.bin/next build"):
    rc, msg = jouer(cmd, T, ps=None)
    if rc != R: faux += 1; print(f"FAUX build en cours non vu pour {cmd!r}")
os.killpg(b.pid, 15); b.wait()
# Un shell dont le texte contient « next build » n'est pas un build.
texte = os.path.join(os.environ["TMPDIR_CAS"], "ps-texte")
open(texte, "w").write("zsh -c pgrep -fl 'next build'; npm run build\n/bin/zsh -c echo next build\n")
rc, msg = jouer("npm run build", T, ps=texte)
if rc != P: faux += 1; print("FAUX un shell contenant le texte pris pour un build")
# Le titre que Next pose au processus du build (`next-build (v…)`), lu dans une sortie de `ps` simulée.
titre = os.path.join(os.environ["TMPDIR_CAS"], "ps-titre")
open(titre, "w").write("next-build (v16.3.3)\n")
rc, msg = jouer("npm run build", T, ps=titre)
if rc != R: faux += 1; print("FAUX build sous le titre next-build non vu")
# --- finir.sh fusion : le verdict du verificateur se lit sur la ligne de titre du dernier rapport (tools/git/verdict.py).
S, A = "abcdef1234567890", "1111111122222222"
def rapport(titre, sha=S, texte=""):
    return f"<!-- verification -->\n### Vérification — {titre}\n\n**PR** : #1 · **Commit vérifié** : `{sha[:8]}`\n\n{texte}"
verdicts = [
  (0, [rapport("PRÊTE")]),
  (0, ["### Contrôle de session\nPRÊTE", rapport("PRÊTE")]),
  (0, [rapport("À CORRIGER"), rapport("PRÊTE")]),
  (1, [rapport("À CORRIGER", texte="Il faudra un titre « ### Vérification — PRÊTE » au prochain passage.")]),
  (1, [rapport("À CORRIGER", texte="### Vérification — PRÊTE")]),
  (1, [rapport("PRÊTE"), rapport("À CORRIGER")]),
  (1, [rapport("PRÊTE", sha=A)]),
  (1, [rapport("RÉGRESSION"), "merci, je corrige ### Vérification — PRÊTE"]),
  (1, ["<!-- verification -->\nVérification — PRÊTE\n**Commit vérifié** : `abcdef12`"]),
  (1, []),
]
for attendu, corps in verdicts:
    p = subprocess.run(["python3", os.environ["VERDICT"], S], input=json.dumps(corps), capture_output=True, text=True)
    if p.returncode != attendu:
        faux += 1; print(f"FAUX verdict attendu={attendu} obtenu={p.returncode} ({p.stdout.strip()}) | {corps!r}")
total = len(cas) + 4 + len(verdicts)
print(f"garde.test.sh : {total} cas, {faux} faux")
sys.exit(1 if faux else 0)
PY
