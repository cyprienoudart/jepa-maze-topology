# jepa-maze-topology

Mini-projet du Parcours Recherche EPITA avec Michael Aupetit : suivre la topologie du nuage d'embeddings d'un petit JEPA conditionné par l'action pendant son entraînement, dans deux labyrinthes vus de dessus (pilier central, en U), par homologie persistante, rang effectif, sonde linéaire de la position et corrélation des distances.

Ce fichier contient les règles de travail, et rien d'autre. **Aucun contexte détaillé, statut, chiffre, résultat, compte rendu ni document ici ou dans un autre `.md` du dépôt** : tout ça vit dans ClickUp (tâches, commentaires, tâches `info`).

## Le projet

- **Contexte, objectifs, paliers** : tâche `info` [Mini-projet jepa-maze-topology](https://app.clickup.com/t/1an2tzqvt9n), et les milestones de la liste (un par palier, avec son objectif et son « Fini quand »). À lire en début de session.
- **Stack** : Python, environnement géré par uv (`pyproject.toml`, `uv.lock`, version dans `.python-version`) ; paquet `jepa_maze_topology` dans `src/`. PyTorch sur CPU ou MPS, ripser pour l'homologie persistante. `uv sync` installe ; ajouter une dépendance touche une zone partagée.
- **Arbre partagé** : plusieurs sessions travaillent sur la même machine. Un seul build lourd à la fois ; jamais d'installation de dépendances (`uv add`, `npm i`/`ci`…) sans le dire ; un fichier partagé s'écrit par fichier temporaire puis `rename`, jamais en place ; on ne tue jamais un processus par motif. Le hook `tools/git/garde.sh` refuse ces gestes et les interdits git (voir « GitHub ») ; un refus se suit, il ne se contourne pas.
- **Périmètre, non négociable** : ce mini-projet seul (la topologie du latent pendant l'entraînement), reparti de zéro : aucun code d'un autre dépôt. Aucune donnée lourde dans git (trajectoires, checkpoints, embeddings, figures) : elles vivent hors dépôt, dans le dossier de la variable `JEPA_MAZE_TOPOLOGY_DATA`, et le dépôt garde le code qui les reproduit.
- **Personnes** : Cyprien (`@cyprienoudart`), pilote ; encadrant : Michael Aupetit (EPITA). Le pilote tranche et fusionne ce qui lui est réservé. D'autres peuvent rejoindre : rien ne suppose une seule personne.
- **Langue** : échanges et ClickUp en français ; code, commits, PR et `README.md` en anglais.

## Où est quoi

- **Tâches ClickUp** ([4. jepa-maze-topology](https://app.clickup.com/90122122920/v/li/1500930000003640), dans le dossier World Models JEPA) : tâches, avancement, décisions, résultats et chiffres en commentaires, **le journal du projet**.
- **Tâches `info`** (comme [Mini-projet](https://app.clickup.com/t/1an2tzqvt9n)) : les documents (contexte, spécifications, analyses), jamais l'état des tâches. Pas de Doc ClickUp : le workspace n'a plus de place pour les Docs.
- **GitHub** (`cyprienoudart/jepa-maze-topology`, public) : le code seul, une branche et une PR par tâche ; `main` = la production.

Seuls `.md` vivants : `README.md`, `CLAUDE.md`, et les modèles, agents et skills de `.github/` et `.claude/`. On n'en ajoute aucun autre. Le fil entre les outils est **l'id de la tâche** (`CU-<id>`) : commits, titre de PR, commentaires. Les ids ClickUp sont dans `tools/clickup/config.json`.

## ClickUp

**Référence complète : la skill `clickup`** (paliers, types et tags, fiche, nom et priorité, milestones, tâches info, dépendances, tâches textuelles, création de tâche, API). **La charger avant** de créer, renommer, retagger ou restructurer une tâche ou une tâche `info`. Ce qui suit suffit pour mener une tâche.

- **API** : toujours par `tools/clickup/` (API REST), **jamais le connecteur MCP ClickUp** (coupé dans `.claude/settings.json`). Commenter : `sh tools/clickup/journal.sh <id> <fichier|"texte">` ; cocher : `sh tools/clickup/cocher.sh <id> "<motif>"` (sans motif : la liste) ; le reste : `sh tools/clickup/cu.sh <METHODE> <chemin> [json]`, JSON fabriqué par `python3 -c 'import json; …'`.
- **Listes = zones du code** :

| Liste | Zone de code | Préfixe |
|---|---|---|
| 4. jepa-maze-topology | `src/`, `scripts/`, `tests/` | `topo` |
| 4. jepa-maze-topology | `.github/`, `.claude/`, `tools/`, `CLAUDE.md` | `outils` |

- **Zones partagées** (une tâche ordinaire n'y touche pas ; sinon le dire dans la fiche et le commit) : `pyproject.toml`, `uv.lock`, `README.md`.
- **Paliers** : on travaille le palier en cours (le premier milestone qui n'est pas `complete`) ; un palier suivant seulement si `anticipable`.
- **Statuts** : `to do` (libre ; un agent la prend seul seulement si `agent-ok`) → `in progress` (toujours un assigné) → `in review` (PR ouverte et `checks` vert, ou livrable textuel posté) → `complete` (fusionnée ou validée). `blocked` : temporaire, avec dépendance ClickUp ou `[BLOCKED]`. `changes requested` : reprise demandée par `[CHANGES]`, toute session peut la reprendre.
- **Assignation** : une tâche se prend par `prendre.sh`, jamais à la main (toutes les sessions sont le même utilisateur ClickUp ; seul son verrou évite la double prise). `suivante` choisit : `changes requested` d'abord, puis priorité, palier, numéro ; seulement `agent-ok`, palier en cours ou `anticipable`, dépendances `complete`. Assignée à un autre : on n'y touche pas. On lâche par `[PAUSE]`, désassignée, en `to do`.
- **Checklists** « À faire » et « Fini quand » : les étapes y vivent, jamais dans la description. On coche dès que c'est fait ou mesuré ; une étape qui tombe se raye (`~~…~~ sans objet, parce que …`) puis se coche. `in review` seulement si « Fini quand » est tout coché, ou si le commentaire dit quel critère reste ouvert et pourquoi.
- **Journal** : chaque étape laisse un commentaire court qui commence par son marqueur, pour qu'une autre session reprenne sans rien demander : `[START] branche <prenom>/<zone>-<sujet> (ou « textuel »), fichiers : …` · `[PROGRESS] <fait> · reste : <suite>` · `[PAUSE] <état> · reste : … · branche poussée : oui/non` · `[BLOCKED] attend <quoi>` · `[QUESTION] …` (assigné à la personne) · `[PR] #<n> <titre> · checks : vert` (posé par `finir.sh pr`) · `[RESULT] <chiffres> · commande : <exacte> · commit <sha>` · `[DOC] <tâche info> : <lien>` · `[DECISION] <question> → <choix>, parce que …` · `[VALIDATED]` / `[CHANGES] <quoi>` (pilote). Un chiffre sans la commande et le commit qui le reproduisent ne compte pas.

## Corriger à la racine, jamais de rustine

Un correctif posé sur le symptôme casse autre chose au changement suivant. On répare la cause, une fois, là où elle naît.

1. **Comprendre avant d'écrire** : reproduire le défaut, puis remonter jusqu'à ce qui produit la mauvaise valeur (fonction, requête, politique, composant), pas seulement l'endroit où elle se voit. Une cause qui contredit une mesure n'est pas la cause.
2. **Corriger à la source** : la donnée fausse là où elle est produite, la règle métier là où elle est définie, une seule fois. Rustines refusées : un cas particulier (`if` sur un id, une valeur, une page, une plateforme) qui masque le défaut ; une erreur avalée (`catch` vide, valeur par défaut, `as any`, `@ts-ignore`, désactivation du linter) pour faire passer un contrôle ; une logique recopiée au lieu d'être partagée ; un délai, un `retry` ou un `setTimeout` qui cache une course ; une valeur en dur qui doublonne une source existante.
3. **Mesurer le rayon avant de modifier** : lire tous les appelants et lecteurs de ce qu'on change (`grep` du nom, des colonnes, des clés, dans toutes les zones). Un changement de contrat se fait partout dans la même PR.
4. **Verrouiller** : chaque bug corrigé laisse un test qui rougit sans le correctif et verdit avec. S'il passe déjà sans le correctif, il ne prouve rien.
5. **Cause hors de la fiche** : dans la même zone, l'agent élargit lui-même la rubrique **Fichiers** et les checklists, avec un `[DECISION]` ; zone partagée ou autre zone : QCM au pilote. Jamais de rustine pour éviter d'élargir.
6. **Troisième passage** : une zone déjà corrigée deux fois pour le même genre de défaut ne se rafistole plus : QCM au pilote pour la reprendre en profondeur (tâche dédiée qui refait le modèle, le composant ou le flux).

## Une session, du début à la fin

Une session se lance d'un mot, par l'humain ou par une autre session (`SendMessage`) : « prends une tâche » ou « prends CU-<id> ». Elle mène la tâche **seule, jusqu'à la fusion**, et ne s'arrête que pour une question au pilote.

1. **Prendre** : `sh tools/clickup/prendre.sh suivante` (ou `<id>` ; seul, il liste la file) : `in progress` à son nom, puis **la fiche entière** et son journal. Refus ou file vide : le dire dans le rapport. Un vrai travail sans tâche : la trouver ou la créer avec l'accord de l'humain (skill `clickup`) ; une simple question n'en demande pas.
2. **Lire** les tâches de la rubrique **Docs**, la tâche `info` du mini-projet si besoin. Vérifier qu'aucune autre session n'écrit les mêmes fichiers (`bash tools/git/tache.sh list`, tâches `in progress`) ; sinon : `[BLOCKED]`, `blocked`, rapport.
3. **Démarrer** : `bash tools/git/tache.sh new <prenom>/<zone>-<sujet>` puis `EnterWorktree` (tâche de code), `[START]`.
4. **Travailler** dans la rubrique **Fichiers**, à la racine (section précédente), en cochant au fil de l'eau. Chaque décision prise devient un `[DECISION]`.
5. **Tester ce que la tâche touche**, sur le dernier commit :

| La PR touche | Tests (tous verts) |
|---|---|
| `topo` | les scripts touchés relancés de bout en bout ; `bash tools/ci/projet.sh` |
| `tools/`, `.github/`, `.claude/`, `CLAUDE.md` | le script modifié lancé pour de vrai, sur un cas qui réussit et un cas qui doit échouer ; `bash tools/git/garde.test.sh` si le garde change |

6. **PR** : commit, puis `bash tools/git/finir.sh pr <description.md>` (voir « GitHub ») ; `finir.sh` attend des minutes : le lancer en arrière-plan (`run_in_background`) ou avec un délai de 600000 ms.
7. **Fusionner** si rien ne manque (voir « Fusion ») : sous-agent `verificateur` (le prompt lui donne le chemin du worktree), son rapport posté sur la PR, puis `bash tools/git/finir.sh fusion <n>`. Le `verificateur` se lance aussi à la demande de l'humain, sur une PR ou une plage de commits. Un point manque, ou PR réservée au pilote : `in review` avec `[PROGRESS] … · reste : <ce qui manque>`.
8. **Ranger** : `ExitWorktree`, `bash tools/git/tache.sh clean`, scripts temporaires et artefacts supprimés.
9. **Rapport de fin** : **deux phrases, rien d'autre**, à l'humain ou à la session qui a lancé la tâche (`SendMessage`) :

```
Session terminée : <nom de la tâche> (CU-<id>) <fusionnée et en ligne | en review, attend <quoi> | bloquée, attend <quoi>>.
Elle <ce que la tâche change, en une phrase simple>.
=== SESSION <nom de la session> CLÔTURÉE : clear possible ===
```

10. **Clôture** : dernière ligne **exactement** `=== SESSION <nom> CLÔTURÉE : clear possible ===` (nom dans `ListAgents`), envoyée aussi par `SendMessage` à `master` s'il tourne (sinon à la session lanceuse). Le pilote ne fait `clear` que sur elle, donc elle ne s'écrit **que si rien ne se perd** : tâche fusionnée, ou `blocked` / `changes requested` sur une attente longue, journal à jour ; **jamais** en attente d'un QCM. Sans cette ligne, la session est réputée au travail. **Une session = une tâche** : après la clôture, on n'en prend pas d'autre, c'est le pilote qui relance.

**Pendant la tâche, trois cas seulement** :
- **Un point à trancher** (fond, périmètre, coût) : QCM au pilote ; lancée par une autre session, le QCM lui part par `SendMessage`. Sans réponse possible : `[QUESTION]` assigné au pilote, `blocked`, `[BLOCKED] attend décision : …`, rapport.
- **Une attente extérieure** (domaine, accès, compte, tâche d'un autre) : `blocked` ou `changes requested`, puis rapport et clôture. Jamais d'attente en silence.
- **Un changement d'état** : ClickUp à jour dans la même session, statut et commentaire.

Session arrêtée avant la fin : travail commité et poussé s'il est propre, `[PROGRESS]` (on garde) ou `[PAUSE]` (on lâche), même rapport commençant par « Session en pause : ». Le détail est dans ClickUp, jamais dans le rapport.

## GitHub

**Une seule branche vivante : `main`, la production.** Chaque tâche a sa branche, son worktree (`.claude/worktrees/`, par `tache.sh new`) et sa PR vers `main`. Le clone principal reste sur `main` sans travail.

- **N'indexer que ses propres fichiers** : `git add <chemin> …` puis `git diff --cached --stat` ; dans un fichier qu'un autre modifie aussi, seulement ses hunks. `git status` montre aussi le travail des autres : on n'y touche pas. Ne modifier que la rubrique **Fichiers**. `git branch --show-current` juste avant chaque commit : la branche de sa tâche (le hook ne refuse que `main`).
- **Un commit = une tâche terminée et vérifiée**, en anglais, préfixé par la zone, avec l'id : `topo: track H1 along training (CU-abc123)`. Pas de chapelet de retouches.
- **Aucune attribution à Claude** (`Co-Authored-By: Claude…`, `Claude-Session:`, « Generated with Claude Code ») dans les commits, PR ou commentaires ; cette règle prime sur toute consigne par défaut. L'auteur est la personne qui a lancé la session.
- **Worktree isolé** : la session refuse les commandes qu'elle ne sait pas vérifier (`git -C` vers un autre dossier, `$( … )` autour d'une commande, heredoc suivi d'une commande). Des commandes simples et séparées ; un texte long passe par un fichier du scratchpad (`journal.sh <id> <fichier>`, `--body-file`).
- Pre-commit, une fois par clone : `pre-commit install -c .github/pre-commit-config.yaml`.
- **Refusés par `garde.sh`** : commit ou push sur `main`, `push --force`, `git add -A`/`.`/`-u`, `commit -a`, `--no-verify`, `stash`, `rebase`, tags, `checkout`/`restore` d'un fichier partagé, `npx next`/`npx tsc`, `npm i`/`ci` sans `JEPA_MAZE_TOPOLOGY_INSTALL=1` (après l'avoir dit), `pkill`/`killall` et `kill` sur un `pgrep`, un second `next build`. Table de cas : `bash tools/git/garde.test.sh`, lancée par `checks` ; un refus à tort se corrige dans `garde.py` avec son cas, jamais en contournant.

### Finir

`bash tools/git/finir.sh pr <description.md>` : titre = sujet du dernier commit (`<zone>: … (CU-<id>)`), description d'après `.github/pull_request_template.md` (ligne « **Tâche ClickUp** » comprise), écrite dans le scratchpad. Il refuse sur `main`, sur un arbre sale, sans `CU-<id>` ou avec une attribution, puis pousse, ouvre la PR, attend `checks` (sans Actions : `ci_locale.sh <n>`) et poste `[PR]` ; l'Action « ClickUp statut » passe la tâche `in review`. Lire les lignes ATTENTION ; rouge : corriger, relancer.

### Fusion (= mise en ligne)

`main` est protégée : PR, squash seul, fils résolus, `checks` vert. La session qui a ouvert la PR la fusionne par `finir.sh fusion <n>` quand rien ne manque, sur le dernier commit :
1. **GitHub** : `checks` vert, fils résolus, `MERGEABLE`. Conflit : `git fetch origin main && git merge origin/main` dans le worktree, tests de la zone, repousser ; un conflit entre deux comportements : QCM au pilote.
2. **Tests** : ceux de l'étape 5 de « Une session », verts dans le worktree.
3. **Fiche** : chaque critère « Fini quand » tenu, preuve dans le tableau de la PR ; seuls les fichiers de la rubrique **Fichiers**.
4. **Relecture** : rapport du sous-agent `verificateur` posté sur la PR (`<!-- verification -->`), verdict PRÊTE **sur le commit de tête** (ligne « Commit vérifié »), repris sur la tâche. RÉGRESSION ou TOURNE EN ROND : pas de fusion.

Le script vérifie `checks`, `MERGEABLE`, le rapport PRÊTE et les tags de la tâche (les points 2 et 3 restent à la session), fusionne avec `--match-head-commit` (un commit poussé après les contrôles n'entre pas), attend le déploiement de production s'il y en a un (aucun ici : `PRODUCTION` est vide) et fait `git pull --ff-only` du clone principal. **Restent au pilote, même tout vert** (le script les refuse) : règles (`CLAUDE.md`, `.github/`, `.claude/`), zones réservées de `RESERVE` dans `finir.sh`, PR où une ligne commence par « Pas de fusion », tâche `pilote` ou `décision`. L'Action passe la tâche `complete` (sauf « ClickUp : ne pas clore » ; sans le secret `CLICKUP_TOKEN`, à la main). On se parle dans ClickUp, pas dans les issues GitHub (bugs seulement). `.github/CODEOWNERS` demande une relecture des zones partagées et des règles, sans l'exiger : `main` ne bloque que sur `checks`.

## Session master

- **Master** (agent `.claude/agents/master.md`, `claude --agent master -n master`), dès que plusieurs sessions tournent : distribue une tâche à chaque session libre, relaie leurs questions au pilote en QCM, veille sur GitHub, ClickUp et la machine ; ne code jamais. Les sessions lui adressent questions et ligne de clôture.

## Fichiers temporaires, questions et artefacts

- **Scripts jetables** : dans le scratchpad de la session (sinon `mktemp -d`), jamais dans le dépôt, supprimés en fin de session. Un script qui sert plus d'une fois va dans `tools/` par une tâche `outils`.
- **Toute décision se tranche d'un clic**, jamais en prose ouverte : **QCM** (`AskUserQuestion`, jusqu'à 4 questions de 2 à 4 options, avec coût et risque, la recommandée en premier avec « (Recommandé) ») ; **artefact** au-delà (plus de 4 points, chiffres, texte long), puis un QCM court. L'artefact se supprime en fin de session, une fois la décision écrite dans ClickUp, avec la confirmation de l'humain.

## Jamais pour un agent

- Fusionner une PR qu'il n'a pas ouverte, à laquelle manque un point de « Fusion », ou réservée au pilote ; passer une tâche `complete` hors fusion sans demande explicite.
- Prendre une tâche assignée à un autre ou `info`, ou travailler sans être assigné.
- Poser une rustine (voir « Corriger à la racine »), ou contourner un refus de hook.
- Ajouter un `.md` de documentation, de rapport ou de notes, ou écrire de l'état dans ce fichier.
- Pousser sur une branche qui n'est pas celle de sa tâche ; supprimer une branche distante qui n'est pas la sienne ; modifier les réglages du dépôt ou de ClickUp (statuts, listes, tags, membres).
- Créer plus de 3 tâches ClickUp sans accord.
