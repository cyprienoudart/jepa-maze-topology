<!-- Titre (anglais) : <zone>: résumé (CU-<id>) — zone : topo, outils. Le titre est le sujet du dernier commit (finir.sh pr). -->

**Tâche ClickUp** : CU-<id> · **Zone** : topo / outils · **Palier** : palier-<n>
<!-- Si cette PR ne clôt pas sa tâche (livrable partiel), écrire ici : « ClickUp : ne pas clore ». -->
<!-- Le pilote garde la fusion pour lui : une ligne qui commence par « Pas de fusion ». -->

## Ce que la PR change
-

## Critères « Fini quand » de la fiche
<!-- Recopier chaque critère de la checklist « Fini quand » et dire où est la preuve. Le verificateur les reprend un par un. -->
| Critère | Tenu ? | Preuve (chemin, commande, sortie) |
|---|---|---|
|  |  |  |

## Vérifications
- [ ] `checks` vert (GitHub Actions ou `bash tools/ci/ci_locale.sh <n°>`) ; les lignes ATTENTION sont lues
- [ ] Fichiers touchés = rubrique **Fichiers** de la fiche ; aucune zone partagée, ou c'est dit ici
- [ ] Tests de la zone touchée lancés et verts sur le dernier commit (CLAUDE.md, « Une session », étape 5) : `bash tools/ci/projet.sh` et les scripts touchés
- [ ] Bug corrigé : un test rougit sans le correctif et verdit avec (ou « sans objet »)
- [ ] Chiffres et mesures postés en commentaire `[RESULT]` sur la tâche ClickUp, avec commande et commit
- [ ] Aucune clé, aucun chemin `/Users/…`, aucun `.md` de documentation ou de notes ajouté, aucune attribution à Claude
- [ ] Rapport du `verificateur` posté (`<!-- verification -->`), verdict PRÊTE sur le commit de tête : la session fusionne par `bash tools/git/finir.sh fusion <n>`, sinon la PR attend le pilote (CLAUDE.md, « Fusion »)
