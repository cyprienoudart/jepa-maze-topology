#!/bin/sh
# Appel à l'API REST ClickUp : sh tools/clickup/cu.sh METHOD /path [json]
#   /path en v2 par défaut (tâches, commentaires, listes) ; /v3/... pour l'API v3 (Docs et leurs pages).
# Token : la variable CLICKUP_TOKEN (réglée une fois pour toutes dans ~/.claude/settings.json, clé env),
# sinon tools/clickup/.env, sinon le .env de la racine du dépôt (CLICKUP_TOKEN=pk_…, ignorés par git).
# Quota : 100 requêtes/minute.
TOKEN=$(sed -n 's/^CLICKUP_TOKEN=//p' "$(dirname "$0")/.env" 2>/dev/null)
TOKEN=${TOKEN:-$CLICKUP_TOKEN}
[ -n "$TOKEN" ] || TOKEN=$(sed -n 's/^CLICKUP_TOKEN=//p' "$(dirname "$0")/../../.env" 2>/dev/null)
[ -n "$TOKEN" ] || { echo "CLICKUP_TOKEN absent (ni variable d'environnement, ni $(dirname "$0")/.env)" >&2; exit 1; }
case "$2" in /v3/*) URL="https://api.clickup.com/api$2" ;; *) URL="https://api.clickup.com/api/v2$2" ;; esac
curl -s -X "$1" "$URL" -H "Authorization: $TOKEN" -H "Content-Type: application/json" ${3:+-d "$3"}
