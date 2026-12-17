#!/usr/bin/env bash
set -u

: "${CLOUDFLARE_API_TOKEN:?missing token}"
: "${CLOUDFLARE_ACCOUNT_ID:?missing account id}"

base="https://api.cloudflare.com/client/v4"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

get() {
  label="$1"
  path="$2"
  out="$tmp/$label.json"
  code=$(curl -sS -m 30 -o "$out" -w '%{http_code}' \
    -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" \
    "$base$path" || echo "000")
  echo "=== GET $path -> HTTP $code ==="
  head -c 6000 "$out" || true
  echo
}

echo "=== token verify ==="
code=$(curl -sS -m 30 -o "$tmp/verify.json" -w '%{http_code}' \
  -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" "$base/user/tokens/verify" || echo "000")
echo "HTTP $code"
python3 - "$tmp/verify.json" "$tmp/token-id" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    r = d.get('result') or {}
    print(json.dumps({'success': d.get('success'), 'status': r.get('status'), 'id': r.get('id'), 'expires_on': r.get('expires_on'), 'errors': d.get('errors')}))
    open(sys.argv[2], 'w').write(str(r.get('id') or ''))
except Exception as e:
    print('parse error', e)
    print(open(sys.argv[1]).read()[:1000])
PY

echo "=== accounts ==="
get accounts "/accounts"
echo "=== memberships ==="
get memberships "/memberships"
echo "=== permission groups (filtered) ==="
code=$(curl -sS -m 30 -o "$tmp/perms.json" -w '%{http_code}' \
  -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" \
  "$base/user/tokens/permission_groups" || echo "000")
echo "HTTP $code"
python3 - "$tmp/perms.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print('success=', d.get('success'), 'errors=', d.get('errors'))
    for g in d.get('result') or []:
        name = (g.get('name') or '')
        if any(k in name.lower() for k in ('connectivity', 'vpc', 'workers', 'tunnel', 'account settings')):
            print(json.dumps({k: g.get(k) for k in ('id', 'name', 'description', 'scopes')}))
except Exception as e:
    print('parse error', e)
    print(open(sys.argv[1]).read()[:1000])
PY
get connectivity_services "/accounts/$CLOUDFLARE_ACCOUNT_ID/connectivity/directory/services?per_page=1000"
get connectivity_services_http "/accounts/$CLOUDFLARE_ACCOUNT_ID/connectivity/directory/services?type=http&per_page=1000"
get legacy_workers_vpc_services "/accounts/$CLOUDFLARE_ACCOUNT_ID/workers/vpc/services"

echo "=== workers scripts (names only) ==="
code=$(curl -sS -m 30 -o "$tmp/scripts.json" -w '%{http_code}' \
  -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" \
  "$base/accounts/$CLOUDFLARE_ACCOUNT_ID/workers/scripts" || echo "000")
echo "HTTP $code"
python3 - "$tmp/scripts.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    res = d.get('result') or []
    print('success=', d.get('success'), 'count=', len(res), 'errors=', d.get('errors'))
    for s in res:
        if isinstance(s, dict):
            print('name:', s.get('id') or s.get('name'))
except Exception as e:
    print('parse error', e)
    print(open(sys.argv[1]).read()[:1000])
PY

echo "=== account tokens list (if permitted, policies only) ==="
code=$(curl -sS -m 30 -o "$tmp/tokens.json" -w '%{http_code}' \
  -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" \
  "$base/accounts/$CLOUDFLARE_ACCOUNT_ID/tokens" || echo "000")
echo "HTTP $code"
python3 - "$tmp/tokens.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print('success=', d.get('success'), 'errors=', d.get('errors'))
    for t in d.get('result') or []:
        if isinstance(t, dict):
            print(json.dumps({
                'id': t.get('id'),
                'name': t.get('name'),
                'status': t.get('status'),
                'policies': [
                    {'effect': p.get('effect'), 'resources': p.get('resources'),
                     'permission_groups': [g.get('name') for g in p.get('permission_groups') or []]}
                    for p in t.get('policies') or []
                ]
            }))
except Exception as e:
    print('parse error', e)
    print(open(sys.argv[1]).read()[:1000])
PY

tid=$(cat "$tmp/token-id" 2>/dev/null || true)
if [ -n "$tid" ]; then
  get token_details "/accounts/$CLOUDFLARE_ACCOUNT_ID/tokens/$tid"
  get user_token_details "/user/tokens/$tid"
fi

echo "=== tunnels (ids and names only) ==="
code=$(curl -sS -m 30 -o "$tmp/tunnels.json" -w '%{http_code}' \
  -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" \
  "$base/accounts/$CLOUDFLARE_ACCOUNT_ID/cfd_tunnel?is_deleted=false" || echo "000")
echo "HTTP $code"
python3 - "$tmp/tunnels.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print('success=', d.get('success'), 'errors=', d.get('errors'))
    for t in d.get('result') or []:
        if isinstance(t, dict):
            print({k: t.get(k) for k in ('id', 'name', 'status', 'deleted_at', 'remote_config', 'config_src')})
except Exception as e:
    print('parse error', e)
    print(open(sys.argv[1]).read()[:1000])
PY

print_log() {
  python3 - "$1" <<'PY'
import os, sys
text = open(sys.argv[1], errors='replace').read()
token = os.environ.get('CLOUDFLARE_API_TOKEN') or ''
if token:
    text = text.replace(token, '[REDACTED]')
print(text[-6000:])
PY
}

run_vpc_deploy_probe() {
  label="$1"
  cfg="$2"
  log="$tmp/$label.log"
  echo "=== wrangler deploy probe ($label) ==="
  npx --yes wrangler@4 deploy --config "$cfg" > "$log" 2>&1
  rc=$?
  echo "exit=$rc"
  print_log "$log"
}

cat > .probe-vpc-service.jsonc <<'JSON'
{
  "name": "blog-zh-ai-vpc-probe",
  "main": "worker/index.ts",
  "compatibility_date": "2026-12-16",
  "vars": { "AI_MOCK": "1" },
  "vpc_services": [
    {
      "binding": "AI_UPSTREAM",
      "service_id": "00000000-0000-4000-8000-000000000000",
      "remote": true
    }
  ]
}
JSON

cat > .probe-vpc-network.jsonc <<'JSON'
{
  "name": "blog-zh-ai-vpc-probe",
  "main": "worker/index.ts",
  "compatibility_date": "2026-12-16",
  "vars": { "AI_MOCK": "1" },
  "vpc_networks": [
    {
      "binding": "AI_UPSTREAM",
      "tunnel_id": "00000000-0000-4000-8000-000000000000",
      "remote": true
    }
  ]
}
JSON

run_vpc_deploy_probe "vpc-service-binding" ".probe-vpc-service.jsonc"
run_vpc_deploy_probe "vpc-network-binding" ".probe-vpc-network.jsonc"

echo "=== cleanup probe worker ==="
code=$(curl -sS -m 30 -o "$tmp/delete.json" -w '%{http_code}' -X DELETE \
  -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" \
  "$base/accounts/$CLOUDFLARE_ACCOUNT_ID/workers/scripts/blog-zh-ai-vpc-probe" || echo "000")
echo "DELETE workers/scripts/blog-zh-ai-vpc-probe -> HTTP $code"
head -c 500 "$tmp/delete.json" || true
echo

rm -f .probe-vpc-service.jsonc .probe-vpc-network.jsonc
