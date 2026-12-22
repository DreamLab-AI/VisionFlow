#!/usr/bin/env bash
# adr-checker-pin.test.sh — the estate's canonical ADR checker, as VisionFlow
# publishes it, must stay byte-identical to the pin its consumers verify, and
# must still work.
#
# ontomark, visionGraph, knowledgeGraph and ontomark-obsidian fetch
# scripts/adr-index-gen.js by commit and refuse it unless its sha256 matches the
# value they pin (docs/architecture/adr-status-contract.md § Canonical checker).
# An edit to the file here would silently fork the estate's checker, so this
# suite fails on any byte change until the recorded pin is moved in the same
# reviewed commit. It then drives the checker through a passing ledger, a stale
# index and a malformed record, so a pinned-but-broken file cannot pass.
#
#   bash tests/gates/adr-checker-pin.test.sh

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CHECKER="$ROOT/scripts/adr-index-gen.js"
CONTRACT="$ROOT/docs/architecture/adr-status-contract.md"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
pass=0
fail=0
ok() { echo "  ok   $1"; pass=$((pass + 1)); }
no() { echo "  FAIL $1"; fail=$((fail + 1)); }

pinned="$(sed -n 's/^ADR_CHECKER_SHA256="\([0-9a-f]\{64\}\)"$/\1/p' "$CONTRACT" | head -n 1)"
actual="$(sha256sum "$CHECKER" | cut -d' ' -f1)"
if [ -n "$pinned" ] && [ "$pinned" = "$actual" ]; then
  ok "scripts/adr-index-gen.js matches the sha256 consumers pin ($actual)"
else
  no "scripts/adr-index-gen.js is $actual, but the contract pins '${pinned:-nothing}'"
fi
if [ -f "$CHECKER.license" ] && grep -q '^SPDX-License-Identifier: AGPL-3.0-only$' "$CHECKER.license"; then
  ok "the checker's licence is stated beside it"
else
  no "scripts/adr-index-gen.js.license must state SPDX-License-Identifier: AGPL-3.0-only"
fi

# Run it as consumers do: downloaded to a directory of its own. (Inside this
# repository package.json declares "type": "module", so Node would load the
# CommonJS file as ESM; consumers never run it from here.)
mkdir -p "$TMP/bin"
cp "$CHECKER" "$TMP/bin/adr-index-gen.js"
RUN="$TMP/bin/adr-index-gen.js"
ledger="$TMP/docs/adr"
mkdir -p "$ledger"
printf '{ "repo": "fixture", "regenerate": "bash scripts/adr-ledger.sh write" }\n' >"$ledger/.ledger.json"
cat >"$ledger/ADR-0001-fixture.md" <<'EOF'
---
id: ADR-0001
title: Fixture decision
date: 2026-12-20
decision_status: accepted
implementation_status: complete
activation_status: live
supersedes: []
superseded_by: []
verified_commit: 0000000000000000000000000000000000000000
owner: fixture
review_trigger: never
repo: fixture
---
# ADR-0001 Fixture decision
EOF
(cd "$TMP" && node "$RUN" docs/adr >/dev/null 2>&1)
if (cd "$TMP" && node "$RUN" docs/adr --check-index >/dev/null 2>&1); then
  ok "a valid ledger with a freshly written index passes --check-index"
else
  no "a valid ledger with a freshly written index passes --check-index"
fi
printf '\nhand edit\n' >>"$ledger/README.md"
out="$(cd "$TMP" && node "$RUN" docs/adr --check-index 2>&1)"
if [ $? -eq 1 ] && grep -q 'is STALE' <<<"$out"; then ok "a stale index is refused"; else no "a stale index is refused"; fi
sed -i 's/^repo: fixture$/repo: elsewhere/' "$ledger/ADR-0001-fixture.md"
out="$(cd "$TMP" && node "$RUN" docs/adr --check 2>&1)"
if [ $? -eq 1 ] && grep -q "'repo' = 'elsewhere' not in {fixture}" <<<"$out"; then
  ok "a record outside the ledger's repo is refused"
else
  no "a record outside the ledger's repo is refused"
fi

echo "adr-checker pin: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
