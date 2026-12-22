#!/usr/bin/env bash
# absent-input.test.sh — a gate given nothing must not pass.
#
# The 21 December sweep (docs/engineering/gates.md) ran every gate against an
# empty input, a missing directory and an unreadable file. These passed
# silently, and each case here is one of them, now refused:
#
#   dream-link-check.sh     no website/dist (exit 0 "NO-DIST"), an empty dist
#                           ("LINK-INTEGRITY-OK" with nothing checked), an
#                           unreadable page (its refs never read)
#   harness-audit.sh        an unreadable template (100% on the rest)
#   adr-index-gen.cjs       an empty ADR tree ("ok: 0 ADR(s) valid")
#   diagram-index-gen.cjs   an empty diagrams tree ("rendered 0/0")
#   estate-doc-audit.py     no estate checkout but VisionFlow (a census of one)
#   check-fixture-drift.sh  an empty canonical directory crashed on an unbound
#                           variable; it now refuses with its usage exit
#
# Unreadable-file cases are skipped, and say so, when the suite runs as root
# (chmod cannot make a file unreadable to root).
#
#   bash tests/gates/absent-input.test.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'chmod -R u+rwX "$TMP" 2>/dev/null; rm -rf "$TMP"' EXIT
fails=0
expect() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1 (exit $2, want $3)"; fails=$((fails+1)); fi; }
has() { if grep -q -- "$2" "$TMP/out"; then echo "ok   $1"; else echo "FAIL $1 (no '$2' in output)"; sed 's/^/     | /' "$TMP/out" | tail -5; fails=$((fails+1)); fi; }
unreadable_possible() { local f="$TMP/probe"; : >"$f"; chmod 000 "$f"; if [ -r "$f" ]; then chmod 600 "$f"; return 1; fi; chmod 600 "$f"; return 0; }

# ── the link check, run from a copy so its ../website/dist is ours ──────────
site() { rm -rf "$TMP/site"; mkdir -p "$TMP/site/scripts"; cp "$ROOT/scripts/dream-link-check.sh" "$TMP/site/scripts/"; }
link() { bash "$TMP/site/scripts/dream-link-check.sh" >"$TMP/out" 2>&1; echo $?; }
site
expect "link check: no built site fails" "$(link)" 1
has "link check: and says so" "LINK-INTEGRITY-FAIL"
site; mkdir -p "$TMP/site/website/dist"
expect "link check: a site with no page fails" "$(link)" 1
has "link check: and says nothing was checked" "NO-PAGES"
site; mkdir -p "$TMP/site/website/dist"; printf '<a href="b.html">b</a>\n' >"$TMP/site/website/dist/index.html"; printf 'b\n' >"$TMP/site/website/dist/b.html"
expect "link check: a good page passes (control)" "$(link)" 0
if unreadable_possible; then
  chmod 000 "$TMP/site/website/dist/index.html"
  expect "link check: an unreadable page fails" "$(link)" 1
  has "link check: and names it" "UNREADABLE: ./index.html"
else
  echo "skip link check: unreadable page (running as root)"
fi

# ── the harness audit ──────────────────────────────────────────────────────
mkdir -p "$TMP/tpl"; cp "$ROOT"/docs/engineering/templates/*.json "$TMP/tpl/"
TEMPLATE_DIR="$TMP/tpl" bash "$ROOT/scripts/harness-audit.sh" --target 50 >"$TMP/out" 2>&1; expect "harness audit: the real templates pass (control)" $? 0
printf '{ not json' >"$TMP/tpl/zz-broken.json"
TEMPLATE_DIR="$TMP/tpl" bash "$ROOT/scripts/harness-audit.sh" --target 50 >"$TMP/out" 2>&1; expect "harness audit: a template that is not JSON fails" $? 1
rm "$TMP/tpl/zz-broken.json"
if unreadable_possible; then
  chmod 000 "$(ls "$TMP"/tpl/*.json | head -1)"
  TEMPLATE_DIR="$TMP/tpl" bash "$ROOT/scripts/harness-audit.sh" --target 50 >"$TMP/out" 2>&1; expect "harness audit: an unreadable template fails" $? 1
  has "harness audit: and names it" "template is not readable"
else
  echo "skip harness audit: unreadable template (running as root)"
fi

# ── the ADR index and the diagram index ────────────────────────────────────
mkdir -p "$TMP/adr"
node "$ROOT/scripts/adr-index-gen.cjs" "$TMP/adr" --check >"$TMP/out" 2>&1; expect "adr index: an empty ADR tree fails" $? 1
has "adr index: and says the ledger is empty" "no ADR records found"
mkdir -p "$TMP/diagrams"
node "$ROOT/scripts/diagram-index-gen.cjs" "$TMP/diagrams" --check --no-source-paths --render >"$TMP/out" 2>&1; expect "diagram index: an empty tree fails, render gate included" $? 1
has "diagram index: and says the tree is empty" "no topic files under"
node "$ROOT/scripts/diagram-index-gen.cjs" "$ROOT/docs/diagrams" --check --no-source-paths --only no-such-topic-zz >"$TMP/out" 2>&1; expect "diagram index: --only matching nothing fails" $? 1

# ── the estate census ──────────────────────────────────────────────────────
mkdir -p "$TMP/ws"
python3 -I "$ROOT/scripts/estate-doc-audit.py" --workspace "$TMP/ws" --output "$TMP/census" >"$TMP/out" 2>&1; expect "estate census: no checkout but VisionFlow fails" $? 1
has "estate census: and names each absent repository" "ABSENT loom: not found under"
grep -q 'Declared repositories not found, so not censused: .*`loom`' "$TMP/census/estate-inventory.md"; expect "estate census: the page lists what was not censused" $? 0

# ── the fixture drift check ────────────────────────────────────────────────
mkdir -p "$TMP/canonical" "$TMP/consumer/tests/fixtures"
bash "$ROOT/scripts/check-fixture-drift.sh" --canonical "$TMP/canonical" "$TMP/consumer" >"$TMP/out" 2>&1; expect "fixture drift: an empty canonical directory is refused (usage exit)" $? 2
has "fixture drift: with a reason, not a crash" "No JSON fixture files found"

[ "$fails" -eq 0 ] && echo "ABSENT-INPUT-TEST-OK"
exit "$fails"
