#!/usr/bin/env bash
# open-work.test.sh — the open-work register gate must be able to fail.
#
# The register (docs/open-work/register.jsonl) is the one record of open work
# across the estate, and its views are generated. This suite checks the live
# register passes, then drives deliberate defects through the gate and asserts
# each turns it red: a reused id, an undefined seam, a state with no date, a
# view that no longer matches the register, a retired component or seam party
# that is not a component, an empty register, and a verified.commit that is not a sha (those cases
# build a synthetic one-row register, so no real row's commit field matters). It
# also asserts what must stay green: a row with valid commit shas, an item on the
# retired component, and a live item long past its check (listed as due a re-check, never a failure).
#
#   bash tests/gates/open-work.test.sh

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MANIFEST="$ROOT/scripts/open-work/Cargo.toml"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
pass=0
fail=0

# --locked keeps the lockfile authoritative; there is no --offline, so a cold
# cargo cache fetches the pinned crates instead of failing. The binary is found
# where cargo put it (CARGO_TARGET_DIR, a configured target-dir, or the crate's
# own target/), never at a hard-coded path.
cargo build --quiet --locked --manifest-path "$MANIFEST" || { echo "FAIL: open-work does not build"; exit 1; }
TARGET_DIR="$(cargo metadata --locked --format-version 1 --no-deps --manifest-path "$MANIFEST" | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')"
BIN="$TARGET_DIR/debug/open-work"
[ -x "$BIN" ] || { echo "FAIL: open-work binary not found at '$BIN' (cargo metadata target_directory)"; exit 1; }

ok() { echo "  ok   $1"; pass=$((pass + 1)); }
no() { echo "  FAIL $1"; fail=$((fail + 1)); }

expect_green() {
  if "$BIN" "$2" --check >/dev/null 2>&1; then ok "$1"; else no "$1"; fi
}
expect_red() {
  local out
  if out="$("$BIN" "$2" --check 2>&1)"; then no "$1 (gate stayed green)"; return; fi
  if grep -q "$3" <<<"$out"; then ok "$1"; else no "$1 (red, but not for: $3)"; fi
}
fresh() {
  rm -rf "$TMP/case"
  cp -r "$ROOT/docs/open-work" "$TMP/case"
}

expect_green "the committed register and its views are in step" "$ROOT/docs/open-work"

fresh
head -n 1 "$TMP/case/register.jsonl" >>"$TMP/case/register.jsonl"
expect_red "a reused id is refused" "$TMP/case" "already an id or alias"

fresh
sed -i '1s/"seam": *"[^"]*"/"seam": "not-a-seam"/' "$TMP/case/register.jsonl"
expect_red "an undefined seam is refused" "$TMP/case" "is not defined in seams.json"

fresh
sed -i '1s/"date": *"[0-9-]*"/"date": ""/' "$TMP/case/register.jsonl"
expect_red "a state with no date is refused" "$TMP/case" "is not YYYY-MM-DD"

fresh
# A closed item's title appears in no view, so change the first item that is
# still open: line 1 stops being one as soon as its item is fixed.
live_line="$(grep -n -m1 '"status": *"open"' "$TMP/case/register.jsonl" | cut -d: -f1)"
sed -i "${live_line}s/\"title\": *\"/\"title\": \"changed /" "$TMP/case/register.jsonl"
expect_red "a view that no longer matches the register is refused" "$TMP/case" "is stale"

fresh
sed -i 's/"retired": \[/"retired": ["not-a-component", /' "$TMP/case/seams.json"
expect_red "a retired component that is not a component is refused" "$TMP/case" "retired component \`not-a-component\`"

fresh
sed -i '0,/"between": \[/s//"between": ["not-a-component", /' "$TMP/case/seams.json"
expect_red "a seam between an undefined component is refused" "$TMP/case" "names component \`not-a-component\`"

fresh
# An empty register is not a clean one. Every view regenerated
# from nothing agrees with nothing, so without this the gate passed.
printf '\n\n' >"$TMP/case/register.jsonl"
"$BIN" "$TMP/case" >/dev/null 2>&1
expect_red "an empty register is refused" "$TMP/case" "holds no items"

# verified.commit cases build their own one-row register in a temp directory, so
# they do not depend on which row happens to be first in the real register. The row is
# valid in every other respect; only the commit value differs.
synthetic() {
  rm -rf "$TMP/case"
  mkdir -p "$TMP/case"
  cp "$ROOT/docs/open-work/seams.json" "$TMP/case/seams.json"
  printf '%s\n' '{"id": "SYNTH-1", "title": "Synthetic row for the gate test", "kind": "todo", "components": ["visionclaw", "stratum"], "seam": "decision-attribution", "blocker": "engineering", "status": "open", "severity": "low", "verified": {"date": "2026-12-21", "by": "open-work.test.sh", "method": "constructed by the test", "commit": '"$1"'}, "evidence": "constructed by the test", "related": [], "seam_reason": "constructed by the test", "aliases": [], "fix_branch": "", "sources": []}' >"$TMP/case/register.jsonl"
}

synthetic '{"visionclaw": "main"}'
expect_red "a verified.commit that is not a sha is refused" "$TMP/case" "is not a commit sha"

synthetic '{"visionclaw": "abc12"}'
expect_red "a verified.commit that is too short is refused" "$TMP/case" "is not a commit sha"

synthetic '{"not-a-component": "0123abc"}'
expect_red "a verified.commit naming a non-component is refused" "$TMP/case" "is not a component in seams.json"

synthetic '{"visionclaw": "0123abc", "stratum": "0123456789abcdef0123456789abcdef01234567"}'
"$BIN" "$TMP/case" >/dev/null 2>&1
expect_green "a verified.commit with valid shas passes" "$TMP/case"

fresh
# An item naming the retired component stays valid; the views label it.
retired_line="$(grep -n -m1 '"components": *\["agentbox"\]' "$TMP/case/register.jsonl" | cut -d: -f1)"
if [ -n "$retired_line" ] && "$BIN" "$TMP/case" --check >/dev/null 2>&1 && grep -q 'agentbox (retired)' "$TMP/case/README.md"; then
  ok "an item on a retired component stays valid and is labelled retired"
else
  no "an item on a retired component stays valid and is labelled retired"
fi

fresh
# A live item whose check is long past is listed as due a re-check, and the
# gate stays green once the views are regenerated: staleness is reported, never fatal.
live_line="$(grep -n -m1 '"status": *"open"' "$TMP/case/register.jsonl" | cut -d: -f1)"
live_id="$(sed -n "${live_line}p" "$TMP/case/register.jsonl" | sed 's/^{"id": *"\([^"]*\)".*/\1/')"
sed -i "${live_line}s/\"date\": *\"[0-9-]*\"/\"date\": \"2020-01-01\"/" "$TMP/case/register.jsonl"
"$BIN" "$TMP/case" >/dev/null 2>&1
expect_green "an item due a re-check does not fail the gate" "$TMP/case"
if awk '/^## Due a re-check/{on=1; next} /^## /{on=0} on' "$TMP/case/README.md" | grep -qF "| $live_id"; then
  ok "an item checked long ago is listed as due a re-check"
else
  no "an item checked long ago is listed as due a re-check"
fi

echo "open-work gate: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
