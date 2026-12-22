#!/usr/bin/env bash
# drift-counter.test.sh — regression tests for scripts/drift-counter/drift-counter.mjs
#
# The counter's whole value is that an intentional mismatch turns the build red.
# Until 2026-09-05 nothing proved it still could: two policed sites pointed at a
# path that had been archived, so they reported `file-missing` on every run — a
# hole in the gate that looked like coverage — and the sibling count source was
# unpinned, so the same canon commit could pass or fail depending on which
# agentbox HEAD the runner happened to fetch.
#
# These tests drive the counter with a synthetic allowlist (DRIFT_ALLOWLIST) and
# a settable truth (DRIFT_VISIONCLAW_CLASS_COUNT), so they assert the mechanism
# rather than today's figures.
#
# Agentbox, the source of two axes, was retired and made private in December
# 2026. Its counts at the pinned revision are recorded in allowlist.json, so
# the gate (and section 7 here) needs no sibling checkout; sections 6 and 7b
# prove a supplied checkout must agree with that record.
#
#   bash tests/gates/drift-counter.test.sh

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
COUNTER="$REPO_ROOT/scripts/drift-counter/drift-counter.mjs"

# Policed sites are resolved relative to the repo root, so fixtures must live
# inside the tree. Everything under this directory is removed on exit.
SCRATCH="$REPO_ROOT/tests/gates/.tmp-drift"
rm -rf "$SCRATCH"; mkdir -p "$SCRATCH"
trap 'rm -rf "$SCRATCH"' EXIT

PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); printf '  ok   %s\n' "$1"; }
bad() { FAIL=$((FAIL+1)); printf '  FAIL %s\n     %s\n' "$1" "${2:-}"; }
check() { if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1" "expected to find: $2"; fi; }
nocheck() { if [[ "$3" != *"$2"* ]]; then ok "$1"; else bad "$1" "did not expect: $2"; fi; }

# Write a synthetic allowlist policing one site. The axis is `ontology-classes`
# because its source is settable from the environment, which lets the test fix
# the truth without depending on a sibling checkout.
# usage: mk_allowlist <file> <policed-relative-path> [pin-revision]
mk_allowlist() {
  local out="$1" policed="$2" pin="${3:-}"
  local pinblock=""
  if [[ -n "$pin" ]]; then
    pinblock="\"source_pin\": { \"repository\": \"DreamLab-AI/agentbox\", \"revision\": \"$pin\" },"
  fi
  cat > "$out" <<JSON
{
  "truth_as_of": "test",
  $pinblock
  "axes": {
    "ontology-classes": {
      "label": "test axis",
      "denominator": { "counts": "test units" },
      "source": { "kind": "visionclaw-class-count", "env": "DRIFT_VISIONCLAW_CLASS_COUNT" },
      "match": "sites",
      "sites": [ { "file": "$policed", "pattern": "(\\\\d+) test units" } ]
    }
  }
}
JSON
}

REL="tests/gates/.tmp-drift/site.md"
ABS="$REPO_ROOT/$REL"
AL="$SCRATCH/allowlist.json"

echo "drift-counter.mjs regression tests"
echo "=================================="

# ── 1. Agreement passes ──────────────────────────────────────────────────
echo
echo "[1] a policed figure that agrees with the source passes"
echo "The system exposes 42 test units today." > "$ABS"
mk_allowlist "$AL" "$REL"
OUT="$(DRIFT_ALLOWLIST="$AL" DRIFT_VISIONCLAW_CLASS_COUNT=42 node "$COUNTER" 2>&1)"; RC=$?
check "reports PASS" "RESULT: PASS" "$OUT"
check "site reported ok" "states 42" "$OUT"
[[ $RC -eq 0 ]] && ok "exit 0" || bad "exit 0" "got $RC"

# ── 2. AN INTENTIONAL MISMATCH IS DETECTED ───────────────────────────────
# This is the canary the gate exists for: change the figure at a policed site
# so it disagrees with its source, and the build must go red.
echo
echo "[2] an intentional mismatch at a policed site is detected"
echo "The system exposes 41 test units today." > "$ABS"
OUT="$(DRIFT_ALLOWLIST="$AL" DRIFT_VISIONCLAW_CLASS_COUNT=42 node "$COUNTER" 2>&1)"; RC=$?
check "reports FAIL"          "RESULT: FAIL" "$OUT"
check "names the drift"       "DRIFT" "$OUT"
check "shows stated vs truth" "states 41, truth 42" "$OUT"
[[ $RC -eq 1 ]] && ok "exit 1 on drift" || bad "exit 1 on drift" "got $RC"

echo
echo "[2b] the mismatch is machine-readable for CI"
OUT="$(DRIFT_ALLOWLIST="$AL" DRIFT_VISIONCLAW_CLASS_COUNT=42 node "$COUNTER" --json 2>&1)"
check "ok:false in JSON"  '"ok": false' "$OUT"
check "finding is ok:false" '"ok": false' "$OUT"
check "denominator is published" '"counts": "test units"' "$OUT"

# ── 3. A policed site that cannot be read is a FAILURE, not a pass ───────
# The archived-ADR-002 defect: a moved target reported file-missing forever
# while the gate still went green overall on that axis' other sites.
echo
echo "[3] a policed site whose file has moved fails the gate"
mk_allowlist "$AL" "tests/gates/.tmp-drift/moved-away.md"
OUT="$(DRIFT_ALLOWLIST="$AL" DRIFT_VISIONCLAW_CLASS_COUNT=42 node "$COUNTER" 2>&1)"; RC=$?
check "reports file-missing" "file-missing" "$OUT"
check "reports FAIL"         "RESULT: FAIL" "$OUT"
[[ $RC -eq 1 ]] && ok "exit 1 on unreadable policed site" || bad "exit 1" "got $RC"

# ── 4. A policed site that no longer carries the figure fails ────────────
echo
echo "[4] a policed site whose pattern no longer matches fails"
echo "This file no longer states the figure at all." > "$ABS"
mk_allowlist "$AL" "$REL"
OUT="$(DRIFT_ALLOWLIST="$AL" DRIFT_VISIONCLAW_CLASS_COUNT=42 node "$COUNTER" 2>&1)"; RC=$?
check "reports site-missing" "site-missing" "$OUT"
[[ $RC -eq 1 ]] && ok "exit 1 on vanished figure" || bad "exit 1" "got $RC"

# ── 5. The sibling source pin is enforced ────────────────────────────────
# Hermetic: the pin check only reads `git rev-parse HEAD` of whatever
# DRIFT_AGENTBOX_DIR names, so a throwaway one-commit repo stands in for the
# sibling. Before this, [5]/[5b] needed a real agentbox checkout and failed
# (source pin : UNVERIFIABLE, not FAIL/WARN) on any machine without one.
FAKE_AB="$SCRATCH/agentbox"
mkdir -p "$FAKE_AB/mcp/servers"
: > "$FAKE_AB/mcp/servers/ontology-bridge.js"
git -C "$FAKE_AB" init -q
git -C "$FAKE_AB" add -A
git -C "$FAKE_AB" -c user.name=test -c user.email=test@example.invalid commit -q -m fixture
echo
echo "[5] a sibling checkout off the pinned revision fails the gate"
echo "The system exposes 42 test units today." > "$ABS"
mk_allowlist "$AL" "$REL" "0000000000000000000000000000000000000000"
OUT="$(DRIFT_AGENTBOX_DIR="$FAKE_AB" DRIFT_ALLOWLIST="$AL" DRIFT_VISIONCLAW_CLASS_COUNT=42 node "$COUNTER" 2>&1)"; RC=$?
check "pin failure reported" "source pin  : FAIL" "$OUT"
check "names the pinned revision" "0000000000000000000000000000000000000000" "$OUT"
[[ $RC -eq 1 ]] && ok "exit 1 on pin mismatch" || bad "exit 1 on pin mismatch" "got $RC"

echo
echo "[5b] --allow-pin-drift downgrades the pin mismatch to a warning"
OUT="$(DRIFT_AGENTBOX_DIR="$FAKE_AB" DRIFT_ALLOWLIST="$AL" DRIFT_VISIONCLAW_CLASS_COUNT=42 node "$COUNTER" --allow-pin-drift 2>&1)"; RC=$?
check "warned, not failed" "source pin  : WARN" "$OUT"
check "gate still passes"  "RESULT: PASS" "$OUT"
[[ $RC -eq 0 ]] && ok "exit 0 with explicit override" || bad "exit 0 with override" "got $RC"

# ── 6. Frozen truth: the retired sibling's counts, recorded at the pin ───
# Agentbox is retired and private, so no runner can check it out. Its counts at
# the pinned revision cannot change, so allowlist.json records them
# (source_pin.frozen_truth) and the gate enforces against that record with no
# checkout at all. A checkout, when one is supplied, must agree with the record.
FAKE_AB2="$SCRATCH/agentbox-two-tools"
mkdir -p "$FAKE_AB2/mcp/servers"
printf 'const TOOLS = [\n  {\n    name: "a",\n  },\n  {\n    name: "b",\n  },\n];\n' > "$FAKE_AB2/mcp/servers/ontology-bridge.js"
git -C "$FAKE_AB2" init -q
git -C "$FAKE_AB2" add -A
git -C "$FAKE_AB2" -c user.name=test -c user.email=test@example.invalid commit -q -m fixture
FAKE_AB2_REV="$(git -C "$FAKE_AB2" rev-parse HEAD)"
mk_frozen() {
  local frozen="$1"
  cat > "$AL" <<JSON
{
  "truth_as_of": "test",
  "source_pin": { "repository": "DreamLab-AI/agentbox", "revision": "$FAKE_AB2_REV", "frozen_truth": { "mcp-ontology-tools": $frozen } },
  "axes": {
    "mcp-ontology-tools": {
      "label": "test tools",
      "denominator": { "counts": "test tools" },
      "source": { "kind": "js-array-length", "file": "mcp/servers/ontology-bridge.js", "array": "TOOLS" },
      "match": "sites",
      "sites": [ { "file": "$REL", "pattern": "(\\\\d+) test tools" } ]
    }
  }
}
JSON
}
echo
echo "[6] a frozen truth is enforced with no sibling checkout"
echo "The bridge has 2 test tools." > "$ABS"
mk_frozen 2
OUT="$(env -u DRIFT_AGENTBOX_DIR DRIFT_ALLOWLIST="$AL" node "$COUNTER" 2>&1)"; RC=$?
check "pin reported frozen" "source pin  : FROZEN" "$OUT"
check "axis enforced from the record" "[ENFORCED]    mcp-ontology-tools = 2" "$OUT"
[[ $RC -eq 0 ]] && ok "exit 0" || bad "exit 0" "got $RC"
echo "The bridge has 3 test tools." > "$ABS"
OUT="$(env -u DRIFT_AGENTBOX_DIR DRIFT_ALLOWLIST="$AL" node "$COUNTER" 2>&1)"; RC=$?
check "a figure off the frozen truth is drift" "states 3, truth 2" "$OUT"
[[ $RC -eq 1 ]] && ok "exit 1 on drift against a frozen truth" || bad "exit 1" "got $RC"

echo
echo "[6b] a checkout at the pin must agree with the frozen record"
echo "The bridge has 2 test tools." > "$ABS"
OUT="$(DRIFT_AGENTBOX_DIR="$FAKE_AB2" DRIFT_ALLOWLIST="$AL" node "$COUNTER" 2>&1)"; RC=$?
check "re-derived and confirmed" "frozen record confirmed" "$OUT"
[[ $RC -eq 0 ]] && ok "exit 0 when the checkout agrees" || bad "exit 0" "got $RC"
mk_frozen 3
OUT="$(DRIFT_AGENTBOX_DIR="$FAKE_AB2" DRIFT_ALLOWLIST="$AL" node "$COUNTER" 2>&1)"; RC=$?
check "a disagreeing record is named" "frozen record says 3" "$OUT"
[[ $RC -eq 1 ]] && ok "exit 1 when the record and the checkout disagree" || bad "exit 1" "got $RC"

# ── 7. The committed allowlist is green and reads every policed site ─────
# No sibling checkout is needed: the skills and mcp-ontology-tools axes are
# enforced against the truth recorded at allowlist.json .source_pin. Where a
# local repository holds the pinned commit, the record is also re-derived from
# it (a `git clone --shared` into $SCRATCH; the source is only read).
echo
echo "[7] the committed allowlist passes with no unreadable policed site"
OUT="$(env -u DRIFT_AGENTBOX_DIR node "$COUNTER" 2>&1)"; RC=$?
check "reports PASS"        "RESULT: PASS" "$OUT"
nocheck "no file-missing"   "file-missing" "$OUT"
nocheck "no site-missing"   "site-missing" "$OUT"
check "pin is the frozen record" "source pin  : FROZEN" "$OUT"
check "archived ADR-002 site is read" "docs/archive/adr/ADR-002-ecosystem-alignment-governance.md" "$OUT"
check "unavailable axis states its exit condition" "resolves when:" "$OUT"
[[ $RC -eq 0 ]] && ok "exit 0" || bad "exit 0" "got $RC"

PINNED_REV="$(node -e 'process.stdout.write(JSON.parse(require("fs").readFileSync(process.argv[1],"utf8")).source_pin.revision)' "$REPO_ROOT/scripts/drift-counter/allowlist.json")"
PINNED_AB=""
for cand in "${DRIFT_AGENTBOX_SOURCE:-}" "$REPO_ROOT/../agentbox" "$REPO_ROOT/../project/agentbox" "/projects/AR-AI-Knowledge-Graph/agentbox"; do
  [[ -n "$cand" && -d "$cand" ]] || continue
  git -C "$cand" cat-file -e "${PINNED_REV}^{commit}" 2>/dev/null || continue
  CLONE="$SCRATCH/pinned-agentbox"
  if git clone -q --shared --no-checkout "$cand" "$CLONE" 2>/dev/null \
     && git -C "$CLONE" -c advice.detachedHead=false checkout -q --detach "$PINNED_REV" 2>/dev/null; then
    PINNED_AB="$CLONE"; break
  fi
  rm -rf "$CLONE"
done
echo
echo "[7b] the committed frozen record matches agentbox at the pin, where a copy exists"
if [[ -n "$PINNED_AB" ]]; then
  OUT="$(DRIFT_AGENTBOX_DIR="$PINNED_AB" node "$COUNTER" 2>&1)"; RC=$?
  check "skills record confirmed" "skills = 130" "$OUT"
  check "record confirmed" "frozen record confirmed" "$OUT"
  [[ $RC -eq 0 ]] && ok "exit 0" || bad "exit 0" "got $RC"
else
  echo "  note: no local repository holds ${PINNED_REV:0:12}; the record was not re-derived (optional: Agentbox is private)"
fi

# ── summary ──────────────────────────────────────────────────────────────
echo
echo "=================================="
echo "passed: $PASS   failed: $FAIL"
[[ $FAIL -eq 0 ]] && { echo "DRIFT-COUNTER-TESTS-OK"; exit 0; }
echo "DRIFT-COUNTER-TESTS-FAIL"; exit 1
