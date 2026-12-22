#!/usr/bin/env bash
# run-all.sh — every governance-gate regression suite.
#
# These suites exist because the estate review found three gates that could not
# fail: the harness audit counted unchecked source declarations and duplicate
# pairing edges (200% coverage, PASS), the drift counter policed two sites whose
# file had been archived away, and the release manifest could be promoted to
# candidate while asserting fixture parity nothing had compared.
#
# A gate nobody tests is a gate nobody knows is broken, so each suite drives a
# deliberate defect through its gate and asserts the gate goes red.
#
#   bash tests/gates/run-all.sh

set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SUITES=(
  "harness-audit.test.sh"
  "drift-counter.test.sh"
  "release-manifest.test.sh"
  "website-assets.test.sh"
  "diagram-index.test.cjs"
  "diagram-fetch-stamped.test.cjs"
  "diagram-convention.test.cjs"
  "augmentation-citations.test.cjs"
  "estate-health-ci.test.mjs"
  "jev-option.test.cjs"
  "dream-evaluator-exit.test.sh"
  "adr-evidence-field.test.sh"
  "adr-ratchet-evidence.test.sh"
  "adr-checker-pin.test.sh"
  "adr-ledger-canonical.test.cjs"
  "pele-pin.test.sh"
  "ontomark-pins.test.sh"
  "open-work.test.sh"
  "workflow-paths.test.cjs"
  "absent-input.test.sh"
)

# adr-ledger-canonical.test.cjs resolves each record's verified_commit, so it
# needs the history, and actions/checkout fetches one commit by default. HEAD is
# named because a pull request's merge commit is on no branch: a plain
# --unshallow would leave its parents missing.
if [[ "$(git -C "$HERE" rev-parse --is-shallow-repository)" == "true" ]]; then
  echo "run-all: shallow clone; fetching the history the ledger suite reads"
  if ! git -C "$HERE" fetch --quiet --unshallow origin "$(git -C "$HERE" rev-parse HEAD)"; then
    echo "run-all: the history could not be fetched; the ledger suite will fail"
  fi
fi

FAILED=()
for suite in "${SUITES[@]}"; do
  printf '\n\n########## %s ##########\n' "$suite"
  runner=bash
  [[ "$suite" == *.cjs || "$suite" == *.mjs ]] && runner=node
  if ! "$runner" "$HERE/$suite"; then FAILED+=("$suite"); fi
done

printf '\n\n==================================================\n'
if [[ ${#FAILED[@]} -eq 0 ]]; then
  printf 'ALL GATE SUITES PASSED (%d)\n' "${#SUITES[@]}"
  echo "GATE-TESTS-OK"
  exit 0
fi
printf 'FAILED SUITES (%d of %d):\n' "${#FAILED[@]}" "${#SUITES[@]}"
printf '  %s\n' "${FAILED[@]}"
echo "GATE-TESTS-FAIL"
exit 1
