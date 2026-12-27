#!/usr/bin/env bash
# check-ontomark-pins.cjs: the generated ontomark consumer table in the
# compatibility matrix must agree with every present consumer's manifests, at
# its remote default branch and at each named local branch that exists.
# Every run says, per consumer, CHECKED or NOT CHECKED (absent, or could not be
# fetched). A run that checked no consumer fails (it used to print
# ONTOMARK-PINS-OK with all six absent); a partial run passes but says so, and
# fails under --strict.
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
chk="$root/scripts/check-ontomark-pins.cjs"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
fails=0
expect() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1 (exit $2, want $3)"; fails=$((fails+1)); fi; }
g() { git -C "$1" -c user.name=Fixture -c user.email=fixture@example.invalid -c commit.gpgsign=false "${@:2}"; }

ws="$tmp/ws"; mkdir -p "$ws/loom" "$ws/visionGraph/.github/workflows"
page="$tmp/matrix.md"
printf '# Matrix\n\n<!-- BEGIN GENERATED ONTOMARK CONSUMERS -->\n<!-- END GENERATED ONTOMARK CONSUMERS -->\n\nAfter.\n' > "$page"

# The Loom: a workspace pin and its lock, then tonight's branch with a bump.
L="$ws/loom"
g "$L" init -q -b main
printf '[workspace.dependencies]\nontomark-compile = { version = "0.9.0", default-features = false }\nontomark-parse = { version = "0.1.4", features = ["serde"] }\n' > "$L/Cargo.toml"
mkdir -p "$L/crates/a"; printf '[dependencies]\nontomark-parse.workspace = true\n' > "$L/crates/a/Cargo.toml"
R='source = "registry+https://github.com/rust-lang/crates.io-index"'
printf '[[package]]\nname = "ontomark-compile"\nversion = "0.9.0"\n%s\n\n[[package]]\nname = "ontomark-parse"\nversion = "0.1.4"\n%s\n\n[[package]]\nname = "ontomark-local-helper"\nversion = "7.7.7"\n\n[[package]]\nname = "serde"\nversion = "1.0.0"\n%s\n' "$R" "$R" "$R" > "$L/Cargo.lock"
mkdir -p "$L/docs/evidence"; printf '[dependencies]\nontomark-compile = "0.1.0"\n' > "$L/docs/evidence/Cargo.toml"
g "$L" add -A; g "$L" commit -qm base
g "$L" checkout -q -b fix/estate-audit-2026-12-20
sed -i 's/0\.9\.0/0.16.0/' "$L/Cargo.toml" "$L/Cargo.lock"; g "$L" commit -qam bump
g "$L" checkout -q main

# visionGraph: the CLI release its publish workflow downloads.
V="$ws/visionGraph"
g "$V" init -q -b main
printf 'env:\n  ONTOMARK_RELEASE_TAG: v0.16.0            # the release tag\n' > "$V/.github/workflows/publish.yml"
g "$V" add -A; g "$V" commit -qm base

run() { node "$chk" --workspace "$ws" --page "$page" "$@" >"$tmp/out" 2>&1; echo $?; }

expect "an empty table disagrees with present consumers" "$(run)" 1
expect "--write regenerates the table" "$(run --write)" 0
expect "a freshly written table agrees" "$(run)" 0
grep -q 'ontomark-compile 0.9.0' "$page"; expect "the remote-default pin is in the table" $? 0
grep -q 'local fix/estate-audit-2026-12-20.*ontomark-compile 0.16.0' "$page"; expect "the local branch's pin has its own row" $? 0
grep -q 'ONTOMARK_RELEASE_TAG v0.16.0' "$page"; expect "a workflow release tag is read" $? 0
grep -q '0\.1\.0' "$page"; expect "copies under docs/ are not pins" $? 1
grep -q '| ontomark-compile 0.9.0, ontomark-parse 0.1.4 |' "$page"; expect "the lock's registry ontomark packages are listed" $? 0
grep -q '7\.7\.7' "$page"; expect "a workspace crate named ontomark-* is not a pin" $? 1
grep -q 'After\.' "$page"; expect "text outside the markers survives" $? 0
grep -q 'node scripts/check-ontomark-pins.cjs' "$page"; expect "the table names the command that wrote it" $? 0

sed -i 's/0\.9\.0/0.10.0/' "$L/Cargo.toml"; g "$L" commit -qam drift
expect "a pin that moved on the default branch fails" "$(run)" 1
grep -q 'loom' "$tmp/out"; expect "the refusal names the consumer" $? 0
expect "--write takes the new pin" "$(run --write)" 0
expect "and then agrees" "$(run)" 0

sed -i 's/v0\.16\.0/v0.17.0/' "$V/.github/workflows/publish.yml"; g "$V" commit -qam drift
expect "a workflow tag drift fails" "$(run)" 1
run --write >/dev/null

g "$L" branch -q -D fix/estate-audit-2026-12-20
expect "a row for a branch that no longer exists fails" "$(run)" 1
run --write >/dev/null
grep -q 'fix/estate-audit-2026-12-20' "$page"; expect "--write drops the gone branch" $? 1

# ── nothing read is not agreement ─────────────────────────────────────────
mkdir -p "$tmp/empty"
node "$chk" --workspace "$tmp/empty" --page "$page" >"$tmp/out" 2>&1; expect "a run that reads no consumer fails" $? 1
grep -q 'ONTOMARK-PINS-NOTHING-CHECKED' "$tmp/out"; expect "and says nothing was compared" $? 0
[ "$(grep -c '^NOT CHECKED ' "$tmp/out")" = 6 ]; expect "each of the six consumers is NOT CHECKED by name" $? 0
grep -q 'consumers: 0 of 6 CHECKED' "$tmp/out"; expect "the summary counts what was read" $? 0
run >/dev/null
grep -q '^CHECKED     loom: agrees' "$tmp/out"; expect "a consumer read is CHECKED" $? 0
grep -q 'ONTOMARK-PINS-PARTIAL' "$tmp/out"; expect "a run missing consumers is labelled partial, not OK" $? 0
grep -q '^Written on [0-9-]*\. Consumers read on that date: loom, visionGraph\. Not read on that date, rows carried over from an earlier run and not re-checked: VisionClaw, stratum, dream-engine, ontomark-obsidian\.' "$page"; expect "the table carries its date and which consumers were read" $? 0
expect "--remote-only refuses --write" "$(run --remote-only --write)" 2

# ── the CI form: anonymous clones, remote-default rows only ───────────────
mkdir -p "$tmp/remotes/DreamLab-AI"
ln -s "$L" "$tmp/remotes/DreamLab-AI/loom"
g "$L" checkout -q -b fix/estate-audit-2026-12-20; sed -i 's/0\.10\.0/0.11.0/' "$L/Cargo.toml"; g "$L" commit -qam 'local only'; g "$L" checkout -q main
run --write >/dev/null
cp "$page" "$tmp/page.before"
node "$chk" --clone-public "$tmp/clones" --url-template "file://$tmp/remotes/{github}" --page "$page" >"$tmp/out" 2>&1; expect "the public consumer agrees on its remote-default row" $? 0
grep -q '^CHECKED     loom: agrees (1 remote-default ref' "$tmp/out"; expect "only the remote-default row is compared" $? 0
grep -q '^NOT CHECKED visionGraph: could not fetch DreamLab-AI/visionGraph over HTTPS without credentials' "$tmp/out"; expect "a consumer that cannot be fetched is NOT CHECKED" $? 0
cmp -s "$page" "$tmp/page.before"; expect "the CI form never writes the page" $? 0
node "$chk" --clone-public "$tmp/clones" --url-template "file://$tmp/remotes/{github}" --page "$page" --strict >/dev/null 2>&1; expect "--strict fails while any consumer is NOT CHECKED" $? 1
sed -i 's/0\.10\.0/0.12.0/' "$L/Cargo.toml"; g "$L" commit -qam 'default branch moves'
rm -rf "$tmp/clones"
node "$chk" --clone-public "$tmp/clones" --url-template "file://$tmp/remotes/{github}" --page "$page" >"$tmp/out" 2>&1; expect "a moved default-branch pin fails the CI form" $? 1
grep -q 'ONTOMARK-PINS-DISAGREE' "$tmp/out"; expect "and says so" $? 0
g "$L" branch -q -D fix/estate-audit-2026-12-20
run --write >/dev/null

before="$(cat "$page")"
mv "$V" "$tmp/away"
expect "an absent consumer is skipped" "$(run)" 0
grep -q 'visionGraph: absent' "$tmp/out"; expect "the skip is reported" $? 0
expect "--strict fails on an absent consumer" "$(run --strict)" 1
run --write >/dev/null
grep -q 'ONTOMARK_RELEASE_TAG' "$page"; expect "--write keeps an absent consumer's rows" $? 0
mv "$tmp/away" "$V"
[ "$(printf '%s\n' "$before" | grep '^|')" = "$(grep '^|' "$page")" ]; expect "a write with a consumer absent changes no row" $? 0
grep -q 'Not read on that date, rows carried over from an earlier run and not re-checked: VisionClaw, visionGraph,' "$page"; expect "and the header says whose rows were carried over" $? 0

exit $fails
