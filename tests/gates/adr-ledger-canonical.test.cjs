#!/usr/bin/env node
'use strict';

/*
 * adr-ledger-canonical.test.cjs — VisionFlow's own ledger is held to the
 * estate's canonical ADR checker (scripts/adr-index-gen.js, run unchanged
 * through scripts/adr-index-gen-run.cjs) by scripts/adr-ledger-check.cjs, whose
 * only latitude is a named allowlist of cross-repository verifications.
 *
 * Drives the gate through the real ledger (must pass), a malformed record (must
 * fail), a ledger where the allowlisted errors no longer occur (the allowlist is
 * stale: must fail), and the allowlist matcher on near-miss errors.
 *
 *   node tests/gates/adr-ledger-canonical.test.cjs
 */

const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');

const ROOT = path.resolve(__dirname, '..', '..');
const GATE = path.join(ROOT, 'scripts/adr-ledger-check.cjs');
const { CROSS_REPOSITORY_VERIFICATION: ALLOW, allowlistMatch, checkerErrors, judge } = require(GATE);

let pass = 0;
let fail = 0;
function check(name, cond, detail) {
  if (cond) { console.log(`  ok   ${name}`); pass++; }
  else { console.log(`  FAIL ${name}${detail ? `\n${detail}` : ''}`); fail++; }
}
const gate = (dir) => spawnSync(process.execPath, [GATE, ...(dir ? [dir] : [])], { cwd: ROOT, encoding: 'utf8' });

// 1. The canon's own ledger passes, and only through allowlisted errors.
let r = gate();
check('the canon ledger passes the canonical checker with its named allowlist',
  r.status === 0 && /ADR-LEDGER-CHECK-OK/.test(r.stdout), r.stdout + r.stderr);
check('every allowlisted error is printed with its reason',
  (r.stdout.match(/^allowed  /gm) || []).length === ALLOW.length, r.stdout);

// 2. A malformed record outside the allowlist fails the gate.
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'adr-ledger-'));
try {
  const ledger = path.join(tmp, 'adr');
  fs.mkdirSync(ledger);
  fs.cpSync(path.join(ROOT, 'docs/adr'), ledger, { recursive: true });
  fs.writeFileSync(path.join(ledger, 'ADR-9999-fixture.md'), [
    '---', 'id: ADR-9999', 'title: Fixture', 'date: 2026-12-21', 'decision_status: accepted',
    'implementation_status: complete', 'activation_status: live', 'supersedes: []', 'superseded_by: []',
    'verified_commit: 0000000', 'owner: test', 'review_trigger: never', 'repo: elsewhere',
    'evidence_class: test', 'acceptance_boundary: fixture', '---', '# ADR-9999', '',
  ].join('\n'));
  r = gate(ledger);
  check('a record in the wrong repo is not allowlisted and fails',
    r.status === 1 && /'repo' = 'elsewhere' not in \{visionflow\}/.test(r.stderr) && /ADR-LEDGER-CHECK-FAIL/.test(r.stdout),
    r.stdout + r.stderr);

  // 3. Outside git the staleness gate is skipped, so no allowlisted error
  //    occurs: every entry is stale and the gate says so.
  fs.unlinkSync(path.join(ledger, 'ADR-9999-fixture.md'));
  r = gate(ledger);
  check('allowlist entries that match nothing fail the gate',
    r.status === 1 && (r.stderr.match(/matched nothing/g) || []).length === ALLOW.length, r.stdout + r.stderr);
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}

// 4. The matcher: exact record, exact commit, this repository only.
const e = ALLOW[0];
const exact = `${e.record}: verified_commit '${e.commit}' does not exist in ${ROOT}`;
check('the matcher accepts the exact error', allowlistMatch(e, exact));
check('the matcher refuses another commit for the same record',
  !allowlistMatch(e, exact.replace(e.commit, '0'.repeat(40))));
check('the matcher refuses another error for the same record',
  !allowlistMatch(e, `${e.record}: verified_commit '${e.commit}' is not an ancestor of HEAD`));
check('the matcher refuses the same error for another record',
  !allowlistMatch(e, exact.replace(e.record, 'ADR-2001-corpus-consolidation.md')));
const j = judge([exact, 'ADR-2001-x.md: missing required field \'owner\''], [e, ALLOW[1]]);
check('judge separates allowed, unexpected and stale',
  j.allowed.length === 1 && j.unexpected.length === 1 && j.stale.length === 1 && j.stale[0] === ALLOW[1]);
check('the closing count line is not an error',
  checkerErrors('error: a\nwarning: b\nerror: 3 validation error(s); README not generated\n').join('|') === 'a');

console.log(`adr-ledger canonical: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
