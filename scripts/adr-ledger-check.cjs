#!/usr/bin/env node
'use strict';

/*
 * adr-ledger-check.cjs — hold VisionFlow's ADR ledger to the estate's canonical
 * checker, with a short, named allowlist of the errors that cannot apply here.
 *
 *   node scripts/adr-ledger-check.cjs [<dir>]        (default docs/adr)
 *
 * It (1) refuses to run unless scripts/adr-index-gen.js has the sha256 pinned in
 * docs/architecture/adr-status-contract.md, so the gate runs exactly the bytes
 * consumers fetch; (2) runs that checker with --check through
 * scripts/adr-index-gen-run.cjs; (3) passes only when every error it reports is
 * matched by an entry of CROSS_REPOSITORY_VERIFICATION below, and every entry
 * matches an error. An entry that no longer matches is itself a failure, so the
 * allowlist cannot outlive the reason for it.
 *
 * The checker is not weakened: its rules, its exit code and its output are
 * untouched, and every allowlisted error is printed with its reason.
 *
 * Exit: 0 pass, 1 an unallowlisted error or a stale allowlist entry, 2 the
 * checker's bytes do not match the pin or it could not be run.
 */

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { spawnSync } = require('child_process');

const ROOT = path.resolve(__dirname, '..');
const CHECKER = path.join(__dirname, 'adr-index-gen.js');
const LAUNCHER = path.join(__dirname, 'adr-index-gen-run.cjs');
const CONTRACT = path.join(ROOT, 'docs/architecture/adr-status-contract.md');

// Records whose verification was done in another repository by design. Their
// `verified_paths` carry a repository prefix (`ontomark:…`, `visionclaw:…`),
// and `verified_commit` is that repository's commit, so the checker's
// staleness gate, which resolves the commit in the repository that holds the
// ledger, reports "does not exist". The commit is pinned here: moving a
// record's verified_commit needs this entry moved in the same reviewed change.
const CROSS_REPOSITORY_VERIFICATION = [
  {
    record: 'ADR-2015-typed-ontology-model-and-migration.md',
    commit: 'f91dcad33db16ead18c16d8eafe8a1370fbf1e55',
    repository: 'ontomark',
    reason: 'the typed ontology model is implemented in ontomark; every verified path is ontomark:',
  },
  {
    record: 'ADR-2022-temporal-knowledge-contract.md',
    commit: '3105227a63aa4f6ce8226af5844e504ad4e14bb1',
    repository: 'visionclaw',
    reason: 'the temporal contract is verified at VisionClaw main; its paths are visionclaw: and ontomark:',
  },
  {
    record: 'ADR-2023-adapt-nvidia-auto-ontology.md',
    commit: 'add1aa703842f35fc625b0b2f61cef175bca7eab',
    repository: 'visiongraph',
    reason: 'activation was verified at the visionGraph publisher; its paths span ontomark:, visiongraph:, visionclaw:, loom: and agentbox:',
  },
  {
    record: 'ADR-2024-provenance-and-certification-freshness.md',
    commit: 'f9ba200b8051dc3a1f5e26ff2e001d5fc2905426',
    repository: 'ontomark',
    reason: 'the provenance contract is released from ontomark; its paths are ontomark:, loom:, visionclaw:, agentbox: and visiongraph:',
  },
];

function allowlistMatch(entry, error) {
  return error === `${entry.record}: verified_commit '${entry.commit}' does not exist in ${ROOT}`;
}

// Split the checker's stderr into error messages, without its closing count.
function checkerErrors(stderr) {
  return stderr.split('\n')
    .filter(l => l.startsWith('error: '))
    .map(l => l.slice('error: '.length))
    .filter(l => !/^\d+ validation error\(s\); README not generated$/.test(l));
}

// Returns { allowed: [[error, entry]], unexpected: [error], stale: [entry] }.
function judge(errors, allowlist, match = allowlistMatch) {
  const allowed = [];
  const unexpected = [];
  const used = new Set();
  for (const e of errors) {
    const entry = allowlist.find(a => match(a, e));
    if (entry) { allowed.push([e, entry]); used.add(entry); } else unexpected.push(e);
  }
  return { allowed, unexpected, stale: allowlist.filter(a => !used.has(a)) };
}

function pinnedSha256() {
  const m = /^ADR_CHECKER_SHA256="([0-9a-f]{64})"$/m.exec(fs.readFileSync(CONTRACT, 'utf8'));
  return m ? m[1] : null;
}

function main() {
  const dir = process.argv[2] || 'docs/adr';
  const pinned = pinnedSha256();
  const actual = crypto.createHash('sha256').update(fs.readFileSync(CHECKER)).digest('hex');
  if (!pinned || pinned !== actual) {
    console.error(`adr-ledger-check: scripts/adr-index-gen.js is ${actual}, the contract pins ${pinned || 'nothing'}`);
    console.log('ADR-LEDGER-CHECK-FAIL');
    process.exit(2);
  }
  const run = spawnSync(process.execPath, [LAUNCHER, dir, '--check'], { cwd: ROOT, encoding: 'utf8' });
  if (run.status !== 0 && run.status !== 1) {
    process.stderr.write(run.stderr || '');
    console.error(`adr-ledger-check: the canonical checker exited ${run.status}`);
    console.log('ADR-LEDGER-CHECK-FAIL');
    process.exit(2);
  }
  process.stderr.write((run.stderr || '').split('\n').filter(l => l.startsWith('warning: ')).map(l => l + '\n').join(''));
  const errors = checkerErrors(run.stderr || '');
  if (run.status === 1 && errors.length === 0) {
    process.stderr.write(run.stderr || '');
    console.error('adr-ledger-check: the canonical checker failed without naming an error');
    console.log('ADR-LEDGER-CHECK-FAIL');
    process.exit(1);
  }
  const { allowed, unexpected, stale } = judge(errors, CROSS_REPOSITORY_VERIFICATION);
  for (const [e, entry] of allowed) {
    console.log(`allowed  ${e}\n         cross-repository verification (${entry.repository}): ${entry.reason}`);
  }
  for (const e of unexpected) console.error(`error: ${e}`);
  for (const entry of stale) {
    console.error(`error: allowlist entry for ${entry.record} (${entry.repository} ${entry.commit}) matched nothing: remove or move it`);
  }
  const summary = `${errors.length} checker error(s), ${allowed.length} allowlisted, ${unexpected.length} not allowlisted, ${stale.length} stale allowlist entr${stale.length === 1 ? 'y' : 'ies'}`;
  if (unexpected.length || stale.length) {
    console.log(`adr-ledger-check: ${dir}: ${summary}`);
    console.log('ADR-LEDGER-CHECK-FAIL');
    process.exit(1);
  }
  console.log(`adr-ledger-check: ${dir}: canonical checker ${actual.slice(0, 12)}…, ${summary}`);
  console.log('ADR-LEDGER-CHECK-OK');
  process.exit(0);
}

if (require.main === module) main();
module.exports = { CROSS_REPOSITORY_VERIFICATION, allowlistMatch, checkerErrors, judge };
