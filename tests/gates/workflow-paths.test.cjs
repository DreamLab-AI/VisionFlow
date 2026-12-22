'use strict';
// Every gate a workflow runs must be re-run when one of its own inputs changes.
//
// The open-work register check ran only inside run-all.sh, in
// harness-fitness-gates.yml, whose `paths:` filters left out docs/open-work/**
// and scripts/open-work/**, so a pull request that edited the register without
// regenerating its views passed CI. The same omission can happen to any gate, so
// this suite reads every workflow and asserts it for all of them:
//
//   for each script or suite a workflow step runs (run-all.sh expanded into its
//   suites), and for each event (push, pull_request) on which some workflow runs
//   it, every input of that unit must match the paths: filter of at least one
//   workflow that runs it on that event (a workflow with no paths: filter for the
//   event runs on every change and covers everything).
//
// A unit's inputs: the file itself; files and directories its run line names
// (`node scripts/x.cjs docs/adr`); the scripts/, tests/ and docs/ paths its code
// names outside comments, when the unit is a suite or a shell script (a docs page
// ending .md is a pointer for a reader, not an input); relative require/import targets and
// sibling files named by a string literal. These are followed: code a unit
// requires, and the scripts a suite (tests/) or a shell script names, which it
// runs. A script's mention of another script in a message is not followed. A
// Cargo.toml stands for its crate's directory. run-all.sh is expanded into its
// suites, each a unit run by the workflow that runs run-all.sh. No YAML library
// is available here, so the workflows are read line by line; the reader is
// checked against what it must find.
//
//   node tests/gates/workflow-paths.test.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '../..');
const WF = path.join(ROOT, '.github/workflows');
const EVENTS = ['push', 'pull_request'];

// ── reading a workflow ────────────────────────────────────────────────────────
// Returns { events: { push: null | [glob], pull_request: ... } (null = no paths
// filter; absent key = not triggered), runs: [command text] }.
function readWorkflow(text) {
  const lines = text.split('\n');
  const events = {};
  const runs = [];
  let inOn = false, ev = null, inPaths = false;
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (/^on:\s*$/.test(l)) { inOn = true; continue; }
    if (inOn && /^\S/.test(l) && !/^#/.test(l)) inOn = false;
    if (inOn) {
      const e = /^  ([a-z_]+):/.exec(l);
      if (e) { ev = e[1]; inPaths = false; if (EVENTS.includes(ev)) events[ev] = null; continue; }
      if (ev && /^    paths:\s*$/.test(l)) { inPaths = true; events[ev] = events[ev] || []; continue; }
      if (ev && /^    paths-ignore:/.test(l)) throw new Error('paths-ignore is not understood by this reader');
      if (inPaths) {
        const p = /^      - ['"]?([^'"#]+?)['"]?\s*$/.exec(l);
        if (p) { if (EVENTS.includes(ev)) events[ev].push(p[1]); continue; }
        if (/^    \S/.test(l) || /^  \S/.test(l)) inPaths = false;
      }
      continue;
    }
    const r = /^(\s*)(?:- )?run:\s*(.*)$/.exec(l);
    if (!r) continue;
    if (/^[|>]-?\s*$/.test(r[2])) {
      const ind = r[1].length;
      const body = [];
      while (i + 1 < lines.length && (lines[i + 1].trim() === '' || lines[i + 1].search(/\S/) > ind)) body.push(lines[++i]);
      runs.push(body.join('\n'));
    } else if (r[2]) runs.push(r[2]);
  }
  return { events, runs };
}

// ── what a unit reads ─────────────────────────────────────────────────────────
const rel = (abs) => path.relative(ROOT, abs).split(path.sep).join('/');
const exists = (p) => fs.existsSync(path.join(ROOT, p));
function codeOf(file) {
  const text = fs.readFileSync(path.join(ROOT, file), 'utf8');
  if (/\.(sh|bash)$/.test(file)) return text.split('\n').filter((l) => !/^\s*#/.test(l)).join('\n');
  return text.replace(/\/\*[\s\S]*?\*\//g, '').split('\n').filter((l) => !/^\s*\/\//.test(l)).join('\n');
}
// A path at the start of a token, or after the repository root variable
// ($ROOT/, ${ROOT}/, $root/); never one inside another path ($fixture/docs/x).
const PATH_RE = /(?:^|[^A-Za-z0-9_.\/$}-]|\$\{?(?:ROOT|root|REPO|repo|REPO_ROOT|repo_root)\}?"?\/)((?:scripts|tests|docs)\/[A-Za-z0-9_.\/-]*[A-Za-z0-9_-])/g;
function namedPaths(text) {
  const out = new Set();
  for (const m of text.matchAll(PATH_RE)) {
    let p = m[1].replace(/\/+$/, '');
    if (p.includes('*') || !exists(p)) continue;
    if (/^docs\/.*\.md$/.test(p)) continue;
    out.add(p);
  }
  return out;
}
const isCode = (p) => /\.(c?js|mjs|sh)$/.test(p);
const closure = new Map();
function inputsOf(file) {
  if (closure.has(file)) return closure.get(file);
  const seen = new Set([file]);
  closure.set(file, seen);
  if (!isCode(file) || !exists(file)) return seen;
  const code = codeOf(file);
  const dir = path.dirname(path.join(ROOT, file));
  // A suite (tests/) or a shell script names what it runs and reads; a
  // JavaScript script's named paths are mostly in messages, so only its
  // require/import and sibling literals count.
  const followNamed = file.startsWith('tests/') || /\.sh$/.test(file);
  const add = (p, follow) => {
    const q = /(^|\/)Cargo\.toml$/.test(p) ? path.posix.dirname(p) : p;
    if (seen.has(q)) return;
    seen.add(q);
    if (follow && isCode(q)) for (const x of inputsOf(q)) seen.add(x);
  };
  if (followNamed) for (const p of namedPaths(code)) add(p, true);
  // relative require/import, and sibling files named by a literal: both run or read
  for (const m of code.matchAll(/['"`](\.{1,2}\/[^'"`\s$]+|[A-Za-z0-9_-]+\.(?:cjs|mjs|js|sh|json))['"`]/g)) {
    const abs = path.resolve(dir, m[1]);
    if (fs.existsSync(abs) && fs.statSync(abs).isFile() && abs.startsWith(ROOT + path.sep)) add(rel(abs), true);
  }
  return seen;
}
// run-all.sh runs each suite in its SUITES list.
function suitesOf(file) {
  const block = /SUITES=\(([\s\S]*?)\)/.exec(codeOf(file));
  return [...(block ? block[1] : '').matchAll(/"([^"]+)"/g)].map((m) => rel(path.join(path.dirname(path.join(ROOT, file)), m[1])));
}

// ── glob matching (`**` any depth, `*` within a segment) ──────────────────────
function globRe(g) {
  let re = '';
  for (let i = 0; i < g.length; i++) {
    if (g[i] === '*' && g[i + 1] === '*') { re += '.*'; i++; if (g[i + 1] === '/') i++; }
    else if (g[i] === '*') re += '[^/]*';
    else re += g[i].replace(/[.+?^${}()|[\]\\]/g, '\\$&');
  }
  return new RegExp(`^${re}$`);
}
// A directory input is covered when a change anywhere under it triggers.
const covers = (globs, input) => {
  const probe = fs.existsSync(path.join(ROOT, input)) && fs.statSync(path.join(ROOT, input)).isDirectory() ? `${input}/any/file.x` : input;
  return globs.some((g) => globRe(g).test(probe));
};

// ── the reader finds what it must ─────────────────────────────────────────────
{
  const w = readWorkflow(fs.readFileSync(path.join(WF, 'harness-fitness-gates.yml'), 'utf8'));
  assert.ok(w.events.pull_request && w.events.pull_request.includes('tests/gates/**'), 'the reader must find pull_request paths');
  assert.ok(w.events.push && w.events.push.includes('tests/gates/**'), 'the reader must find push paths');
  assert.ok(w.runs.some((r) => r.includes('bash tests/gates/run-all.sh')), 'the reader must find a one-line run');
  assert.ok(w.runs.some((r) => /OUTPUT=\$\(bash scripts\/harness-audit\.sh/.test(r)), 'the reader must find a block run');
  const d = readWorkflow(fs.readFileSync(path.join(WF, 'deploy.yml'), 'utf8'));
  assert.equal(d.events.push, null, 'a push with branches but no paths runs on every change');
  assert.ok(!('pull_request' in d.events), 'an event the workflow does not declare is absent');
  assert.ok(covers(['docs/open-work/**'], 'docs/open-work'), 'a directory is covered by its ** glob');
  assert.ok(!covers(['docs/open-work/*.md'], 'docs/open-work/register.jsonl'), 'a narrower glob does not cover another file');
  assert.ok(suitesOf('tests/gates/run-all.sh').includes('tests/gates/open-work.test.sh'), 'run-all expands into its suites');
  assert.ok(inputsOf('tests/gates/open-work.test.sh').has('docs/open-work'), 'a suite reading docs/open-work has it as an input');
  assert.ok(inputsOf('tests/gates/open-work.test.sh').has('scripts/open-work'), 'a crate built by a suite is an input as a directory');
  assert.ok(inputsOf('scripts/diagram-index-gen.cjs').has('scripts/lib/diagram-drift.cjs'), 'a required library is an input');
}

// ── the property, over every workflow ─────────────────────────────────────────
// units: key -> { inputs: Set, by: { event: [{ wf, globs }] } }
const units = new Map();
const workflows = fs.readdirSync(WF).filter((f) => /\.ya?ml$/.test(f)).sort();
for (const f of workflows) {
  const w = readWorkflow(fs.readFileSync(path.join(WF, f), 'utf8'));
  for (const run of w.runs) {
    for (const m of run.matchAll(/(?:^|[\s;&|(])(?:node|bash|sh)\s+((?:scripts|tests)\/[A-Za-z0-9_.\/-]+)((?:[ \t]+[^\s;&|]+)*)/gm)) {
      const file = m[1];
      if (!exists(file)) continue;
      const register = (unit, extra) => {
        const u = units.get(unit) || { inputs: new Set(), by: {} };
        units.set(unit, u);
        for (const x of inputsOf(unit)) u.inputs.add(x);
        for (const x of extra) { u.inputs.add(x); for (const y of inputsOf(x)) u.inputs.add(y); }
        for (const ev of EVENTS) if (ev in w.events) (u.by[ev] = u.by[ev] || []).push({ wf: f, globs: w.events[ev] });
      };
      if (path.basename(file) === 'run-all.sh') {
        register(file, []);
        for (const suite of suitesOf(file)) register(suite, []);
      } else register(file, namedPaths(m[2] || ''));
    }
  }
}
assert.ok(units.has('tests/gates/open-work.test.sh') && units.has('scripts/diagram-index-gen.cjs'), 'the scan must find the gates the workflows run');

const gaps = [];
for (const [unit, u] of [...units].sort()) {
  for (const ev of EVENTS) {
    const by = u.by[ev];
    if (!by) continue;                       // no workflow runs this unit on this event
    if (by.some((b) => b.globs === null)) continue; // one runs it on every change
    for (const input of [...u.inputs].sort()) {
      if (by.some((b) => covers(b.globs, input))) continue;
      gaps.push(`${unit} (${ev}, run by ${[...new Set(by.map((b) => b.wf))].join(', ')}): input ${input} is in no trigger path`);
    }
  }
}
if (gaps.length) {
  console.error(`${gaps.length} gate input(s) that would not re-run their gate:`);
  for (const g of gaps) console.error(`  - ${g}`);
  process.exit(1);
}
console.log(`workflow paths: ${units.size} gate unit(s) across ${workflows.length} workflows, every input re-runs its gate`);
console.log('WORKFLOW-PATHS-TEST-OK');
