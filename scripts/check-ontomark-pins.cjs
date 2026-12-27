#!/usr/bin/env node
'use strict';
/*
 * check-ontomark-pins.cjs — the ontomark consumer matrix: which ontomark
 * release every consumer pins, read from its manifests and lock files at its
 * remote default branch and at each named local branch that exists, and a gate
 * that the table in docs/architecture/compatibility-matrix.md says the same.
 *
 * Usage: node scripts/check-ontomark-pins.cjs [--workspace <dir>]... [--write] [--strict] [--page <file>]
 *        node scripts/check-ontomark-pins.cjs --remote-only --clone-public <dir> [--url-template T] [--strict]
 *
 * A LOCAL CHECK. Its full form needs every consumer checked out, which only a
 * maintainer's machine has. CI runs only the --remote-only --clone-public form
 * (harness-fitness-gates.yml), which compares the remote-default rows of the
 * public consumers and reports the rest NOT CHECKED. Every run prints, per
 * consumer, CHECKED or NOT CHECKED with the reason, and a run that checked no
 * consumer at all fails: nothing read is not agreement.
 *
 *   --workspace  a directory holding consumer checkouts; repeatable, first hit
 *                wins (default: $ESTATE_WORKSPACE, the parent of this repo, and
 *                /projects). Nothing is read from working trees: every pin is
 *                read with `git show <ref>:<path>`, so other sessions'
 *                uncommitted edits never count.
 *   --write      regenerate the table between the markers instead of checking.
 *                Rows of a consumer that is absent here are kept as they are.
 *   --strict     an absent consumer is an error (default: skipped and listed).
 *   --page       the page carrying the markers (default: the compatibility matrix).
 *   --remote-only  compare only the remote-default rows (the remote's name is
 *                ignored), not tonight's local branches; refuses --write.
 *   --clone-public <dir>  fetch each consumer into <dir> over HTTPS without
 *                credentials (blobless, depth 1) and read only those clones; a
 *                consumer that cannot be fetched is NOT CHECKED. Implies
 *                --remote-only. --url-template (default
 *                https://github.com/{github}.git) is for tests.
 *
 * What counts as a pin (files under docs/, evidence/ and vendor/ are copies, not pins):
 *   Cargo.toml   a dependency on an `ontomark*` crate with a version requirement
 *                (`workspace = true` and path-only entries name no version);
 *   Cargo.lock   the version each `ontomark*` package from a registry or git source resolves to;
 *   .github/workflows/*.yml  an `ONTOMARK_RELEASE_TAG:` the workflow downloads;
 *   engine.json  the ontomark engine release an app vendors;
 *   package.json a dependency on an `@dreamlab-ai/ontomark-*` package;
 *   tools.toml   a tools list naming `ontomark` (a CLI shipped with no version named).
 *
 * Exit 0 agree (or --write done), 1 disagree, 2 usage. The page is the only file written.
 */
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const { defaultTip } = require('./lib/diagram-drift.cjs');

// Consumers of ontomark, where they may be checked out, and tonight's local
// branches worth reading beside the remote default branch.
// `github` is where --clone-public fetches it from (visionGraph is private, so
// an anonymous fetch fails and it reads NOT CHECKED there).
const CONSUMERS = [
  { name: 'VisionClaw', dirs: ['AR-AI-Knowledge-Graph', 'VisionClaw', 'project'], local: ['main', 'fix/golden-thread-2026-12-20'], github: 'DreamLab-AI/VisionClaw' },
  { name: 'loom', dirs: ['loom'], local: ['fix/estate-audit-2026-12-20'], github: 'DreamLab-AI/loom' },
  { name: 'visionGraph', dirs: ['visionGraph'], local: ['fix/estate-audit-2026-12-20'], github: 'DreamLab-AI/visionGraph' },
  { name: 'stratum', dirs: ['stratum'], local: ['fix/estate-audit-2026-12-20'], github: 'DreamLab-AI/stratum' },
  { name: 'dream-engine', dirs: ['dream-engine'], local: [], github: 'DreamLab-AI/dream-engine' },
  { name: 'ontomark-obsidian', dirs: ['ontomark-obsidian'], local: [], github: 'DreamLab-AI/ontomark-obsidian' },
];
const BEGIN = '<!-- BEGIN GENERATED ONTOMARK CONSUMERS -->';
const END = '<!-- END GENERATED ONTOMARK CONSUMERS -->';

function usage(msg) {
  if (msg) console.error(msg);
  console.error('Usage: node scripts/check-ontomark-pins.cjs [--workspace <dir>]... [--write] [--strict] [--page <file>] [--remote-only] [--clone-public <dir> [--url-template T]]');
  process.exit(2);
}
const repo = path.resolve(__dirname, '..');
const opts = { workspaces: [], write: false, strict: false, remoteOnly: false, clone: null, url: 'https://github.com/{github}.git', page: path.join(repo, 'docs/architecture/compatibility-matrix.md') };
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  if (a === '--workspace') { if (!argv[i + 1]) usage('--workspace needs a directory'); opts.workspaces.push(path.resolve(argv[++i])); }
  else if (a === '--write') opts.write = true;
  else if (a === '--strict') opts.strict = true;
  else if (a === '--page') { if (!argv[i + 1]) usage('--page needs a file'); opts.page = path.resolve(argv[++i]); }
  else if (a === '--remote-only') opts.remoteOnly = true;
  else if (a === '--clone-public') { if (!argv[i + 1]) usage('--clone-public needs a directory'); opts.clone = path.resolve(argv[++i]); opts.remoteOnly = true; }
  else if (a === '--url-template') { if (!argv[i + 1] || !argv[i + 1].includes('{github}')) usage('--url-template needs a URL containing {github}'); opts.url = argv[++i]; }
  else usage(`unknown argument ${a}`);
}
if (opts.remoteOnly && opts.write) usage('--remote-only compares part of the table; it cannot --write it');
if (opts.clone && opts.workspaces.length) usage('--clone-public reads only its own clones; do not combine with --workspace');
// Why each consumer could not be read, when it was looked for and not found.
const unreadable = new Map();
if (opts.clone) {
  fs.mkdirSync(opts.clone, { recursive: true });
  for (const c of CONSUMERS) {
    const dir = path.join(opts.clone, c.dirs[0]);
    if (fs.existsSync(path.join(dir, '.git'))) continue;
    // `credential.helper=` empties the helper list, so a maintainer's configured
    // GitHub credential is not used: what this reads is what anyone can.
    try {
      execFileSync('git', ['-c', 'credential.helper=', 'clone', '--quiet', '--filter=blob:none', '--no-checkout', '--depth', '1', opts.url.replace('{github}', c.github), dir], { stdio: ['ignore', 'ignore', 'pipe'], env: { ...process.env, GIT_TERMINAL_PROMPT: '0' } });
    } catch (e) {
      fs.rmSync(dir, { recursive: true, force: true });
      unreadable.set(c.name, `could not fetch ${c.github} over HTTPS without credentials: ${String(e.stderr || e.message).split('\n').find((l) => l.trim()) || 'no message'}`);
    }
  }
  opts.workspaces = [opts.clone];
}
if (!opts.workspaces.length) {
  opts.workspaces = [process.env.ESTATE_WORKSPACE, path.dirname(repo), '/projects'].filter(Boolean).map((d) => path.resolve(d));
}

function git(dir, args) {
  try { return execFileSync('git', ['-C', dir, ...args], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], maxBuffer: 64 * 1024 * 1024 }); }
  catch { return null; }
}
function locate(c) {
  for (const ws of opts.workspaces) for (const d of c.dirs) {
    const dir = path.join(ws, d);
    if (fs.existsSync(dir) && git(dir, ['rev-parse', '--git-dir']) !== null) return dir;
  }
  return null;
}

const COPY = /(^|\/)(docs|evidence|vendor|node_modules)\//;
// Read every pin at one ref. Returns { declared: [string], resolved: [string] }, each sorted and unique.
function pinsAt(dir, ref) {
  const files = (git(dir, ['ls-tree', '-r', '--name-only', ref]) || '').split('\n').filter((f) => f && !COPY.test(f));
  const show = (f) => git(dir, ['show', `${ref}:${f}`]) || '';
  const declared = new Map(); // "pin" -> Set(files)
  const add = (pin, f) => { if (!declared.has(pin)) declared.set(pin, new Set()); declared.get(pin).add(f); };
  const resolved = new Set();
  for (const f of files) {
    const base = path.posix.basename(f);
    if (base === 'Cargo.toml') {
      for (const line of show(f).split('\n')) {
        const m = /^\s*(ontomark[A-Za-z0-9_-]*)\s*=\s*(.+?)\s*$/.exec(line);
        if (!m) continue;
        const v = /^"([^"]+)"/.exec(m[2]) || /\bversion\s*=\s*"([^"]+)"/.exec(m[2]);
        if (v) add(`${m[1]} ${v[1]}`, f);
      }
    } else if (base === 'Cargo.lock') {
      // Only packages fetched from a registry or a git source: a workspace's own
      // crate that happens to be named ontomark-* is not a pin on ontomark.
      for (const pkg of show(f).split(/^\[\[package\]\]\s*$/m)) {
        const m = /^name = "(ontomark[^"]*)"\s*\nversion = "([^"]+)"/m.exec(pkg);
        if (m && /^source = "/m.test(pkg)) resolved.add(`${m[1]} ${m[2]}`);
      }
    } else if (/^\.github\/workflows\/[^/]+\.ya?ml$/.test(f)) {
      for (const m of show(f).matchAll(/^\s*ONTOMARK_RELEASE_TAG:\s*["']?([^\s"'#]+)/gm)) add(`ONTOMARK_RELEASE_TAG ${m[1]}`, f);
    } else if (base === 'engine.json') {
      try { const j = JSON.parse(show(f)); if (/ontomark/i.test(j.repository || '') && j.tag) add(`ontomark engine ${j.tag}`, f); } catch { /* not an engine pin */ }
    } else if (base === 'package.json') {
      try {
        const j = JSON.parse(show(f));
        for (const deps of [j.dependencies, j.devDependencies, j.peerDependencies]) for (const [k, v] of Object.entries(deps || {})) {
          if (!/^@dreamlab-ai\/ontomark/.test(k)) continue;
          const tag = /-v(\d+\.\d+\.\d+[^/]*)\//.exec(v);
          add(`${k} ${tag ? tag[1] : v}`, f);
        }
      } catch { /* not JSON */ }
    } else if (base === 'tools.toml') {
      for (const line of show(f).split('\n')) if (/^\s*tools\s*=\s*\[.*"ontomark"/.test(line)) add('ontomark CLI, no version named', f);
    }
  }
  const sort = (a) => [...a].sort((x, y) => x.localeCompare(y, undefined, { numeric: true }));
  return {
    declared: sort(declared.keys()).map((p) => `${p} (${sort(declared.get(p)).join(', ')})`),
    resolved: sort(resolved),
  };
}

function rowsFor(c, dir) {
  const rows = [];
  const tip = defaultTip(dir);
  const refs = [];
  if (tip) refs.push({ kind: 'remote default', ref: tip.ref });
  if (!opts.remoteOnly) for (const b of c.local) if (git(dir, ['rev-parse', '--verify', '-q', `refs/heads/${b}`]) !== null) refs.push({ kind: 'local', ref: b });
  for (const r of refs) {
    const p = pinsAt(dir, r.ref);
    const declared = p.declared.length ? p.declared.map((x) => `\`${x.replace(/ \(/, '` (')}`).join('<br>') : 'none';
    const resolved = p.resolved.length ? p.resolved.join(', ') : '—';
    rows.push(`| ${c.name} | ${r.kind} ${r.ref} | ${declared} | ${resolved} |`);
  }
  return rows;
}

function block(rows, read, notRead) {
  const date = new Date().toISOString().slice(0, 10);
  return [
    BEGIN,
    `Written on ${date}. Consumers read on that date: ${read.length ? read.join(', ') : 'none'}. ${notRead.length ? `Not read on that date, rows carried over from an earlier run and not re-checked: ${notRead.join(', ')}.` : 'Every consumer was read.'} This is a local check: CI runs only \`--remote-only --clone-public\`, which compares the remote-default rows of the consumers it can fetch without credentials and reports the rest NOT CHECKED.`,
    '',
    'Generated from each consumer\'s committed manifests and lock files (`git show <ref>:<path>`, never the working tree), at its remote default branch and at each of tonight\'s local branches that exists. Regenerate with `node scripts/check-ontomark-pins.cjs --write --workspace /projects` (add a `--workspace` for each other directory holding checkouts); `node scripts/check-ontomark-pins.cjs` fails while this table and a present consumer\'s manifests disagree. A consumer absent from the machine keeps its rows.',
    '',
    '| Consumer | Ref | Declared pins (files) | Cargo.lock resolves |',
    '|---|---|---|---|',
    ...rows,
    END,
  ].join('\n');
}

const text = fs.readFileSync(opts.page, 'utf8');
const b = text.indexOf(BEGIN), e = text.indexOf(END);
if (b < 0 || e < b) usage(`${opts.page}: the markers ${BEGIN} … ${END} are missing`);
const existing = text.slice(b, e).split('\n').filter((l) => /^\| /.test(l) && !/^\| Consumer \|/.test(l));
const tableRows = (name) => existing.filter((l) => l.startsWith(`| ${name} |`));
// Under --remote-only: the remote-default rows only, with the remote's name
// dropped (a fresh clone calls it origin; a maintainer's checkout may not).
const comparable = (rows) => (opts.remoteOnly ? rows.filter((r) => /^\| [^|]+ \| remote default /.test(r)).map((r) => r.replace(/^(\| [^|]+ \| remote default )[^/|]+\//, '$1')) : rows);

let problems = 0;
const out = [];
const checked = [], notChecked = [];
for (const c of CONSUMERS) {
  const dir = unreadable.has(c.name) ? null : locate(c);
  if (!dir) {
    const reason = unreadable.get(c.name) || `absent: looked for ${c.dirs.join(', ')} under ${opts.workspaces.join(', ')}`;
    console.log(`NOT CHECKED ${c.name}: ${reason}${opts.write ? '; its rows are kept as they were' : ''}`);
    notChecked.push(c.name);
    out.push(...tableRows(c.name));
    continue;
  }
  checked.push(c.name);
  const rows = rowsFor(c, dir);
  out.push(...rows);
  const have = comparable(tableRows(c.name));
  const now = comparable(rows);
  const missing = now.filter((r) => !have.includes(r));
  const extra = have.filter((r) => !now.includes(r));
  if (missing.length || extra.length) {
    if (!opts.write) problems++;
    console.log(`CHECKED     ${c.name}: ${opts.write ? 'updated' : 'DISAGREES'} (${dir})`);
    for (const r of missing) console.log(`  manifests say: ${r}`);
    for (const r of extra) console.log(`  table says:    ${r}`);
  } else {
    console.log(`CHECKED     ${c.name}: agrees (${now.length} ${opts.remoteOnly ? 'remote-default ' : ''}ref${now.length === 1 ? '' : 's'}, ${dir})`);
  }
}
console.log(`consumers: ${checked.length} of ${CONSUMERS.length} CHECKED${notChecked.length ? `, ${notChecked.length} NOT CHECKED (${notChecked.join(', ')})` : ''}${opts.remoteOnly ? '; remote-default rows only' : ''}`);
if (opts.write) {
  fs.writeFileSync(opts.page, text.slice(0, b) + block(out, checked, notChecked) + text.slice(e + END.length));
  console.log(`wrote ${path.relative(process.cwd(), opts.page) || opts.page}`);
  process.exit(problems ? 1 : 0);
}
if (problems) {
  console.log('ONTOMARK-PINS-DISAGREE: regenerate with node scripts/check-ontomark-pins.cjs --write and review the diff');
  process.exit(1);
}
if (!checked.length) {
  console.log('ONTOMARK-PINS-NOTHING-CHECKED: no consumer could be read, so nothing was compared');
  process.exit(1);
}
if (notChecked.length) {
  console.log(`ONTOMARK-PINS-PARTIAL: the ${checked.length} consumer(s) read agree; ${notChecked.length} NOT CHECKED${opts.strict ? ' (--strict: failing)' : ''}`);
  process.exit(opts.strict ? 1 : 0);
}
console.log('ONTOMARK-PINS-OK');
