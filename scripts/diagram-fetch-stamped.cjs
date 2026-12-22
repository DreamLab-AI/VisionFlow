#!/usr/bin/env node
'use strict';

/*
 * diagram-fetch-stamped.cjs — the scheduled, full citation resolution.
 *
 * The per-push CI gate (diagram-index.yml) cannot resolve a citation: it has no
 * other repository. It checks that docs/diagrams/VERIFICATION.md matches the
 * citations the topics make, and nothing more. This script is the other half,
 * run on a schedule (diagram-citations-scheduled.yml), never per push:
 *
 *   1. ask the generator, from the topics alone, which commits each cited
 *      repository is stamped at and which paths are cited there
 *      (`--revisions-json`);
 *   2. for each repository, a blobless bare clone over HTTPS with no
 *      credentials (or the one read token scripts/diagram-repositories.json
 *      names for it, when that variable is set), then fetch only the cited
 *      blobs at the stamped commits;
 *   3. run the generator's full `--cite-check` against those clones, with the
 *      sibling layout and /projects switched off, so nothing else is read;
 *   4. report every repository as FETCHED or NOT VERIFIED, with the reason.
 *
 * It never reports success for what it could not read. The verdict is
 * CITATIONS-SCHEDULED-OK only when every cited repository was fetched with
 * every stamped commit and the citation run found no warning, no unverified
 * and no unresolvable citation; otherwise CITATIONS-SCHEDULED-INCOMPLETE (a
 * repository or commit could not be fetched) or CITATIONS-SCHEDULED-FAIL (all
 * fetched, and the citations did not hold), and the exit status is 1.
 * It writes nothing in the repository: VERIFICATION.md is the local run's.
 *
 * Usage:
 *   node scripts/diagram-fetch-stamped.cjs --work DIR [--diagrams DIR] [--map FILE]
 *        [--url-template T] [--summary FILE]
 *
 *   --work DIR      scratch directory for the clones (created; reused if present)
 *   --diagrams DIR  the diagrams root (default docs/diagrams of this checkout);
 *                   VisionFlow's own stamps are looked up in DIR/../..
 *   --map FILE      repository map (default scripts/diagram-repositories.json)
 *   --url-template  clone URL; {github} is replaced by the map's owner/name
 *                   (default https://github.com/{github}.git). Tests point it
 *                   at local fixture repositories.
 *   --summary FILE  also append the report as Markdown (GITHUB_STEP_SUMMARY)
 *
 * Exit codes: 0 every citation resolved at its stamp; 1 anything less; 2 usage.
 */

const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');

const HERE = __dirname;
const GEN = path.join(HERE, 'diagram-index-gen.cjs');

function usage(msg) {
  if (msg) console.error(msg);
  console.error('Usage: node scripts/diagram-fetch-stamped.cjs --work DIR [--diagrams DIR] [--map FILE] [--url-template T] [--summary FILE]');
  process.exit(2);
}
const opt = { map: path.join(HERE, 'diagram-repositories.json'), url: 'https://github.com/{github}.git' };
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  const val = () => { const v = argv[++i]; if (!v) usage(`${a} needs a value`); return v; };
  if (a === '--work') opt.work = path.resolve(val());
  else if (a === '--map') opt.map = path.resolve(val());
  else if (a === '--diagrams') opt.diagrams = path.resolve(val());
  else if (a === '--url-template') opt.url = val();
  else if (a === '--summary') opt.summary = path.resolve(val());
  else usage(`unknown flag ${a}`);
}
if (!opt.work) usage('--work is required');
const DIAGRAMS = opt.diagrams || path.resolve(HERE, '..', 'docs/diagrams');
const REPO = path.resolve(DIAGRAMS, '..', '..');
if (!opt.url.includes('{github}')) usage('--url-template must contain {github}');
let map;
try { map = JSON.parse(fs.readFileSync(opt.map, 'utf8')).repositories; } catch (e) { usage(`cannot read the repository map ${opt.map}: ${e.message}`); }
if (!map || typeof map !== 'object') usage(`${opt.map} has no "repositories" object`);
fs.mkdirSync(opt.work, { recursive: true });

// Never lazily fetch while checking what is present: a missing object must
// read as missing, not trigger a network round trip per file.
const NOLAZY = { ...process.env, GIT_NO_LAZY_FETCH: '1', GIT_TERMINAL_PROMPT: '0' };
// `credential.helper=` empties the helper list on every call, so a credential
// configured on the machine is never used: only the token the map names, sent
// for that repository alone, or none.
function git(args, { input, env = NOLAZY, auth = [] } = {}) {
  const r = spawnSync('git', ['-c', 'credential.helper=', ...auth, ...args], { encoding: 'utf8', input, env, maxBuffer: 256 * 1024 * 1024 });
  return { ok: r.status === 0, out: (r.stdout || '').trim(), err: (r.stderr || '').trim() };
}
// The first line of git's complaint, with anything that looks like a credential removed.
const why = (s) => (s.split('\n').find((l) => l.trim()) || 'no message').replace(/[A-Za-z0-9+/=_-]{30,}/g, '[redacted]').slice(0, 200);

// ── 1. what the topics cite ─────────────────────────────────────────────────
const revFile = path.join(opt.work, 'revisions.json');
const listed = spawnSync(process.execPath, [GEN, DIAGRAMS, '--check', '--no-source-paths', '--revisions-json', revFile], { encoding: 'utf8' });
if (listed.status !== 0 || !fs.existsSync(revFile)) {
  console.error(listed.stdout + listed.stderr);
  console.error('CITATIONS-SCHEDULED-FAIL: the topics did not pass the structural check, so their citations were not enumerated');
  process.exit(1);
}
const revisions = JSON.parse(fs.readFileSync(revFile, 'utf8'));

// ── 2. fetch each repository at its stamped commits ────────────────────────
const report = [];   // { key, status: 'FETCHED' | 'NOT VERIFIED', detail }
const pairs = [];
// A repository that could not be fetched is pinned to a directory that does not
// exist, so the citation run cannot find it anywhere else (a sibling checkout).
const nowhere = path.join(opt.work, 'no-siblings');
fs.mkdirSync(nowhere, { recursive: true });
const unreachable = (key) => pairs.push(`${key}=${path.join(nowhere, key)}`);
for (const key of Object.keys(revisions).sort()) {
  const shas = Object.keys(revisions[key].revisions);
  if (key === 'visionflow') {
    const missing = shas.filter((s) => !git(['-C', REPO, 'cat-file', '-e', `${s}^{commit}`]).ok);
    report.push(missing.length
      ? { key, status: 'NOT VERIFIED', detail: `${missing.length} of ${shas.length} stamped commits are not in this checkout (unpushed, or a shallow checkout): ${missing.join(', ')}` }
      : { key, status: 'FETCHED', detail: `this checkout; ${shas.length} stamped commit(s) present` });
    continue;
  }
  const m = map[key];
  if (!m || typeof m.github !== 'string') { unreachable(key); report.push({ key, status: 'NOT VERIFIED', detail: `no remote recorded for '${key}' in ${path.basename(opt.map)}` }); continue; }
  const url = opt.url.replace('{github}', m.github);
  const auth = [];
  if (m.token && process.env[m.token]) {
    const basic = Buffer.from(`x-access-token:${process.env[m.token]}`).toString('base64');
    auth.push('-c', `http.extraHeader=Authorization: Basic ${basic}`);
  }
  const via = m.token && process.env[m.token] ? `with ${m.token}` : 'without credentials';
  const dir = path.join(opt.work, `${key}.git`);
  if (!fs.existsSync(path.join(dir, 'HEAD'))) {
    const c = git(['clone', '--quiet', '--bare', '--filter=blob:none', url, dir], { auth, env: { ...process.env, GIT_TERMINAL_PROMPT: '0' } });
    if (!c.ok) { fs.rmSync(dir, { recursive: true, force: true }); unreachable(key); report.push({ key, status: 'NOT VERIFIED', detail: `could not fetch ${m.github} ${via}: ${why(c.err)}` }); continue; }
  }
  // A stamp may be on no branch the clone fetched (a pull-request head, say);
  // ask for it by full id before calling it missing. A short id cannot be asked for.
  const missing = [], resolved = [];
  for (const s of shas) {
    let full = git(['-C', dir, 'rev-parse', '--verify', '-q', `${s}^{commit}`]);
    if (!full.ok && /^[0-9a-f]{40}$/.test(s)) {
      git(['-C', dir, 'fetch', '--quiet', '--no-tags', '--filter=blob:none', 'origin', s], { auth, env: { ...process.env, GIT_TERMINAL_PROMPT: '0' } });
      full = git(['-C', dir, 'rev-parse', '--verify', '-q', `${s}^{commit}`]);
    }
    if (full.ok) resolved.push([s, full.out]); else missing.push(s);
  }
  // The cited blobs, fetched in one request rather than one per file.
  const blobs = new Set();
  for (const [s, full] of resolved) {
    const ls = git(['-C', dir, 'ls-tree', '-r', '-z', full, '--', ...revisions[key].revisions[s]]);
    for (const rec of ls.out.split('\0').filter(Boolean)) { const [meta] = rec.split('\t'); const [, type, id] = meta.split(' '); if (type === 'blob') blobs.add(id); }
  }
  let absentBlobs = [];
  if (blobs.size) {
    // Asked for unconditionally: checking first would itself fetch each missing
    // blob one by one on a git without GIT_NO_LAZY_FETCH (before 2.44).
    const ids = [...blobs].join('\n') + '\n';
    git(['-C', dir, '-c', 'fetch.negotiationAlgorithm=noop', 'fetch', '--quiet', '--no-tags', '--no-write-fetch-head', '--recurse-submodules=no', '--filter=blob:none', '--stdin', 'origin'], { input: ids, auth, env: { ...process.env, GIT_TERMINAL_PROMPT: '0' } });
    const have = git(['-C', dir, 'cat-file', '--batch-check'], { input: ids });
    absentBlobs = have.out.split('\n').filter((l) => / missing$/.test(l)).map((l) => l.split(' ')[0]);
  }
  pairs.push(`${key}=${dir}`);
  if (missing.length) report.push({ key, status: 'NOT VERIFIED', detail: `${m.github} fetched ${via}, but ${missing.length} of ${shas.length} stamped commits are not on it: ${missing.join(', ')}` });
  else if (absentBlobs.length) report.push({ key, status: 'NOT VERIFIED', detail: `${m.github} fetched ${via}, but ${absentBlobs.length} of ${blobs.size} cited file(s) could not be fetched` });
  else report.push({ key, status: 'FETCHED', detail: `${m.github} ${via}; ${shas.length} stamped commit(s), ${blobs.size} cited file(s)` });
}

// ── 3. the full citation run, against the clones only ──────────────────────
const run = spawnSync(process.execPath, [GEN, DIAGRAMS, '--check', '--cite-check'], {
  encoding: 'utf8',
  maxBuffer: 256 * 1024 * 1024,
  env: { ...NOLAZY, DIAGRAM_REPO_ROOT: nowhere, DIAGRAM_REPO_ROOTS: pairs.join(' ') },
});
const out = run.stdout + run.stderr;
const cites = (out.match(/^citations: .*$/m) || ['citations: (no summary: the run did not reach the citation check)'])[0];
const nums = /citations: (\d+) verified at the declared revision, (\d+) unverified.*?, (\d+) unresolvable/.exec(cites);
const warn = Number((out.match(/^cite-check: (\d+) warning/m) || [0, -1])[1]);

// ── 4. the report ───────────────────────────────────────────────────────────
const notVerified = report.filter((r) => r.status !== 'FETCHED');
const clean = run.status === 0 && nums && Number(nums[2]) === 0 && Number(nums[3]) === 0 && warn === 0;
const verdict = notVerified.length ? 'CITATIONS-SCHEDULED-INCOMPLETE' : clean ? 'CITATIONS-SCHEDULED-OK' : 'CITATIONS-SCHEDULED-FAIL';
const lines = [];
lines.push(`repositories: ${report.length} cited (VisionFlow included), ${report.length - notVerified.length} fetched at every stamped commit, ${notVerified.length} NOT VERIFIED`);
for (const r of report) lines.push(`  ${r.status === 'FETCHED' ? 'FETCHED     ' : 'NOT VERIFIED'} ${r.key}: ${r.detail}`);
lines.push(cites);
lines.push(`cite-check: ${warn < 0 ? 'no' : warn} warning(s); generator exit ${run.status}`);
if (notVerified.length) lines.push(`Citations into the ${notVerified.length} NOT VERIFIED repositor${notVerified.length === 1 ? 'y were' : 'ies were'} not checked by this run; they count as unresolvable above, never as verified.`);
lines.push(verdict);
console.log(lines.join('\n'));
if (!clean) {
  // The generator's own diagnostics, capped: enough to act on, not the whole corpus.
  const diag = out.split('\n').filter((l) => /^\s+[!-] /.test(l));
  if (diag.length) console.log(`\nfirst ${Math.min(diag.length, 200)} of ${diag.length} diagnostic line(s):\n${diag.slice(0, 200).join('\n')}`);
}
if (opt.summary) {
  const md = ['## Scheduled citation resolution', '', `**${verdict}**`, '', '| Repository | Status | Detail |', '|---|---|---|'];
  for (const r of report) md.push(`| ${r.key} | ${r.status} | ${r.detail.replace(/\|/g, '\\|')} |`);
  md.push('', `\`${cites}\``, '');
  fs.appendFileSync(opt.summary, md.join('\n') + '\n');
}
process.exit(verdict === 'CITATIONS-SCHEDULED-OK' ? 0 : 1);
