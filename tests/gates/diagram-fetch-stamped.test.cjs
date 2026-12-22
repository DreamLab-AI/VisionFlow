'use strict';
// The scheduled citation job (scripts/diagram-fetch-stamped.cjs) must never
// report success for what it could not read. Fixture repositories stand in for
// GitHub (file:// URLs, with the partial-clone settings GitHub has), and each
// way a repository can be unreadable is driven through it:
//   - every repository fetched and every citation holding: OK, exit 0;
//   - a repository that cannot be fetched: NOT VERIFIED, INCOMPLETE, exit 1,
//     and its citations counted unresolvable, never verified;
//   - a stamp that is not on the remote: NOT VERIFIED;
//   - a repository with no recorded remote: NOT VERIFIED;
//   - everything fetched but a citation wrong: FAIL, exit 1.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const SCRIPT = path.resolve(__dirname, '../../scripts/diagram-fetch-stamped.cjs');
const base = fs.mkdtempSync(path.join(os.tmpdir(), 'visionflow-fetch-stamped-'));
const ID = ['-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', '-c', 'commit.gpgsign=false'];
function git(dir, ...args) {
  const r = spawnSync('git', ['-C', dir, ...args], { encoding: 'utf8' });
  assert.equal(r.status, 0, `git ${args.join(' ')}: ${r.stderr}`);
  return r.stdout.trim();
}
function remoteRepo(name, files) {
  const dir = path.join(base, 'remotes/fx', name);
  for (const [rel, body] of Object.entries(files)) { fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true }); fs.writeFileSync(path.join(dir, rel), body); }
  git(dir, 'init', '-q');
  git(dir, 'config', 'uploadpack.allowFilter', 'true');
  git(dir, 'config', 'uploadpack.allowAnySHA1InWant', 'true');
  git(dir, 'add', '.');
  git(dir, ...ID, 'commit', '-qm', 'reference bytes');
  return git(dir, 'rev-parse', 'HEAD');
}
try {
  const vcSha = remoteRepo('project', { 'src/lib.rs': 'pub fn a() {}\npub fn b() {}\n', 'src/unrelated.rs': 'x\n' });
  const omSha = remoteRepo('ontomark', { 'src/a.rs': 'fn one() {}\n' });
  const root = path.join(base, 'VisionFlow/docs/diagrams');
  const topic = (area, id, src, cite, sha) => {
    fs.mkdirSync(path.join(root, area), { recursive: true });
    fs.writeFileSync(path.join(root, area, '01-fixture.md'), `---\nid: ${id}\ntitle: Fixture\narea: ${area}\ngoverning: []\nadrs: []\nsources: [${src}]\nverified_commit: ${sha}\n---\n## ${id}.1 Shape\n\x60\x60\x60mermaid\nflowchart TB\n    A["${cite}"] --> B["Evidence"]\n\x60\x60\x60\n`);
  };
  topic('visionclaw', 'VC-01', '../project/src/lib.rs', 'lib.rs:2', vcSha);
  topic('ontomark', 'OM-01', '../ontomark/src/a.rs', 'a.rs:1', omSha);
  const mapFile = path.join(base, 'map.json');
  const writeMap = (repos) => fs.writeFileSync(mapFile, JSON.stringify({ repositories: repos }));
  writeMap({ visionclaw: { github: 'fx/project' }, ontomark: { github: 'fx/ontomark' } });
  let n = 0;
  const run = () => {
    const summary = path.join(base, `summary-${++n}.md`);
    const r = spawnSync(process.execPath, [SCRIPT, '--work', path.join(base, `work-${n}`), '--diagrams', root, '--map', mapFile, '--url-template', `file://${base}/remotes/{github}`, '--summary', summary], { encoding: 'utf8' });
    return { ...r, all: r.stdout + r.stderr, summary: fs.existsSync(summary) ? fs.readFileSync(summary, 'utf8') : '' };
  };

  const ok = run();
  assert.equal(ok.status, 0, 'every repository fetched and every citation holding must pass: ' + ok.all);
  assert.match(ok.stdout, /^CITATIONS-SCHEDULED-OK$/m);
  assert.match(ok.stdout, /FETCHED +visionclaw: fx\/project without credentials; 1 stamped commit\(s\), 1 cited file\(s\)/, ok.stdout);
  assert.match(ok.stdout, /citations: 2 verified at the declared revision, 0 unverified \(working-tree fallback\), 0 unresolvable/, ok.stdout);
  assert.match(ok.summary, /\*\*CITATIONS-SCHEDULED-OK\*\*/, 'the step summary must carry the verdict');
  // Only the cited blob is fetched, not the repository's other files.
  const unrelated = git(path.join(base, 'remotes/fx/project'), 'rev-parse', 'HEAD:src/unrelated.rs');
  const cited = git(path.join(base, 'remotes/fx/project'), 'rev-parse', 'HEAD:src/lib.rs');
  const missingObjects = git(path.join(base, 'work-1/visionclaw.git'), 'rev-list', '--objects', '--missing=print', '--all');
  assert.ok(missingObjects.includes(`?${unrelated}`), 'an uncited file is not fetched: ' + missingObjects);
  assert.ok(!missingObjects.includes(`?${cited}`), 'the cited file is fetched');

  writeMap({ visionclaw: { github: 'fx/project' }, ontomark: { github: 'fx/no-such-repository' } });
  const gone = run();
  assert.equal(gone.status, 1, 'a repository that cannot be fetched must not pass: ' + gone.all);
  assert.match(gone.stdout, /^CITATIONS-SCHEDULED-INCOMPLETE$/m);
  assert.match(gone.stdout, /NOT VERIFIED ontomark: could not fetch fx\/no-such-repository without credentials/, gone.stdout);
  assert.match(gone.stdout, /citations: 1 verified at the declared revision, 0 unverified \(working-tree fallback\), 1 unresolvable/, 'its citation is unresolvable, never verified: ' + gone.stdout);
  assert.match(gone.summary, /\| ontomark \| NOT VERIFIED \|/);

  writeMap({ visionclaw: { github: 'fx/project' } });
  const unmapped = run();
  assert.equal(unmapped.status, 1);
  assert.match(unmapped.stdout, /NOT VERIFIED ontomark: no remote recorded for 'ontomark' in map\.json/, unmapped.stdout);

  writeMap({ visionclaw: { github: 'fx/project' }, ontomark: { github: 'fx/ontomark' } });
  // A stamp made in a clone and never pushed.
  const local = path.join(base, 'local-ontomark');
  spawnSync('git', ['clone', '-q', path.join(base, 'remotes/fx/ontomark'), local]);
  fs.writeFileSync(path.join(local, 'src/a.rs'), 'fn one() {}\nfn two() {}\n');
  git(local, ...ID, 'commit', '-qam', 'unpushed');
  const unpushed = git(local, 'rev-parse', 'HEAD');
  topic('ontomark', 'OM-01', '../ontomark/src/a.rs', 'a.rs:2', unpushed);
  const notOnRemote = run();
  assert.equal(notOnRemote.status, 1, 'a stamp missing from the remote must not pass: ' + notOnRemote.all);
  assert.match(notOnRemote.stdout, new RegExp(`NOT VERIFIED ontomark: fx/ontomark fetched without credentials, but 1 of 1 stamped commits are not on it: ${unpushed}`), notOnRemote.stdout);
  assert.match(notOnRemote.stdout, /^CITATIONS-SCHEDULED-INCOMPLETE$/m);

  topic('ontomark', 'OM-01', '../ontomark/src/a.rs', 'a.rs:9', omSha);
  const wrong = run();
  assert.equal(wrong.status, 1, 'a citation past the end of its file must fail: ' + wrong.all);
  assert.match(wrong.stdout, /^CITATIONS-SCHEDULED-FAIL$/m, wrong.stdout);
  assert.match(wrong.stdout, /a\.rs:9 past EOF/, 'the diagnostic must be shown: ' + wrong.stdout);

  assert.equal(spawnSync(process.execPath, [SCRIPT]).status, 2, '--work is required');
  console.log('DIAGRAM-FETCH-STAMPED-TEST-OK');
} finally {
  fs.rmSync(base, { recursive: true, force: true });
}
