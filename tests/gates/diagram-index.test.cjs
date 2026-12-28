'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const base = fs.mkdtempSync(path.join(os.tmpdir(), 'visionflow-diagram-index-'));
try {
  const root = path.join(base, 'docs/diagrams');
  for (const [area, id, adrs] of [['visionflow', 'VF-01', 'ADR-2002'], ['agentbox', 'AB-01', 'ADR-2002'], ['estate', 'ES-01', 'ADR-2002, agentbox:ADR-2003']]) {
    const dir = path.join(root, area);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, '01-fixture.md'), `---\nid: ${id}\ntitle: Test\narea: ${area}\ngoverning: []\nadrs: [${adrs}]\nsources: []\nverified_commit: abc1234\n---\n## ${id}.1 Test\n\x60\x60\x60mermaid\nflowchart TB\n    A["Source"] --> B["Evidence"]\n\x60\x60\x60\n`);
  }
  const foreign = path.join(root, 'agentbox/01-fixture.md');
  const original = fs.readFileSync(foreign, 'utf8');
  fs.writeFileSync(foreign, original.replace('governing: []', 'governing: [../project/agentbox/docs/design.md#boot]'));
  const result = spawnSync(process.execPath, ['scripts/diagram-index-gen.cjs', root, '--no-source-paths'], { encoding: 'utf8' });
  assert.equal(result.status, 0, result.stdout + result.stderr);
  const coverage = fs.readFileSync(path.join(root, 'COVERAGE.md'), 'utf8');
  for (const key of ['visionflow:ADR-2002', 'agentbox:ADR-2002', 'estate-unresolved:ADR-2002', 'agentbox:ADR-2003']) assert.ok(coverage.includes(`| ${key} |`), key);
  assert.ok(!coverage.includes('| ADR-2002 |'), 'must not collapse unrelated decisions');
  assert.ok(coverage.includes('declared source revisions:'));
  assert.ok(!coverage.includes('verified against commits:'));
  assert.ok(fs.readFileSync(path.join(root, 'README.md'), 'utf8').includes('diagram-index-gen.cjs'));
  const pinned = 'https://github.com/DreamLab-AI/agentbox/blob/abc1234/docs/design.md';
  assert.ok(coverage.includes(pinned));
  assert.ok(fs.readFileSync(path.join(root, 'README.md'), 'utf8').includes(pinned + '#boot'));
  fs.writeFileSync(foreign, original);
  const fixture = path.join(root, 'visionflow/01-fixture.md');
  fs.writeFileSync(path.join(base, 'fixture.js'), 'const answer = 42;\n');
  const source = fs.readFileSync(fixture, 'utf8').replace('sources: []', 'sources: [fixture.js]');
  fs.writeFileSync(fixture, source.replace('Source', 'fixture.js:999'));
  const run = (...flags) => spawnSync(process.execPath, ['scripts/diagram-index-gen.cjs', root, '--check', ...flags], { encoding: 'utf8' });
  assert.equal(run('--cite-check').status, 0, 'legacy advisory mode remains advisory');
  assert.equal(run('--strict-citations').status, 1, 'strict gate must reject a past-EOF citation');
  assert.equal(run('--strict-citations', '--no-source-paths').status, 2, 'cannot waive source access in strict mode');
  fs.writeFileSync(fixture, source.replace('Source', 'fixture.js:2-1'));
  const reversed = run('--strict-citations');
  assert.equal(reversed.status, 1);
  assert.match(reversed.stderr, /is a reversed range/);
  fs.writeFileSync(fixture, source.replace('Source', 'fixture.js:1'));
  // A citation whose declared revision cannot be resolved is READ FROM THE
  // WORKING TREE. It used to pass silently, which is how a corpus could report
  // zero warnings while a slice of it had never been checked against any commit.
  // Strict mode must now refuse it, and say why.
  const unresolved = run('--strict-citations');
  assert.equal(unresolved.status, 1, 'an unresolvable declared revision must not pass strict mode');
  assert.ok(/unverified/.test(unresolved.stdout + unresolved.stderr), 'the refusal must name the citation as unverified');
  assert.ok(/citations: \d+ verified at the declared revision/.test(unresolved.stdout), 'a run must state what it verified');
  const git = (...args) => {
    const result = spawnSync('git', ['-C', base, ...args], { encoding: 'utf8' });
    assert.equal(result.status, 0, result.stderr);
    return result.stdout.trim();
  };
  git('init', '-q');
  git('add', 'fixture.js');
  git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', '-c', 'commit.gpgsign=false', 'commit', '-qm', 'reference bytes');
  const revision = git('rev-parse', 'HEAD');
  fs.writeFileSync(fixture, source.replace('abc1234', revision).replace('Source', 'fixture.js:1'));
  fs.writeFileSync(path.join(base, 'fixture.js'), '\n');
  assert.equal(run('--strict-citations').status, 0, 'declared revision mode retains historical source semantics');
  assert.equal(run('--strict-citations', '--worktree-citations').status, 1, 'current-byte mode must detect drift from the declared revision');

  git('rm', '-f', 'fixture.js');
  git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', '-c', 'commit.gpgsign=false', 'commit', '-qm', 'delete historical source');
  const afterDeletion = git('rev-parse', 'HEAD');
  const frozen = source.replace('abc1234', afterDeletion)
    .replace('Source', 'fixture.js:1')
    .replace('## VF-01.1 Test', `## VF-01.1 Test\n\n> **Superseded** by VF-01.2 at ${afterDeletion.slice(0, 7)} (frozen at ${revision.slice(0, 7)}).\n`)
    + '\n## VF-01.2 Successor\n\x60\x60\x60mermaid\nflowchart TB\n    A["Source removed"]\n\x60\x60\x60\n';
  fs.writeFileSync(fixture, frozen);
  const frozenResult = run('--strict-citations');
  assert.equal(frozenResult.status, 0, frozenResult.stdout + frozenResult.stderr);
  fs.writeFileSync(fixture, frozen.replace('Source removed', 'fixture.js:1'));
  assert.equal(run('--strict-citations').status, 1, 'an active panel must still cite the topic revision');

  // ── the citation allowlist ─────────────────────────────────────────────────
  // Some citations can never resolve at a declared revision because the file
  // exists in no commit (a gitignored build artefact is the live case). Those are
  // waived BY NAME, counted apart from what was verified, and printed as
  // allowlisted. Anything unverifiable and not named must still fail, or the
  // waiver has quietly become a blanket one.
  fs.writeFileSync(path.join(base, 'fixture.js'), 'const answer = 42;\n');
  const allowlistFile = path.join(root, 'citation-allowlist.json');
  const writeAllow = (allow) => fs.writeFileSync(allowlistFile, JSON.stringify({ allow }, null, 2));
  const reason = 'fixture: gitignored artefact, exists in no commit';
  // Both topics now cite fixture.js at a revision that does not contain it: VF-01
  // declares a sha git cannot resolve, AB-01 a sha that does not cover its repo.
  const abFixture = path.join(root, 'agentbox/01-fixture.md');
  fs.writeFileSync(fixture, source.replace('Source', 'fixture.js:1'));
  fs.writeFileSync(abFixture, fs.readFileSync(abFixture, 'utf8').replace('sources: []', 'sources: [fixture.js]').replace('Source', 'fixture.js:1'));

  writeAllow([{ topic: 'VF-01', diagram: 'VF-01.1', path: 'fixture.js', line: 1, reason }]);
  const partly = run('--strict-citations');
  const partlyOut = partly.stdout + partly.stderr;
  assert.equal(partly.status, 1, 'an unverifiable citation that is not allowlisted must still fail strict mode');
  assert.ok(/AB-01\.1/.test(partlyOut), 'the refusal must name the citation that is not allowlisted');
  assert.ok(!/VF-01\.1 — fixture\.js:1 was read from the working tree/.test(partlyOut), 'an allowlisted citation must not be reported as a failure');

  writeAllow([
    { topic: 'VF-01', diagram: 'VF-01.1', path: 'fixture.js', line: 1, reason },
    { topic: 'AB-01', diagram: 'AB-01.1', path: 'fixture.js', line: 1, reason },
  ]);
  const allowed = run('--strict-citations');
  assert.equal(allowed.status, 0, 'an allowlisted unverifiable citation must pass strict mode');
  assert.ok(/citations: \d+ verified at the declared revision, \d+ unverified \(working-tree fallback\), \d+ unresolvable, 2 allowlisted \(unverifiable\)/.test(allowed.stdout),
    'the counts line must carry the allowlisted total, apart from the verified one');
  assert.ok(/fixture\.js:1 allowlisted \(unverifiable\): fixture: gitignored artefact/.test(allowed.stdout),
    'each allowlisted citation must be printed with its reason');

  // A waiver that matches nothing has outlived the citation it was written for.
  writeAllow([
    { topic: 'VF-01', diagram: 'VF-01.1', path: 'fixture.js', line: 1, reason },
    { topic: 'AB-01', diagram: 'AB-01.1', path: 'fixture.js', line: 1, reason },
    { topic: 'VF-01', diagram: 'VF-01.1', path: 'fixture.js', line: 42, reason },
  ]);
  const stale = run('--strict-citations');
  assert.equal(stale.status, 1, 'a stale allowlist entry must fail the run rather than broaden silently');
  assert.ok(/matched no citation — it is stale/.test(stale.stdout + stale.stderr), 'the refusal must say the entry is stale');

  // An entry covers exactly the citation it names. Naming the wrong line must not
  // waive the right one, or `line` is decoration and the entry is a file-wide waiver.
  writeAllow([
    { topic: 'VF-01', diagram: 'VF-01.1', path: 'fixture.js', line: 42, reason },
    { topic: 'AB-01', diagram: 'AB-01.1', path: 'fixture.js', line: 1, reason },
  ]);
  const wrongLine = run('--strict-citations');
  assert.equal(wrongLine.status, 1, 'an entry for another line must not waive this citation');
  assert.ok(/VF-01\.1 — fixture\.js:1 was read from the working tree/.test(wrongLine.stdout + wrongLine.stderr),
    'the citation the allowlist did not name must still be refused as unverified');

  // An entry may omit diagram and line to cover a whole topic, but a topic-wide
  // entry must never reach into another topic that happens to cite the same path.
  writeAllow([{ topic: 'VF-01', path: 'fixture.js', reason }]);
  const topicWide = run('--strict-citations');
  const topicWideOut = topicWide.stdout + topicWide.stderr;
  assert.equal(topicWide.status, 1, 'a topic-wide entry must not waive a citation in another topic');
  assert.ok(/AB-01\.1 — fixture\.js:1 was read from the working tree/.test(topicWideOut), 'the other topic must still be refused');
  assert.ok(!/VF-01\.1 — fixture\.js:1 was read from the working tree/.test(topicWideOut), 'a topic-wide entry must waive its own topic');

  // Granularity below the topic needs a second diagram citing a second file, or
  // `diagram` and `path` are decoration: with one diagram and one path in the
  // tree, every entry that matches the topic matches the only citation there is.
  fs.writeFileSync(path.join(base, 'fixture2.js'), 'const other = 7;\n');
  fs.writeFileSync(fixture, source.replace('Source', 'fixture.js:1').replace('sources: [fixture.js]', 'sources: [fixture.js, fixture2.js]')
    + `\n## VF-01.2 Second\n\x60\x60\x60mermaid\nflowchart TB\n    C["fixture2.js:1"] --> D["Evidence"]\n\x60\x60\x60\n`);

  writeAllow([
    { topic: 'VF-01', path: 'fixture.js', reason },
    { topic: 'AB-01', diagram: 'AB-01.1', path: 'fixture.js', line: 1, reason },
  ]);
  const otherPath = run('--strict-citations');
  assert.equal(otherPath.status, 1, 'an entry naming one file must not waive a citation of another');
  assert.ok(/VF-01\.2 — fixture2\.js:1 was read from the working tree/.test(otherPath.stdout + otherPath.stderr),
    'the file the allowlist did not name must still be refused');

  writeAllow([
    { topic: 'VF-01', diagram: 'VF-01.1', path: 'fixture.js', line: 1, reason },
    { topic: 'VF-01', diagram: 'VF-01.1', path: 'fixture2.js', line: 1, reason },
    { topic: 'AB-01', diagram: 'AB-01.1', path: 'fixture.js', line: 1, reason },
  ]);
  const wrongDiagram = run('--strict-citations');
  assert.equal(wrongDiagram.status, 1, 'an entry naming the wrong diagram must not waive the citation');
  assert.ok(/allow\[1\][^\n]*matched no citation — it is stale/.test(wrongDiagram.stdout + wrongDiagram.stderr),
    'the misdirected entry must be reported as stale, not silently applied elsewhere');

  writeAllow([{ topic: 'ZZ-99', path: 'fixture.js', reason }]);
  assert.equal(run('--strict-citations').status, 1, 'an allowlist entry naming a topic outside the tree must fail');
  fs.writeFileSync(allowlistFile, '{ not json');
  assert.equal(run('--no-source-paths').status, 1, 'a malformed allowlist must fail even without source access');

  // ── the hosted-runner freshness gate ───────────────────────────────────────
  // The runner cannot resolve cross-repository revisions, so it cannot repeat the
  // citation check. It asserts instead that VERIFICATION.md was written against
  // the revisions the tree declares NOW — the case a re-stamp without a re-resolve
  // would otherwise slip through.
  writeAllow([
    { topic: 'VF-01', diagram: 'VF-01.1', path: 'fixture.js', line: 1, reason },
    { topic: 'VF-01', diagram: 'VF-01.2', path: 'fixture2.js', line: 1, reason },
    { topic: 'AB-01', diagram: 'AB-01.1', path: 'fixture.js', line: 1, reason },
  ]);
  assert.equal(run('--strict-citations').status, 0, 'the allowlisted tree must be green before freshness is judged');
  const fresh = run('--no-source-paths', '--check-verification');
  assert.equal(fresh.status, 0, 'a VERIFICATION.md just written must read as fresh');
  assert.ok(/verification: record matches — 3 topic citation set\(s\)/.test(fresh.stdout), 'a fresh run must say what it matched: ' + fresh.stdout);
  assert.ok(/verification: 0 citations recorded as verified on \d{4}-\d{2}-\d{2} against 0 repositories; CI checks that the record matches the citations and does not re-resolve them\./.test(fresh.stdout), 'the runner must say it does not re-resolve: ' + fresh.stdout);
  assert.ok(/allowlist: 3 well-formed entries/.test(fresh.stdout), 'the runner must report the allowlist it validated');
  fs.writeFileSync(fixture, fs.readFileSync(fixture, 'utf8').replace('verified_commit: abc1234', 'verified_commit: def5678'));
  const restamped = run('--no-source-paths', '--check-verification');
  assert.equal(restamped.status, 1, 'a re-stamped topic must invalidate VERIFICATION.md');
  assert.ok(/VERIFICATION\.md is stale/.test(restamped.stdout + restamped.stderr), 'the refusal must name VERIFICATION.md as stale');

  // ── narrative areas ────────────────────────────────────────────────────────
  // An area imported in the skill dialect keeps its prose, so the prose limit is
  // waived there; in exchange every `path:line` in that prose is cite-checked,
  // or a green run would count the diagrams and silently skip the narrative.
  {
    const nbase = fs.mkdtempSync(path.join(os.tmpdir(), 'visionflow-diagram-narrative-'));
    try {
      const nroot = path.join(nbase, 'docs/diagrams');
      const ngit = (...args) => {
        const r = spawnSync('git', ['-C', nbase, ...args], { encoding: 'utf8' });
        assert.equal(r.status, 0, r.stderr);
        return r.stdout.trim();
      };
      fs.writeFileSync(path.join(nbase, 'fixture.js'), 'const a = 1;\nconst b = 2;\n');
      ngit('init', '-q');
      ngit('add', 'fixture.js');
      ngit('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', '-c', 'commit.gpgsign=false', 'commit', '-qm', 'reference bytes');
      const sha = ngit('rev-parse', 'HEAD');
      const topic = (area, id, prose) => `---\nid: ${id}\ntitle: Narrative\narea: ${area}\ngoverning: []\nadrs: []\nsources: [fixture.js]\nverified_commit: {visionflow: ${sha}}\n---\n## For developers\n\n${prose}\n\n## ${id}.1 Shape\n\x60\x60\x60mermaid\nflowchart TB\n    A["fixture.js:1"] --> B["Evidence"]\n\x60\x60\x60\n`;
      const long = ['The first line names `fixture.js:1` and continues at :2.', 'Line two.', 'Line three.', 'Line four.', 'Line five.'].join('\n');
      const write = (area, id, prose) => {
        fs.mkdirSync(path.join(nroot, area), { recursive: true });
        fs.writeFileSync(path.join(nroot, area, '01-narrative.md'), topic(area, id, prose));
      };
      const nrun = (...flags) => spawnSync(process.execPath, ['scripts/diagram-index-gen.cjs', nroot, '--check', ...flags], { encoding: 'utf8' });
      write('sealmap', 'SM-01', long);
      fs.writeFileSync(path.join(nroot, 'sealmap', 'DECISIONS-TIMELINE.md'), '# Decisions timeline\n\nHand-written, no frontmatter.\n');
      const good = nrun('--strict-citations');
      assert.equal(good.status, 0, 'a narrative topic with resolving prose citations must pass strict mode: ' + good.stdout + good.stderr);
      assert.ok(/citations: 3 verified/.test(good.stdout), 'prose citations must be counted with the diagram ones: ' + good.stdout);
      write('sealmap', 'SM-01', long.replace('`fixture.js:1`', '`fixture.js:99`'));
      const dead = nrun('--strict-citations');
      assert.equal(dead.status, 1, 'a dead citation in narrative prose must fail strict mode');
      assert.ok(/SM-01\.prose@L\d+ — fixture\.js:99 past EOF/.test(dead.stdout + dead.stderr), 'the refusal must locate the prose citation');
      write('sealmap', 'SM-01', 'A range across code spans, `fixture.js:1`-`9`.');
      assert.equal(nrun('--strict-citations').status, 1, 'a range split across code spans must be checked at both ends');
      write('sealmap', 'SM-01', 'Cites `fixture.js:1`.\n\nA new paragraph continues at :2 with no path of its own.');
      const bare = nrun('--strict-citations');
      assert.equal(bare.status, 1, 'a bare :N must not borrow a path from another paragraph');
      assert.ok(/bare :2 has no path/.test(bare.stdout + bare.stderr), 'the refusal must name the orphaned bare ref');
      fs.rmSync(path.join(nroot, 'sealmap'), { recursive: true });
      write('visionflow', 'VF-01', long);
      const limited = nrun('--no-source-paths');
      assert.equal(limited.status, 1, 'a diagrams-only area must keep the prose limit');
      assert.ok(/this tree is diagrams-only/.test(limited.stdout + limited.stderr), 'the refusal must cite the prose limit');
    } finally {
      fs.rmSync(nbase, { recursive: true, force: true });
    }
  }

  // ── where sibling repositories are checked out ─────────────────────────────
  // Topics spell a path into another repository as a sibling (`../project/…`).
  // The old layout puts that sibling beside VisionFlow; a Stratum workspace keeps
  // checkouts under /projects, with VisionClaw as AR-AI-Knowledge-Graph. Both
  // must verify the same citation, spelt the same way.
  {
    const { createRepoLocator } = require('../../scripts/lib/diagram-repo-roots.cjs');
    const prefixes = [
      { key: 'agentbox', prefix: '../project/agentbox/' },
      { key: 'codescape', prefix: '../codescape/' },
      { key: 'visionclaw', prefix: '../project/' },
      { key: 'visionflow', prefix: '' },
    ];
    const has = (...dirs) => (p) => dirs.includes(p);
    let loc = createRepoLocator({ repoRoot: '/w/wt/VF', prefixes, env: {}, exists: has('/projects/AR-AI-Knowledge-Graph') });
    assert.equal(loc.physical('../project/src/a.rs'), '/projects/AR-AI-Knowledge-Graph/src/a.rs', '/projects is auto-detected when the sibling is absent');
    assert.equal(loc.physical('../project/agentbox/x.nix'), '/projects/AR-AI-Knowledge-Graph/agentbox/x.nix', 'a nested repository follows its parent');
    assert.equal(loc.physical('docs/a.md'), '/w/wt/VF/docs/a.md', 'a VisionFlow path is untouched');
    loc = createRepoLocator({ repoRoot: '/w/wt/VF', prefixes, env: {}, exists: has('/w/wt/project', '/projects/AR-AI-Knowledge-Graph') });
    assert.equal(loc.physical('../project/src/a.rs'), '/w/wt/project/src/a.rs', 'the sibling layout wins when it is present');
    loc = createRepoLocator({ repoRoot: '/w/wt/VF', prefixes, env: { DIAGRAM_REPO_ROOT: '/ws' }, exists: has('/projects/AR-AI-Knowledge-Graph') });
    assert.equal(loc.sibling('project').present, false, 'DIAGRAM_REPO_ROOT replaces the /projects auto-detection');
    loc = createRepoLocator({ repoRoot: '/w/wt/VF', prefixes, env: { DIAGRAM_REPO_ROOTS: 'agentbox=/old/agentbox, project=/vc' }, exists: has('/vc', '/old/agentbox') });
    assert.equal(loc.physical('../project/agentbox/x.nix'), '/old/agentbox/x.nix', 'a key pair overrides a nested repository');
    assert.equal(loc.physical('../project/src/a.rs'), '/vc/src/a.rs', 'a sibling pair overrides the layout');
    loc = createRepoLocator({ repoRoot: '/w/wt/VF', prefixes, env: {}, exists: has('/projects/AR-AI-Knowledge-Graph/codescape') });
    assert.equal(loc.physical('../codescape/src/x.rs'), '/projects/AR-AI-Knowledge-Graph/codescape/src/x.rs', 'codescape is found as VisionClaw\'s submodule');
    assert.throws(() => createRepoLocator({ repoRoot: '/w/wt/VF', prefixes, env: { DIAGRAM_REPO_ROOTS: 'projcet=/vc' } }), /neither a sibling name/, 'a mistyped name is refused');
    assert.throws(() => createRepoLocator({ repoRoot: '/w/wt/VF', prefixes, env: { DIAGRAM_REPO_ROOTS: 'project' } }), /not a name=path pair/);

    const lbase = fs.mkdtempSync(path.join(os.tmpdir(), 'visionflow-diagram-layout-'));
    try {
      const commitRepo = (dir) => {
        fs.mkdirSync(path.join(dir, 'src'), { recursive: true });
        fs.writeFileSync(path.join(dir, 'src/lib.rs'), 'pub fn a() {}\npub fn b() {}\n');
        const g = (...args) => { const r = spawnSync('git', ['-C', dir, ...args], { encoding: 'utf8' }); assert.equal(r.status, 0, r.stderr); return r.stdout.trim(); };
        g('init', '-q'); g('add', '.');
        g('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', '-c', 'commit.gpgsign=false', 'commit', '-qm', 'reference bytes');
        return g('rev-parse', 'HEAD');
      };
      const writeTopic = (vf, sha) => {
        const dir = path.join(vf, 'docs/diagrams/visionclaw');
        fs.mkdirSync(dir, { recursive: true });
        fs.writeFileSync(path.join(dir, '01-layout.md'), `---\nid: VC-01\ntitle: Layout\narea: visionclaw\ngoverning: []\nadrs: []\nsources: [../project/src/lib.rs]\nverified_commit: ${sha}\n---\n## VC-01.1 Shape\n\x60\x60\x60mermaid\nflowchart TB\n    A["lib.rs:2"] --> B["Evidence"]\n\x60\x60\x60\n`);
        return path.join(vf, 'docs/diagrams');
      };
      const clean = { ...process.env };
      delete clean.DIAGRAM_REPO_ROOT; delete clean.DIAGRAM_REPO_ROOTS;
      const lrun = (dir, env, ...flags) => spawnSync(process.execPath, ['scripts/diagram-index-gen.cjs', dir, '--check', ...flags], { encoding: 'utf8', env: { ...clean, ...env } });
      const empty = path.join(lbase, 'empty');
      fs.mkdirSync(empty);

      // Old layout: VisionClaw checked out as `project` beside VisionFlow.
      const oldSha = commitRepo(path.join(lbase, 'old/project'));
      const oldRoot = writeTopic(path.join(lbase, 'old/VisionFlow'), oldSha);
      const old = lrun(oldRoot, {}, '--strict-citations');
      assert.equal(old.status, 0, 'the sibling layout must keep working unchanged: ' + old.stdout + old.stderr);
      assert.ok(/citations: 1 verified at the declared revision, 0 unverified/.test(old.stdout), 'the sibling citation must be verified at its revision: ' + old.stdout);
      assert.ok(/visionclaw: .*old\/project \(sibling\)/.test(old.stdout), 'the run must say where it found the repository: ' + old.stdout);

      // Stratum layout: checkouts under one root, VisionClaw renamed, nothing beside VisionFlow.
      const ws = path.join(lbase, 'projects');
      const newSha = commitRepo(path.join(ws, 'AR-AI-Knowledge-Graph'));
      const newRoot = writeTopic(path.join(lbase, 'wt/VisionFlow-task'), newSha);
      const viaRoot = lrun(newRoot, { DIAGRAM_REPO_ROOT: ws }, '--strict-citations');
      assert.equal(viaRoot.status, 0, 'a workspace root with the VisionClaw alias must verify: ' + viaRoot.stdout + viaRoot.stderr);
      assert.ok(/citations: 1 verified/.test(viaRoot.stdout));
      assert.ok(/visionclaw: .*AR-AI-Knowledge-Graph \(DIAGRAM_REPO_ROOT, as AR-AI-Knowledge-Graph\)/.test(viaRoot.stdout), 'the alias used must be named: ' + viaRoot.stdout);
      const viaPair = lrun(newRoot, { DIAGRAM_REPO_ROOT: empty, DIAGRAM_REPO_ROOTS: `project=${path.join(ws, 'AR-AI-Knowledge-Graph')}` }, '--strict-citations');
      assert.equal(viaPair.status, 0, 'an explicit name=path pair must verify: ' + viaPair.stdout + viaPair.stderr);
      const viaKey = lrun(newRoot, { DIAGRAM_REPO_ROOT: empty, DIAGRAM_REPO_ROOTS: `visionclaw=${path.join(ws, 'AR-AI-Knowledge-Graph')}` }, '--strict-citations');
      assert.equal(viaKey.status, 0, 'a repository key may stand for its sibling name: ' + viaKey.stdout + viaKey.stderr);
      const nowhere = lrun(newRoot, { DIAGRAM_REPO_ROOT: empty });
      assert.equal(nowhere.status, 1, 'a repository found nowhere must still fail the existence check');
      assert.ok(/source path does not exist: \.\.\/project\/src\/lib\.rs/.test(nowhere.stderr), 'the path keeps its corpus spelling: ' + nowhere.stderr);
      const typo = lrun(newRoot, { DIAGRAM_REPO_ROOTS: 'projcet=/nowhere' });
      assert.equal(typo.status, 2, 'a malformed DIAGRAM_REPO_ROOTS is a usage error');

      // ── a partial checkout must not rewrite VERIFICATION.md ───────────────
      // An advisory --cite-check on a machine missing a repository used to
      // rewrite the record with degraded counts, and --check-verification still
      // called it fresh. A run that cannot reach every declared repository now
      // refuses to write it, unless a partial record is asked for by name, and
      // such a record says so and can never pass the freshness gate.
      const vfile = path.join(newRoot, 'VERIFICATION.md');
      const sentinel = 'committed record, must survive a partial run\n';
      fs.writeFileSync(vfile, sentinel);
      const partial = lrun(newRoot, { DIAGRAM_REPO_ROOT: empty }, '--cite-check');
      assert.equal(fs.readFileSync(vfile, 'utf8'), sentinel, 'a run missing a repository must not rewrite VERIFICATION.md');
      assert.ok(/VERIFICATION\.md not written: 1 declared repository absent: visionclaw \(1 topic\)/.test(partial.stdout), 'the refusal must name the absent repository: ' + partial.stdout);
      assert.ok(/--partial-verification/.test(partial.stdout), 'the refusal must name the flag that records a partial run');
      assert.equal(lrun(newRoot, { DIAGRAM_REPO_ROOT: empty }, '--partial-verification').status, 2, '--partial-verification without a citation run is a usage error');
      const recorded = lrun(newRoot, { DIAGRAM_REPO_ROOT: empty }, '--cite-check', '--partial-verification');
      assert.ok(/wrote VERIFICATION\.md \(PARTIAL: 1 repository absent\)/.test(recorded.stdout), 'an intended partial record is written and labelled: ' + recorded.stdout);
      const partText = fs.readFileSync(vfile, 'utf8');
      assert.ok(/<!-- partial-record: visionclaw -->/.test(partText), 'the record must carry a machine-readable partial marker');
      assert.ok(/\*\*This is a partial record\.\*\*/.test(partText) && /\| visionclaw \| `\.\.\/project\/` \| 1 \|/.test(partText), 'the record must say it is partial and list what was absent: ' + partText);
      const partFresh = lrun(newRoot, {}, '--no-source-paths', '--check-verification');
      assert.equal(partFresh.status, 1, 'the freshness gate must refuse a partial record');
      assert.ok(/VERIFICATION\.md is a partial record \(absent: visionclaw\)/.test(partFresh.stderr), 'the refusal must say why: ' + partFresh.stderr);
      const whole = lrun(newRoot, { DIAGRAM_REPO_ROOT: ws }, '--cite-check');
      assert.ok(/wrote VERIFICATION\.md$/m.test(whole.stdout), 'a complete run writes a complete record: ' + whole.stdout);
      assert.ok(!/partial-record/.test(fs.readFileSync(vfile, 'utf8')), 'a complete record carries no partial marker');
      assert.equal(lrun(newRoot, {}, '--no-source-paths', '--check-verification').status, 0, 'a complete record is fresh');

      // ── the record is bound to the citations, not only to the revisions ──
      // A citation renumbered (or added, or removed) without moving
      // any declared revision used to leave VERIFICATION.md reading "fresh", so
      // the hosted runner passed a citation no run had ever resolved.
      const vtext = fs.readFileSync(vfile, 'utf8');
      assert.ok(/\*\*1 citations recorded as verified on \d{4}-\d{2}-\d{2} against 1 repositories; CI checks that the record matches the citations and does not re-resolve them\.\*\*/.test(vtext), 'the record must state what CI does and does not check: ' + vtext);
      assert.ok(/^\| `visionclaw\/01-layout\.md` \| 1 \| [0-9a-f]{64} \| [0-9a-f]{64} \|$/m.test(vtext), 'the record must carry the topic\'s citation digest: ' + vtext);
      const topicFile = path.join(newRoot, 'visionclaw/01-layout.md');
      const topicText = fs.readFileSync(topicFile, 'utf8');
      fs.writeFileSync(topicFile, topicText.replace('lib.rs:2', 'lib.rs:1'));
      const renumbered = lrun(newRoot, {}, '--no-source-paths', '--check-verification');
      assert.equal(renumbered.status, 1, 'a citation renumbered without re-verification must fail CI: ' + renumbered.stdout);
      assert.ok(/VERIFICATION\.md does not match the citations: 1 topic\(s\) cite differently from the set recorded as verified: visionclaw\/01-layout\.md \(1 recorded, 1 now\)/.test(renumbered.stderr), 'the refusal must name the topic: ' + renumbered.stderr);
      fs.writeFileSync(topicFile, topicText.replace('A["lib.rs:2"]', 'A["lib.rs:2 and lib.rs:1"]'));
      const added = lrun(newRoot, {}, '--no-source-paths', '--check-verification');
      assert.equal(added.status, 1, 'a citation added without re-verification must fail CI');
      assert.ok(/\(1 recorded, 2 now\)/.test(added.stderr), added.stderr);
      fs.writeFileSync(topicFile, topicText);
      assert.equal(lrun(newRoot, {}, '--no-source-paths', '--check-verification').status, 0, 'restoring the citation restores the match');
      // A record without digests (written before this binding) cannot vouch for any citation set.
      fs.writeFileSync(vfile, vtext.slice(0, vtext.indexOf('## Citation digests')));
      const legacy = lrun(newRoot, {}, '--no-source-paths', '--check-verification');
      assert.equal(legacy.status, 1, 'a record without citation digests must fail');
      assert.ok(/carries no citation digests/.test(legacy.stderr), legacy.stderr);
      fs.writeFileSync(vfile, vtext);

      // ── a local strict run with a cited repository absent fails ──────────
      // (An observation made a test.) Nothing about an
      // absent repository may read as verified.
      const absentStrict = lrun(newRoot, { DIAGRAM_REPO_ROOT: empty }, '--strict-citations');
      assert.equal(absentStrict.status, 1, 'a strict run with the cited repository absent must fail: ' + absentStrict.stdout);
      assert.ok(/visionclaw: ABSENT/.test(absentStrict.stdout), 'the run must name the absent repository: ' + absentStrict.stdout);
      assert.ok(/citations: 0 verified at the declared revision, 0 unverified \(working-tree fallback\), 1 unresolvable/.test(absentStrict.stdout), 'the citation must count as unresolvable, never verified: ' + absentStrict.stdout);
      assert.equal(fs.readFileSync(vfile, 'utf8'), vtext, 'and the record is left alone');
    } finally {
      fs.rmSync(lbase, { recursive: true, force: true });
    }
  }

  // ── drift: how far each stamp is behind its repository's default branch ────
  // The citation gate proves a citation held at the topic's stamp and says
  // nothing about the code since. The drift report counts, per topic and per
  // repository it cites, the commits since the stamp that touch a cited file
  // (commits elsewhere in the repository do not count), and whether any cited
  // line range itself changed. It reports and never fails unless --max-drift asks.
  {
    const dbase = fs.mkdtempSync(path.join(os.tmpdir(), 'visionflow-diagram-drift-'));
    try {
      const droot = path.join(dbase, 'docs/diagrams');
      const dgit = (...args) => {
        const r = spawnSync('git', ['-C', dbase, ...args], { encoding: 'utf8' });
        assert.equal(r.status, 0, r.stderr);
        return r.stdout.trim();
      };
      const commit = (msg) => dgit('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', '-c', 'commit.gpgsign=false', 'commit', '-qm', msg);
      const lines = (n, tag = 'v1') => Array.from({ length: n }, (_, i) => `line ${i + 1} ${tag}`).join('\n') + '\n';
      dgit('init', '-q', '-b', 'main');
      fs.writeFileSync(path.join(dbase, 'cited.js'), lines(20));
      fs.writeFileSync(path.join(dbase, 'quiet.js'), lines(5));
      fs.writeFileSync(path.join(dbase, 'elsewhere.js'), lines(5));
      dgit('add', '.');
      commit('stamp');
      const stamp = dgit('rev-parse', 'HEAD');
      const topic = (id, file, cites, extra = '') => {
        fs.mkdirSync(path.join(droot, 'visionflow'), { recursive: true });
        fs.writeFileSync(path.join(droot, 'visionflow', file), `---\nid: ${id}\ntitle: Drift ${id}\narea: visionflow\ngoverning: []\nadrs: []\nsources: [cited.js, quiet.js]\nverified_commit: ${stamp}\n${extra}---\n## ${id}.1 Shape\n\x60\x60\x60mermaid\nflowchart TB\n${cites.map((c, i) => `    N${i}["${c}"]`).join('\n')}\n\x60\x60\x60\n`);
      };
      topic('VF-01', '01-moving.md', ['cited.js:2', 'cited.js:10-12', 'quiet.js:1']);
      topic('VF-02', '02-still.md', ['quiet.js:2-3']);
      topic('VF-03', '03-frozen.md', ['cited.js:10'], 'frozen: "2026-12-20. Kept as a record; not re-stamped."\n');
      dgit('add', 'docs');
      commit('topics');
      // Four commits touch cited.js, one touches only an uncited file. The first
      // edits line 15 (cited by nobody), the second line 11 (inside 10-12), the
      // third appends after line 20, the fourth prepends a line.
      const edit = (file, n, tag) => { const l = fs.readFileSync(path.join(dbase, file), 'utf8').split('\n'); l[n - 1] = `line ${n} ${tag}`; fs.writeFileSync(path.join(dbase, file), l.join('\n')); };
      edit('cited.js', 15, 'moved'); dgit('add', '.'); commit('outside any cited range');
      edit('elsewhere.js', 1, 'moved'); dgit('add', '.'); commit('uncited file');
      edit('cited.js', 11, 'moved'); dgit('add', '.'); commit('inside 10-12');
      fs.appendFileSync(path.join(dbase, 'cited.js'), 'line 21 new\n'); dgit('add', '.'); commit('append');
      // A line inserted at the top leaves cited.js:2 byte-identical but one line
      // lower: the citation no longer points at it at the tip, so it is "moved".
      fs.writeFileSync(path.join(dbase, 'cited.js'), 'line 0 new\n' + fs.readFileSync(path.join(dbase, 'cited.js'), 'utf8')); dgit('add', '.'); commit('prepend');

      const jsonOut = path.join(dbase, 'drift.json');
      const drun = (...flags) => spawnSync(process.execPath, ['scripts/diagram-index-gen.cjs', droot, '--check', ...flags], { encoding: 'utf8', env: { ...process.env, DIAGRAM_REPO_ROOT: path.join(dbase, 'none') } });
      const rep = drun('--drift-report', '--drift-json', jsonOut);
      assert.equal(rep.status, 0, 'the drift report never fails by default: ' + rep.stdout + rep.stderr);
      const doc = JSON.parse(fs.readFileSync(jsonOut, 'utf8'));
      const byId = Object.fromEntries(doc.topics.map((t) => [t.id, t]));
      assert.ok(!byId['VF-03'], 'a frozen topic is not measured');
      assert.equal(doc.frozenSkipped, 1, 'the frozen topic is counted as skipped');
      const moving = byId['VF-01'].repositories.find((r) => r.repository === 'visionflow');
      assert.equal(moving.status, 'measured', JSON.stringify(moving));
      assert.equal(moving.tipRef, 'main', 'the tip is the default branch, named: ' + moving.tipRef);
      assert.equal(moving.commits, 4, 'only commits touching a cited file count: ' + JSON.stringify(moving));
      assert.equal(moving.rangesCited, 3);
      assert.equal(moving.rangesChanged, 1, 'only cited.js:10-12 changed: ' + JSON.stringify(moving.changedRanges));
      assert.deepEqual(moving.changedRanges, ['cited.js:10-12']);
      assert.equal(moving.rangesMoved, 1, 'cited.js:2 is unchanged but shifted: ' + JSON.stringify(moving));
      assert.deepEqual(moving.movedRanges, ['cited.js:2']);
      assert.deepEqual(moving.relocations, [{ from: 'cited.js:2', to: 'cited.js:3' }]);
      const originalTopic = fs.readFileSync(path.join(droot, 'visionflow/01-moving.md'));
      assert.equal(byId['VF-01'].sourceDigest, require('crypto').createHash('sha256').update(originalTopic).digest('hex'));
      const occurrence = moving.occurrences.find((x) => x.range === 'cited.js:2');
      assert.match(occurrence.panel, /^VF-01\./);
      assert.equal(occurrence.line[occurrence.offset], ':');
      assert.deepEqual(moving.removedRanges, []);
      assert.equal(byId['VF-01'].commits, 4);
      const still = byId['VF-02'].repositories[0];
      assert.equal(still.rangesMoved, 0, 'quiet.js never moved');
      assert.equal(still.commits, 4, 'VF-02 lists cited.js in sources:, so its commits count too');
      assert.equal(still.rangesChanged, 0, 'quiet.js never changed');
      assert.equal(doc.topics[0].id, 'VF-01', 'worst first');
      const md = fs.readFileSync(path.join(droot, 'DRIFT.md'), 'utf8');
      assert.ok(/^### visionflow$/m.test(md), 'one table per area: ' + md);
      assert.ok(/\| \[VF-01\]\(visionflow\/01-moving\.md\) \| visionflow \| 4 \| 1 of 3 \| 1 \|/.test(md), 'the row states commits and changed ranges: ' + md);
      assert.ok(/drift: 2 topic\(s\) measured, 0 not measured in a repository they cite, 1 frozen topic\(s\) skipped/.test(rep.stdout), 'the run states what it measured: ' + rep.stdout);

      assert.equal(drun('--drift-report', '--max-drift', '4').status, 0, 'a topic AT the limit passes');
      const over = drun('--drift-report', '--max-drift', '3');
      assert.equal(over.status, 1, '--max-drift fails when a topic exceeds it');
      assert.ok(/VF-01: 4 commits touching cited files since its stamp exceed --max-drift 3/.test(over.stderr), 'the refusal names the topic: ' + over.stderr);
      assert.equal(drun('--max-drift', 'x').status, 2, 'a non-numeric --max-drift is a usage error');
      assert.equal(drun('--drift-report', '--no-source-paths').status, 2, 'drift needs source access');
      // An explicit default-branch override is honoured and named.
      const pinned = drun('--drift-report', '--drift-json', jsonOut, '--drift-ref', `visionflow=${stamp}`);
      assert.equal(pinned.status, 0, pinned.stderr);
      const zero = JSON.parse(fs.readFileSync(jsonOut, 'utf8')).topics.find((t) => t.id === 'VF-01');
      assert.equal(zero.commits, 0, 'the tip given by --drift-ref is the one measured against');

      // A frozen part: a topic only partly about a retired repository names it in
      // frozen_repositories with a dated note; that repository's row is reported
      // as frozen-part, not measured, and the topic itself stays measured.
      const note = 'frozen_repositories_note: "2026-12-21. That part is history at its stamp."\n';
      topic('VF-04', '04-part.md', ['cited.js:10-12'], 'frozen_repositories: [visionflow]\n' + note);
      const part = drun('--drift-report', '--drift-json', jsonOut);
      assert.equal(part.status, 0, part.stdout + part.stderr);
      const pdoc = JSON.parse(fs.readFileSync(jsonOut, 'utf8'));
      const prow = pdoc.topics.find((t) => t.id === 'VF-04');
      assert.ok(prow, 'a topic with a frozen part is still listed');
      assert.equal(prow.repositories[0].status, 'frozen-part', JSON.stringify(prow));
      assert.equal(prow.commits, 0, 'a frozen part contributes no commits');
      assert.equal(pdoc.frozenParts, 1, 'frozen parts are counted');
      assert.ok(/1 frozen part\(s\) skipped/.test(part.stdout), 'the run states the frozen parts: ' + part.stdout);
      assert.ok(/\| \[VF-04\]\(visionflow\/04-part\.md\) \| visionflow \| — \| — \| — \| — \| frozen-part/.test(fs.readFileSync(path.join(droot, 'DRIFT.md'), 'utf8')), 'DRIFT.md marks the part');
      topic('VF-04', '04-part.md', ['cited.js:10-12'], 'frozen_repositories: [visionflow]\n');
      let bad = drun();
      assert.equal(bad.status, 1, 'a frozen part without its dated note is refused');
      assert.ok(/frozen_repositories needs frozen_repositories_note/.test(bad.stdout + bad.stderr), bad.stdout + bad.stderr);
      topic('VF-04', '04-part.md', ['cited.js:10-12'], 'frozen_repositories: [agentbox]\n' + note);
      bad = drun();
      assert.equal(bad.status, 1, 'a frozen part naming a repository the topic does not cite is refused');
      assert.ok(/frozen_repositories names 'agentbox', which no entry in sources: is in/.test(bad.stdout + bad.stderr), bad.stdout + bad.stderr);
      topic('VF-04', '04-part.md', ['cited.js:10-12'], 'frozen_repositories: [visionflow]\n' + note + 'frozen: "2026-12-21. Whole topic."\n');
      bad = drun();
      assert.equal(bad.status, 1, 'a frozen part on a frozen topic is refused');
      fs.rmSync(path.join(droot, 'visionflow', '04-part.md'));

      // ── nothing measured is not within budget ─────────────
      // A missing stamp, an absent repository or a missing default branch used
      // to read as 0 commits, and a run with every topic skipped as "0 topic(s)
      // measured" and a pass, so --max-drift passed on nothing.
      assert.equal(drun('--drift-report', '--max-drift', '4', '--min-measured', '2').status, 0, 'two topics measured meet --min-measured 2');
      const few = drun('--drift-report', '--min-measured', '3');
      assert.equal(few.status, 1, 'fewer topics measured than --min-measured fails');
      assert.ok(/drift: 2 topic\(s\) measured, fewer than the 3 required \(--min-measured\)/.test(few.stderr), few.stderr);
      assert.equal(drun('--min-measured', 'x').status, 2, 'a non-numeric --min-measured is a usage error');
      topic('VF-05', '05-unstamped.md', ['quiet.js:4']);
      fs.writeFileSync(path.join(droot, 'visionflow', '05-unstamped.md'), fs.readFileSync(path.join(droot, 'visionflow', '05-unstamped.md'), 'utf8').replace(stamp, '0123456789abcdef0123456789abcdef01234567'));
      const missing = drun('--drift-report', '--max-drift', '100');
      assert.equal(missing.status, 1, 'a topic whose stamp is missing is not within --max-drift: ' + missing.stdout + missing.stderr);
      assert.ok(/drift: VF-05: not measured \(visionflow stamp-missing\), so its 0 commits are not a count/.test(missing.stderr), missing.stderr);
      assert.ok(/drift: 2 topic\(s\) measured, 1 not measured in a repository they cite/.test(missing.stdout), 'the summary separates measured from not: ' + missing.stdout);
      assert.equal(drun('--drift-report').status, 0, 'the report alone still never fails');
      fs.rmSync(path.join(droot, 'visionflow', '05-unstamped.md'));
      assert.equal(drun('--reject-deleted-sources').status, 0);
      dgit('rm', 'cited.js');
      commit('retire a source');
      const retired = drun('--reject-deleted-sources', '--drift-json', jsonOut);
      assert.equal(retired.status, 1, retired.stdout + retired.stderr);
      assert.match(retired.stderr, /VF-02: deleted source visionflow\/cited.js/);
      const data = JSON.parse(fs.readFileSync(jsonOut, 'utf8'));
      const deleted = data.topics.find((t) => t.id === 'VF-01').repositories[0];
      assert.deepEqual(deleted.removedRanges, ['cited.js:2', 'cited.js:10-12']);
      assert.deepEqual(deleted.deletedSources, ['cited.js']);
      for (const f of ['01-moving.md', '02-still.md']) fs.rmSync(path.join(droot, 'visionflow', f));
      const none = drun('--drift-report', '--max-drift', '0');
      assert.equal(none.status, 1, 'with every topic frozen, --max-drift must fail: ' + none.stdout + none.stderr);
      assert.ok(/drift: 0 topics measured — NOTHING WAS MEASURED/.test(none.stdout), 'the report says so loudly: ' + none.stdout);
      assert.ok(/drift: 0 topic\(s\) measured, fewer than the 1 required/.test(none.stderr), none.stderr);
      assert.ok(/\*\*0 topics measured\./.test(fs.readFileSync(path.join(droot, 'DRIFT.md'), 'utf8')), 'DRIFT.md says so too');
    } finally {
      fs.rmSync(dbase, { recursive: true, force: true });
    }
  }

  console.log('DIAGRAM-INDEX-TEST-OK');
} finally {
  fs.rmSync(base, { recursive: true, force: true });
}
