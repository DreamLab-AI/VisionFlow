'use strict';

/*
 * diagram-drift.cjs — how far each diagram topic's stamp is behind the
 * repositories it cites.
 *
 * The citation gate (diagram-index-gen.cjs --cite-check) proves that every
 * `path:line` held at the revision a topic declares. It says nothing about the
 * code since then: a topic stamped a year ago passes as cleanly as one stamped
 * this morning. This module measures that gap, per topic and per repository the
 * topic cites, against the repository's current default-branch tip:
 *
 *   commits        commits reachable from the tip and not from the stamp that
 *                  touch a file in the topic's `sources:` for that repository.
 *                  Commits elsewhere in the repository do not count, so a busy
 *                  repository does not make a quiet topic look stale.
 *   rangesChanged  how many of the topic's cited line ranges into that
 *                  repository changed between the stamp and the tip (from
 *                  `git diff -U0`; a range whose file was deleted counts as
 *                  changed; a pure insertion counts only when it lands strictly
 *                  inside a multi-line range).
 *   rangesMoved    cited ranges whose lines are unchanged but sit at other line
 *                  numbers at the tip (lines were added or removed above them),
 *                  so the citation as written no longer points at them there.
 *                  A range that is neither changed nor moved resolves to the
 *                  same bytes at the same lines at the tip.
 *
 * Frozen topics (frontmatter `frozen:`) record a retired component at its stamp
 * and are deliberately never re-stamped, so they are skipped and counted. A
 * topic that is only partly about a retired component names it in
 * `frozen_repositories: [key]` (with a dated `frozen_repositories_note:`): that
 * repository's row is reported as `frozen-part` and not measured, and the rest
 * of the topic is measured as usual.
 * Citations inside a frozen panel (`> **Superseded** … (frozen at …)`) are read
 * at their own revision and are likewise left out.
 *
 * The default-branch tip of a repository is, first match wins: a `--drift-ref
 * key=ref` override; the upstream of the local `main` or `master`; the
 * remote-tracking HEAD of `origin`, then of any other remote; `origin/main` or
 * `origin/master`; the local `main` or `master`. The ref used is reported, so a
 * reader can see whether a tip is a remote one.
 *
 * When a stamp is not an ancestor of the tip (a local commit never pushed, or a
 * rewritten history) the count is of the tip's commits since their merge base,
 * and `stampOnTip` is false.
 */

const { execFileSync } = require('child_process');

function git(dir, args) {
  try {
    return execFileSync('git', ['-C', dir, ...args], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], maxBuffer: 256 * 1024 * 1024 }).trim();
  } catch {
    return null;
  }
}

/** Parse repeated `key=ref` overrides into a Map. Throws on a malformed one. */
function parseRefOverrides(list) {
  const out = new Map();
  for (const item of list || []) {
    const eq = item.indexOf('=');
    if (eq <= 0 || eq === item.length - 1) throw new Error(`--drift-ref: '${item}' is not a key=ref pair`);
    out.set(item.slice(0, eq).toLowerCase(), item.slice(eq + 1));
  }
  return out;
}

/** The default-branch tip of the repository at `dir`: { ref, sha } or null. */
function defaultTip(dir, override) {
  const resolve = (ref) => {
    const sha = git(dir, ['rev-parse', '--verify', '-q', `${ref}^{commit}`]);
    return sha ? { ref, sha } : null;
  };
  if (override) return resolve(override);
  for (const local of ['main', 'master']) {
    const up = git(dir, ['rev-parse', '--abbrev-ref', '--symbolic-full-name', `${local}@{upstream}`]);
    if (up) { const r = resolve(up); if (r) return r; }
  }
  const remotes = (git(dir, ['remote']) || '').split('\n').filter(Boolean);
  remotes.sort((a, b) => (a === 'origin' ? -1 : b === 'origin' ? 1 : a.localeCompare(b)));
  for (const remote of remotes) {
    const head = git(dir, ['symbolic-ref', '-q', '--short', `refs/remotes/${remote}/HEAD`]);
    if (head) { const r = resolve(head); if (r) return r; }
  }
  for (const ref of ['origin/main', 'origin/master', 'main', 'master']) {
    const r = resolve(ref);
    if (r) return r;
  }
  return null;
}

/** Hunks of `git diff -U0 a b -- file` as [oldStart, oldCount, newCount]; undefined on a failed read. */
function oldHunks(dir, a, b, rel) {
  const out = git(dir, ['diff', '-U0', '--no-color', '--no-renames', '--no-ext-diff', a, b, '--', rel]);
  if (out === null || /^Binary files /m.test(out)) return undefined;
  const hunks = [];
  for (const m of out.matchAll(/^@@ -(\d+)(?:,(\d+))? \+\d+(?:,(\d+))? @@/gm)) hunks.push([Number(m[1]), m[2] === undefined ? 1 : Number(m[2]), m[3] === undefined ? 1 : Number(m[3])]);
  return hunks;
}

function rangeChanged(hunks, lo, hi) {
  if (hunks === null) return true; // the file is gone at the tip
  for (const [start, count] of hunks) {
    if (count === 0) { if (start >= lo && start < hi) return true; continue; } // insertion after line `start`
    const end = start + count - 1;
    if (start <= hi && end >= lo) return true;
  }
  return false;
}

/** Net lines added (+) or removed (-) above line `lo` at the tip; only meaningful when the range did not change. */
function shiftAbove(hunks, lo) {
  let delta = 0;
  for (const [start, count, added] of hunks || []) {
    const before = count === 0 ? start < lo : start + count - 1 < lo;
    if (before) delta += added - count;
  }
  return delta;
}

/**
 * Measure every non-frozen topic.
 *
 * @param {object} o
 * @param {object[]} o.topics     parsed topics ({ rel, fm })
 * @param {Function} o.repoOf     corpus path → { key, rel, abs } | null
 * @param {Function} o.shaFor     (topic, repoKey) → declared sha | null
 * @param {object[]} o.citations  [{ topic, src, a, b }] resolved by the citation checker, frozen panels excluded
 * @param {Map} o.overrides       repository key → ref
 * @param {Function} [o.present]  directory test
 */
function measure({ topics, repoOf, shaFor, citations, overrides = new Map(), present }) {
  const tips = new Map();
  const tipFor = (key, dir) => {
    if (!tips.has(key)) {
      const isRepo = present(dir) && git(dir, ['rev-parse', '--git-dir']) !== null;
      tips.set(key, isRepo ? { dir, tip: defaultTip(dir, overrides.get(key)) } : { dir, tip: null, absent: true });
    }
    return tips.get(key);
  };
  const hunkCache = new Map();
  const citesByTopic = new Map();
  for (const c of citations) {
    if (!citesByTopic.has(c.topic.rel)) citesByTopic.set(c.topic.rel, []);
    citesByTopic.get(c.topic.rel).push(c);
  }
  const out = [];
  let frozenSkipped = 0;
  let frozenParts = 0;
  for (const t of topics) {
    if (t.fm.frozen && String(t.fm.frozen).trim()) { frozenSkipped++; continue; }
    const byRepo = new Map();
    for (const s of t.fm.sources || []) {
      const r = repoOf(String(s).split(':')[0]);
      const key = r ? r.key : 'unmapped';
      if (!byRepo.has(key)) byRepo.set(key, { r, rels: new Set() });
      if (r) byRepo.get(key).rels.add(r.rel);
    }
    const repositories = [];
    const frozenKeys = new Set(Array.isArray(t.fm.frozen_repositories) ? t.fm.frozen_repositories : []);
    for (const [key, { r, rels }] of byRepo) {
      const row = { repository: key, sourcesCited: rels.size, sources: [...rels].sort(), deletedSources: [], stamp: null, tipRef: null, tip: null, status: null, commits: 0, rangesCited: 0, rangesChanged: 0, changedRanges: [], removedRanges: [], occurrences: [], rangesMoved: 0, movedRanges: [], relocations: [], filesChanged: 0, filesDeleted: 0, stampOnTip: null };
      repositories.push(row);
      if (!r) { row.status = 'no-repository-mapping'; continue; }
      if (frozenKeys.has(key)) { row.status = 'frozen-part'; row.stamp = shaFor(t, key); frozenParts++; continue; }
      const loc = tipFor(key, r.abs);
      if (loc.absent) { row.status = 'repository-absent'; continue; }
      if (!loc.tip) { row.status = 'no-default-branch'; continue; }
      row.tipRef = loc.tip.ref;
      row.tip = loc.tip.sha.slice(0, 12);
      const declared = shaFor(t, key);
      if (!declared) { row.status = 'no-stamp-for-repository'; continue; }
      const stamp = git(r.abs, ['rev-parse', '--verify', '-q', `${declared}^{commit}`]);
      row.stamp = declared;
      if (!stamp) { row.status = 'stamp-missing'; continue; }
      row.status = 'measured';
      row.stampOnTip = git(r.abs, ['merge-base', '--is-ancestor', stamp, loc.tip.sha]) !== null;
      const paths = [...rels].sort();
      // A failed count is not zero commits: it is not measured.
      const counted = git(r.abs, ['rev-list', '--count', `${stamp}..${loc.tip.sha}`, '--', ...paths]);
      if (counted === null || !/^\d+$/.test(String(counted).trim())) { row.status = 'count-failed'; continue; }
      row.commits = Number(String(counted).trim());
      const ns = git(r.abs, ['diff', '--name-status', '-z', '--no-renames', stamp, loc.tip.sha, '--', ...paths]);
      if (ns === null) { row.status = 'diff-failed'; continue; }
      const fields = ns.split('\0');
      const changes = new Map();
      for (let i = 0; i + 1 < fields.length; i += 2) {
        changes.set(fields[i + 1], fields[i]);
        if (fields[i] === 'D') { row.filesDeleted++; row.deletedSources.push(fields[i + 1]); }
        else row.filesChanged++;
      }
      const seen = new Set();
      for (const c of citesByTopic.get(t.rel) || []) {
        const cr = repoOf(c.src);
        if (!cr || cr.key !== key) continue;
        const lo = Number(c.a), hi = Number(c.b || c.a);
        const label = `${cr.rel}:${lo}${hi !== lo ? '-' + hi : ''}`;
        row.occurrences.push({ panel: c.panel, range: label, line: c.line, offset: c.offset });
        if (seen.has(label)) continue;
        seen.add(label);
        row.rangesCited++;
        // Unchanged blobs have no hunks. A deletion needs no blob read either.
        if (!changes.has(cr.rel)) continue;
        const hk = `${r.abs}\0${stamp}\0${loc.tip.sha}\0${cr.rel}`;
        if (!hunkCache.has(hk)) hunkCache.set(hk, changes.get(cr.rel) === 'D' ? null : oldHunks(r.abs, stamp, loc.tip.sha, cr.rel));
        const hunks = hunkCache.get(hk);
        if (hunks === null) row.removedRanges.push(label);
        if (hunks === undefined) { row.status = 'diff-failed'; continue; }
        if (rangeChanged(hunks, lo, hi)) { row.rangesChanged++; row.changedRanges.push(label); }
        else {
          const delta = shiftAbove(hunks, lo);
          if (!delta) continue;
          row.rangesMoved++;
          row.movedRanges.push(label);
          row.relocations.push({ from: label, to: `${cr.rel}:${lo + delta}${hi !== lo ? '-' + (hi + delta) : ''}` });
        }
      }
    }
    repositories.sort((a, b) => b.commits - a.commits || b.rangesChanged - a.rangesChanged || a.repository.localeCompare(b.repository));
    out.push({
      id: t.fm.id, sourceDigest: t.sourceDigest, file: t.rel.split(/[\\/]/).join('/'), area: t.fm.area, title: t.fm.title,
      commits: repositories.reduce((n, x) => n + x.commits, 0),
      rangesCited: repositories.reduce((n, x) => n + x.rangesCited, 0),
      rangesChanged: repositories.reduce((n, x) => n + x.rangesChanged, 0),
      rangesMoved: repositories.reduce((n, x) => n + x.rangesMoved, 0),
      repositories,
    });
  }
  out.sort((a, b) => b.commits - a.commits || b.rangesChanged - a.rangesChanged || a.id.localeCompare(b.id, undefined, { numeric: true }));
  const tipList = [...tips.entries()].map(([key, v]) => ({
    repository: key, dir: v.dir, ref: v.tip ? v.tip.ref : null, tip: v.tip ? v.tip.sha.slice(0, 12) : null,
    date: v.tip ? git(v.dir, ['log', '-1', '--format=%cs', v.tip.sha]) : null, absent: !!v.absent,
  })).sort((a, b) => a.repository.localeCompare(b.repository));
  const notMeasured = out.filter((t) => t.repositories.some((r) => NOT_MEASURED.has(r.status)));
  return {
    topics: out, frozenSkipped, frozenParts, tips: tipList,
    // A topic is measured when every repository it cites that is not a frozen
    // part was measured, and at least one was.
    measured: out.filter((t) => !notMeasured.includes(t) && t.repositories.some((r) => r.status === 'measured')).length,
    notMeasured: notMeasured.map((t) => ({ id: t.id, rows: t.repositories.filter((r) => NOT_MEASURED.has(r.status)).map((r) => `${r.repository} ${r.status}`) })),
  };
}

// Row statuses that mean the repository was cited but nothing was counted. Each
// reads as 0 commits in a table, which is why a budget must not accept it.
const NOT_MEASURED = new Set(['no-repository-mapping', 'repository-absent', 'no-default-branch', 'no-stamp-for-repository', 'stamp-missing', 'count-failed', 'diff-failed']);

/** Topics whose total commits exceed `max`. */
function overLimit(result, max) {
  return result.topics.filter((t) => t.commits > max);
}

/**
 * Why a drift budget cannot be judged: nothing (or too little) was measured, or
 * a topic cites a repository that was not measured (its 0 is not a count).
 * Returns a list of error strings; empty when the budget can be judged.
 */
function unjudgeable(result, minMeasured = 1) {
  const errs = [];
  if (result.measured < minMeasured) {
    errs.push(`drift: ${result.measured} topic(s) measured, fewer than the ${minMeasured} required (--min-measured): nothing measured is not within budget`);
  }
  for (const t of result.notMeasured) errs.push(`drift: ${t.id}: not measured (${t.rows.join(', ')}), so its 0 commits are not a count and cannot be within --max-drift`);
  return errs;
}

function cell(row) {
  if (row.status !== 'measured') return `| ${row.repository} | — | — | — | — | ${row.status}${row.stamp ? ` (${String(row.stamp).slice(0, 10)})` : ''} |`;
  const files = `${row.filesChanged} / ${row.filesDeleted}`;
  const span = `${String(row.stamp).slice(0, 10)} → ${row.tip.slice(0, 10)}${row.stampOnTip ? '' : ' (stamp not on tip)'}`;
  return `| ${row.repository} | ${row.commits} | ${row.rangesChanged} of ${row.rangesCited} | ${row.rangesMoved} | ${files} | ${span} |`;
}

/** DRIFT.md: one table per area, worst first. Deterministic for a given set of tips. */
function renderMarkdown(result) {
  const measured = result.topics.filter((t) => t.repositories.some((r) => r.status === 'measured' || r.status === 'frozen-part'));
  const drifted = result.topics.filter((t) => t.commits > 0);
  const changed = result.topics.filter((t) => t.rangesChanged > 0);
  const out = [
    '<!-- GENERATED BY scripts/diagram-index-gen.cjs --drift-report — DO NOT EDIT BY HAND -->',
    '# Citation drift',
    '',
    '[VERIFICATION.md](VERIFICATION.md) proves each `path:line` citation held at the revision its topic',
    'declares. This page says how far each of those revisions is now behind the code. For every topic',
    'that is not frozen, and for each repository it cites, it counts the commits on that repository\'s',
    'default branch since the stamp that touch a file in the topic\'s `sources:` (commits anywhere else',
    'in the repository do not count), and how many of the topic\'s cited line ranges changed between the',
    'stamp and the tip, and how many more are unchanged but have moved to other line numbers. A changed',
    'range means the diagram may no longer describe the code; a moved one means the citation would need',
    'renumbering before the topic could be re-stamped; an untouched one with many commits around it is',
    'worth a look but not necessarily wrong.',
    '',
    'Regenerate with `node scripts/diagram-index-gen.cjs docs/diagrams --check --drift-report --drift-json <file>`',
    '(with every repository checked out; see [README.md](README.md)). The report never fails a run;',
    '`--max-drift <n>` makes a topic over n commits fail it.',
    '',
    ...(result.measured === 0 ? ['**0 topics measured. Nothing in this report is a count: every row below is unmeasured.**', ''] : []),
    `- **${result.measured}** topics measured in every repository they cite (${result.frozenSkipped} frozen topics skipped; ${result.frozenParts || 0} frozen part(s) of listed topics, status \`frozen-part\`, not measured)`,
    `- **${result.notMeasured.length}** listed topics cite a repository that could not be measured (repository absent, no default branch, stamp missing, …): their commit counts are not counts`,
    `- **${drifted.length}** have at least one commit touching a cited file since their stamp`,
    `- **${result.topics.filter((t) => t.repositories.some((r) => r.filesDeleted)).length}** list sources deleted since the stamp`,
    `- **${changed.length}** have at least one cited line range that has since changed`,
    `- **${result.topics.filter((t) => t.rangesMoved > 0).length}** have at least one unchanged cited range that has moved to other line numbers`,
    `- **${result.topics.length - measured.length}** could not be measured in any repository (see the status column)`,
    '',
    '## Tips measured against',
    '',
    '| Repository | Ref | Tip | Date |',
    '|---|---|---|---|',
    ...result.tips.map((x) => (x.absent ? `| ${x.repository} | absent | — | — |` : `| ${x.repository} | ${x.ref || 'none'} | ${x.tip || '—'} | ${x.date || '—'} |`)),
    '',
    '## By area',
    '',
    'Columns: commits touching cited files since the stamp; cited line ranges changed; unchanged ranges that moved; cited files changed / deleted; stamp → tip.',
  ];
  const areas = [...new Set(result.topics.map((t) => t.area))].sort();
  for (const area of areas) {
    out.push('', `### ${area}`, '', '| Topic | Repository | Commits | Ranges changed | Ranges moved | Files changed / deleted | Stamp → tip |', '|---|---|---|---|---|---|---|');
    for (const t of result.topics.filter((x) => x.area === area)) {
      for (const r of t.repositories) out.push(`| [${t.id}](${t.file}) ` + cell(r));
    }
  }
  out.push('');
  return out.join('\n');
}

/** Compact stdout table, worst first, per area. */
function printSummary(result, log = console.log) {
  const drifted = result.topics.filter((t) => t.commits > 0).length;
  if (result.measured === 0) log('drift: 0 topics measured — NOTHING WAS MEASURED; no count below is a measurement');
  log(`drift: ${result.measured} topic(s) measured, ${result.notMeasured.length} not measured in a repository they cite, ${result.frozenSkipped} frozen topic(s) skipped, ${result.frozenParts || 0} frozen part(s) skipped, ${drifted} behind their repository's default branch on a cited file`);
  for (const x of result.tips) log(`  tip ${x.repository}: ${x.absent ? 'ABSENT' : `${x.ref || 'no default branch'} ${x.tip || ''}`}`);
  const areas = [...new Set(result.topics.map((t) => t.area))].sort();
  for (const area of areas) {
    const ts = result.topics.filter((t) => t.area === area);
    log(`  ${area}:`);
    for (const t of ts) {
      const notes = t.repositories.filter((r) => r.status !== 'measured').map((r) => `${r.repository} ${r.status}`);
      log(`    ${t.id.padEnd(7)} ${String(t.commits).padStart(4)} commits  ${t.rangesChanged}/${t.rangesCited} ranges changed, ${t.rangesMoved} moved${notes.length ? `  (${notes.join(', ')})` : ''}`);
    }
  }
}

module.exports = { measure, renderMarkdown, printSummary, overLimit, unjudgeable, defaultTip, parseRefOverrides, rangeChanged, shiftAbove };
