#!/usr/bin/env node
'use strict';

/*
 * diagram-index-gen.cjs — walk the diagrams-as-code tree (docs/diagrams), parse
 * per-file YAML frontmatter, validate every fenced ```mermaid block, and
 * (re)generate the machine-readable coverage indexes.
 *
 * Usage:  node scripts/diagram-index-gen.cjs <dir> [--check] [--render] [--jobs N] [--only <substr>]
 *
 *   <dir>       diagrams root (docs/diagrams). README.md / COVERAGE.md and the
 *               hero/ + archive/ subtrees are skipped.
 *   --check     validate frontmatter, heading ids and block structure only; do
 *               not write the indexes (still exits 1 on error). A `sources:` or
 *               `governing:` path missing from the working tree is accepted when
 *               it exists at the topic's DECLARED revision (a sibling checkout
 *               that is behind is not evidence the file is gone); the count is
 *               printed per topic, and a path present at neither still fails.
 *   --cite-check resolve every `path:line` citation inside a diagram against the
 *               file's `sources:` list (a citation whose file is NOT listed is a
 *               warning — it was never checked), and assert the file is long
 *               enough; warns when the cited line is blank or a lone closing brace,
 *               and when a bare basename matches more than one sources: entry
 *               (ambiguous — qualify the path). Advisory unless --strict-citations is set.
 *   --strict-citations  run citation checks and fail on any diagnostic; requires source access.
 *               Citations listed in <dir>/citation-allowlist.json are exempted from the
 *               revision requirement, counted and printed as "allowlisted (unverifiable)"
 *               rather than as verified; an allowlist entry that matches nothing is stale
 *               and fails the run.
 *   --worktree-citations  read current source bytes instead of declared revisions.
 *   --check-verification  no source access needed: assert VERIFICATION.md was regenerated
 *               against the revisions the topics currently declare, and that the citation
 *               allowlist is well formed and names real topics. This is how a hosted
 *               runner, which cannot resolve cross-repository revisions at all, gates the
 *               freshness of the local --strict-citations run. See docs/diagrams/README.md.
 *   --partial-verification  a whole-tree citation run that cannot reach every
 *               repository the topics declare does NOT write VERIFICATION.md (it
 *               names the absent repositories instead), because its counts would
 *               understate the corpus. This flag writes it anyway, marked as a
 *               partial record listing what was absent; --check-verification
 *               always refuses a partial record.
 *   --revisions-json P  no source access needed: write, per repository key, the
 *               revisions the topics declare for it (frozen panels' included) and
 *               the cited paths at each, as JSON to P. The scheduled citation job
 *               (scripts/diagram-fetch-stamped.cjs) fetches exactly those.
 *   --render    additionally render every mermaid block with Pele (the
 *               sha256-pinned build in scripts/vendor/pele, in-process, no
 *               browser) into <dir>/rendered/<file>/<id>.svg; any parse error
 *               fails the run and is reported as file:block-id with the Mermaid
 *               line, and any render wider than 4500px fails as illegible.
 *   --jobs N    accepted for compatibility; Pele renders synchronously.
 *   --only S    restrict to files whose relative path contains S. Alias and banner
 *               targets are still resolved against the whole tree; the ratchet
 *               staleness check is skipped (it needs the whole tree).
 *   --report P  write a JSON report (totals, size warnings, aliases, frozen panels,
 *               RESOLVED ratchet status, cross-reference resolution) to path P.
 *   --update-resolved-baseline  prune <dir>/resolved-ratchet.json: it creates the
 *               file from the corpus when absent, otherwise it only REMOVES entries
 *               that are stale. It can never add one.
 *   --no-source-paths  skip the sources:/governing: existence checks (hosted CI has no
 *               sibling checkouts); --cite-check is meaningless with it.
 *   --drift-report  measure how far each stamp is behind the code: for every topic not
 *               marked `frozen:`, and each repository it cites, the commits on that
 *               repository's default branch since the stamp that touch a file in the
 *               topic's sources:, and how many cited line ranges have since changed
 *               (scripts/lib/diagram-drift.cjs). Prints a table per area, worst first,
 *               and writes <dir>/DRIFT.md (not under --only). Reports; never fails.
 *   --drift-json P  also write the measurement as JSON to P (implies --drift-report).
 *   --drift-ref K=R measure repository key K against ref R instead of its detected
 *               default branch (repeatable; implies --drift-report).
 *   --max-drift N   fail when a topic has more than N such commits across the
 *               repositories it cites (implies --drift-report). Also fails when
 *               fewer than --min-measured topics (default 1) were measured, and
 *               when a topic cites a repository that could not be measured
 *               (absent, no default branch, stamp missing): a 0 that is not a
 *               count is not within budget.
 *   --min-measured N  the fewest topics a drift run must measure (implies
 *               --drift-report; fails on its own when fewer were measured).
 *
 * Where other repositories are found. `sources:` and `governing:` spell a path
 * into another repository as a sibling of VisionFlow (`../project/src/main.rs`)
 * and keep that spelling everywhere. The directory behind each sibling name is
 * resolved by scripts/lib/diagram-repo-roots.cjs, first match wins:
 *   DIAGRAM_REPO_ROOTS  explicit `name=path` pairs (comma, semicolon or space
 *                       separated); name is a sibling name (`project`) or a
 *                       repository key (`visionclaw`, `agentbox`). Final.
 *   DIAGRAM_REPO_ROOT   a directory of checkouts, tried before the sibling layout;
 *                       setting it turns off the /projects auto-detection.
 *   (sibling layout)    the directory holding this checkout, as before.
 *   /projects           auto-detected, the Stratum workspace layout.
 * Under a root, the sibling name is tried, then its aliases: `project` is also
 * `AR-AI-Knowledge-Graph` (VisionClaw); `codescape` is also VisionClaw's
 * submodule. Every source-reading run prints where each repository was found
 * and which are absent.
 *
 * Exit codes: 0 ok, 1 validation/render error, 2 usage / IO error.
 *
 * Diagram-file contract (one file = one topic, many diagrams):
 *
 *   ---
 *   id: VC-03                      # area prefix + 2-digit number, unique
 *   title: REST request lifecycle
 *   area: visionclaw               # visionclaw | agentbox | estate
 *   governing:                     # governing docs (repo-relative paths, optional #anchor)
 *     - docs/IDENTITY-authority-chain.md
 *   adrs: [ADR-2009, ADR-2011]     # ledger records this file evidences
 *   sources:                       # repo-relative code paths the diagrams were verified against
 *     - src/main.rs
 *     - src/middleware/rbac_gate.rs
 *   verified_commit: b00c28a0d
 *   ---
 *   ## VC-03.1 GET /api/graph/data
 *   ```mermaid
 *   sequenceDiagram
 *   ...
 *   ```
 *
 * Every mermaid block must sit under an H2 whose first token is `<file-id>.<n>`;
 * that token is the diagram id and must be unique across the tree.
 *
 * Repair convention and aliases (scripts/lib/diagram-convention.cjs; the human
 * statement is docs/diagrams/README.md § Repair convention):
 *   - a frozen panel carries, as the first non-blank line under its heading,
 *       > **Superseded** by <PANEL-ID> at <short-sha>.
 *   - a panel containing the word RESOLVED fails unless listed in
 *     <dir>/resolved-ratchet.json (shrink-only); a frozen panel may not carry it.
 *   - topic frontmatter `aliases:` maps an old panel ID to its new one:
 *       aliases:
 *         AB-02.17: AB-44.3
 *   - a topic over 600 lines or 15 panels draws a warning (never a failure).
 * The generated README.md diagram table and COVERAGE.md are build artefacts.
 */

const fs = require('fs');
const path = require('path');
const os = require('os');
const conv = require('./lib/diagram-convention.cjs');
const { createRepoLocator } = require('./lib/diagram-repo-roots.cjs');
const drift = require('./lib/diagram-drift.cjs');

const AREAS = new Set(['visionflow', 'visionclaw', 'agentbox', 'solid-pod-rs', 'nostr-rust-forum', 'dreamlab-ai-website', 'vowl-wasm', 'knowledgegraph', 'visiongraph', 'sidestr-rs', 'ontomark', 'dream-engine', 'visiontouch-rs', 'sealmap', 'codescape', 'visioncraft', 'prose-sanitiser', 'diagram-ir', 'loom', 'ontomark-obsidian', 'vitrine-object-sidecar', 'thg-world-record-attempt', 'wasmvowl', 'stratum', 'estate', 'estate-today']);
// Areas imported from a repository's own narrative corpus (the diagrams-as-code
// skill dialect: "For developers" / "For the business" sections and register
// paragraphs around each diagram). The diagrams-only prose limit does not apply
// to them; instead every `path:line` in their prose is cite-checked exactly as a
// diagram's is, so the narrative is never less verified than the diagrams.
const NARRATIVE_AREAS = new Set(['sealmap', 'dream-engine', 'prose-sanitiser', 'diagram-ir', 'stratum', 'estate-today']);
const SKIP_DIRS = new Set(['hero', 'archive', 'rendered', 'src', 'upgraded', 'regen-2026-06-14', 'triptych-src', '.claude-flow', 'node_modules']);
const SKIP_FILES = new Set(['README.md', 'COVERAGE.md']);
// Hand-written, non-topic files an area may carry beside its topics.
const AREA_SKIP_FILES = new Set(['README.md', 'DECISIONS-TIMELINE.md', 'REGISTER.md']);
const MAX_WIDTH = 4500; // px — wider renders are illegible at any zoom
const REQUIRED = ['id', 'title', 'area', 'governing', 'adrs', 'sources', 'verified_commit'];

function usage(msg) {
  if (msg) console.error(msg);
  console.error('Usage: node scripts/diagram-index-gen.cjs <dir> [--check] [--render] [--cite-check] [--strict-citations] [--worktree-citations] [--check-verification] [--partial-verification] [--revisions-json PATH] [--no-source-paths] [--jobs N] [--only S] [--jev[=diagram]] [--jev-report PATH] [--jev-max N] [--report PATH] [--update-resolved-baseline] [--drift-report] [--drift-json PATH] [--drift-ref KEY=REF] [--reject-deleted-sources] [--max-drift N] [--min-measured N]');
  process.exit(2);
}

const argv = process.argv.slice(2);
if (argv.length < 1) usage();
const root = path.resolve(argv[0]);
const flags = { check: false, render: false, cite: false, jobs: 6, only: null };
for (let i = 1; i < argv.length; i++) {
  const a = argv[i];
  if (a === '--check') flags.check = true;
  else if (a === '--render') flags.render = true;
  else if (a === '--cite-check') flags.cite = true;
  else if (a === '--strict-citations') { flags.cite = true; flags.strictCitations = true; }
  else if (a === '--worktree-citations') { flags.cite = true; flags.worktreeCitations = true; }
  else if (a === '--jobs') flags.jobs = parseInt(argv[++i], 10) || 6;
  else if (a === '--only') flags.only = argv[++i];
  else if (a === '--no-source-paths') flags.noSourcePaths = true; // CI: sibling checkouts absent
  else if (a === '--check-verification') flags.checkVerification = true;
  else if (a === '--partial-verification') flags.partialVerification = true;
  else if (a === '--revisions-json') { flags.revisionsJson = argv[++i]; if (!String(flags.revisionsJson || '').trim()) usage('--revisions-json needs a path'); }
  else if (a === '--jev' || a.startsWith('--jev=')) flags.jev = a === '--jev' ? true : a.slice(6); // opt-in advisory review, see docs/jev-option.md
  else if (a === '--jev-report') flags.jevReport = argv[++i];
  else if (a === '--jev-max') flags.jevMax = parseInt(argv[++i], 10) || 5;
  else if (a === '--report') flags.report = argv[++i];
  else if (a === '--update-resolved-baseline') flags.updateBaseline = true;
  else if (a === '--drift-report') flags.drift = true;
  else if (a === '--drift-json') { flags.drift = true; flags.driftJson = argv[++i]; if (!String(flags.driftJson || '').trim()) usage('--drift-json needs a path'); }
  else if (a === '--drift-ref') { flags.drift = true; (flags.driftRefs = flags.driftRefs || []).push(String(argv[++i] || '')); }
  else if (a === '--min-measured') { flags.drift = true; const n = argv[++i]; if (!/^\d+$/.test(String(n || ''))) usage('--min-measured needs a whole number of topics'); flags.minMeasured = Number(n); }
  else if (a === '--reject-deleted-sources') { flags.drift = true; flags.rejectDeleted = true; }
  else if (a === '--max-drift') { flags.drift = true; const n = argv[++i]; if (!/^\d+$/.test(String(n || ''))) usage('--max-drift needs a whole number of commits'); flags.maxDrift = Number(n); }
  else usage(`unknown flag ${a}`);
}
if (flags.strictCitations && flags.noSourcePaths) usage('--strict-citations requires source paths; do not combine with --no-source-paths');
if (flags.report !== undefined && !String(flags.report || '').trim()) usage('--report needs a path');
if (flags.updateBaseline && flags.only) usage('--update-resolved-baseline judges the whole tree; do not combine with --only');
if (flags.checkVerification && flags.only) usage('--check-verification judges the whole tree; do not combine with --only');
if (flags.partialVerification && (!flags.cite || flags.noSourcePaths || flags.only)) usage('--partial-verification records a whole-tree citation run that could not reach every repository; it needs --cite-check (or --strict-citations), and neither --no-source-paths nor --only');
if (flags.drift && flags.noSourcePaths) usage('--drift-report reads every cited repository; do not combine with --no-source-paths');
if (!fs.existsSync(root) || !fs.statSync(root).isDirectory()) usage(`not a directory: ${root}`);
const repoRoot = path.resolve(root, '..', '..');

// ---------------------------------------------------------------- walk
function walk(dir, out) {
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    if (ent.isDirectory()) {
      if (SKIP_DIRS.has(ent.name) || ent.name.startsWith('.')) continue;
      walk(path.join(dir, ent.name), out);
    } else if (ent.isFile() && ent.name.endsWith('.md')) {
      if (dir === root && SKIP_FILES.has(ent.name)) continue;
      if (dir === root) continue; // topic files live in area subdirs only
      if (AREA_SKIP_FILES.has(ent.name)) continue;
      out.push(path.join(dir, ent.name));
    }
  }
  return out;
}

// ---------------------------------------------------------------- yaml (minimal)
function parseScalar(s) {
  s = s.trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) return s.slice(1, -1);
  return s;
}
function parseInline(s) {
  s = s.trim();
  if (s.startsWith('[') && s.endsWith(']')) {
    const inner = s.slice(1, -1).trim();
    if (!inner) return [];
    return inner.split(',').map(parseScalar).filter(Boolean);
  }
  return parseScalar(s);
}
function parseFrontmatter(text, file, errors) {
  if (!text.startsWith('---\n')) { errors.push(`${file}: missing frontmatter`); return null; }
  const end = text.indexOf('\n---', 4);
  if (end < 0) { errors.push(`${file}: unterminated frontmatter`); return null; }
  const block = text.slice(4, end).split('\n');
  const fm = {};
  let key = null;
  for (const raw of block) {
    if (!raw.trim() || raw.trim().startsWith('#')) continue;
    const m = raw.match(/^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$/);
    if (m) {
      key = m[1];
      fm[key] = m[2].trim() === '' ? [] : parseInline(m[2]);
    } else if (/^\s*-\s+/.test(raw) && key) {
      if (!Array.isArray(fm[key])) fm[key] = [];
      fm[key].push(parseScalar(raw.replace(/^\s*-\s+/, '')));
    } else if (key === 'aliases' && /^\s+\S/.test(raw) && conv.addAliasLine(fm, raw)) {
      // an indented `OLD: NEW` pair under `aliases:`
    } else {
      errors.push(`${file}: unparseable frontmatter line: ${raw}`);
    }
  }
  return { fm, body: text.slice(end + 4) };
}

// ---------------------------------------------------------------- source existence
// Collected per topic and printed once, so a run always states how much of its
// evidence came from a revision rather than from the checkout on disk.
const SOURCE_AT_REVISION = [];
const existsCache = new Map();
// 'worktree' | 'revision' | null. `repoOf` and `shaFor` are the citation
// checker's own resolvers, so a path is judged against exactly the repository
// and sha its citations are judged against.
function existsForTopic(fm, p, frozenRevisions = []) {
  if (fs.existsSync(LOCATOR.physical(p))) return 'worktree';
  const r = repoOf(p);
  if (!r) return null;
  const revisions = [shaFor({ fm }, r.key)];
  if (AREA_REPO[fm.area] === r.key) revisions.push(...frozenRevisions);
  return revisions.some((sha) => sha && existsAtRevision(r, sha)) ? 'revision' : null;
}

function existsAtRevision(r, sha) {
  const key = `${r.abs}:${sha}:${r.rel}`;
  if (existsCache.has(key)) return existsCache.get(key);
  let out = null;
  try {
    require('child_process').execFileSync('git', ['-C', r.abs, 'cat-file', '-e', `${sha}:${r.rel}`], { stdio: 'ignore' });
    out = 'revision';
  } catch { out = null; }
  existsCache.set(key, out);
  return out;
}

// ---------------------------------------------------------------- parse topic files
function parseTopic(file, errors) {
  const rel = path.relative(root, file);
  const text = fs.readFileSync(file, 'utf8');
  const parsed = parseFrontmatter(text, rel, errors);
  if (!parsed) return null;
  const { fm, body } = parsed;
  for (const k of REQUIRED) if (!(k in fm)) errors.push(`${rel}: missing frontmatter field '${k}'`);
  for (const k of ['governing', 'adrs', 'sources']) if (k in fm && !Array.isArray(fm[k])) fm[k] = [fm[k]];
  fm.aliases = conv.normaliseAliases(fm.aliases, rel, errors);
  if (fm.area && !AREAS.has(fm.area)) errors.push(`${rel}: area '${fm.area}' not in ${[...AREAS].join('|')}`);
  const areaDir = rel.split(path.sep)[0];
  if (fm.area && areaDir !== fm.area) errors.push(`${rel}: area '${fm.area}' does not match directory '${areaDir}'`);
  if (fm.id && !/^[A-Z]{2,4}-\d{2,3}$/.test(fm.id)) errors.push(`${rel}: id '${fm.id}' must match /^[A-Z]{2,4}-\\d{2,3}$/`);
  {
    // verified_commit must be a git sha (7-40 hex) or a {repo: sha} map of them. A
    // label such as `worktree-2026-09-07` is not a revision and cannot be checked.
    const v = fm.verified_commit;
    const SHA = /^[0-9a-f]{7,40}$/;
    let ok = false;
    if (typeof v === 'string' && v.trim().startsWith('{')) {
      const pairs = v.trim().slice(1, -1).split(',').map((x) => x.split(':').map((y) => y.trim()));
      ok = pairs.length > 0 && pairs.every(([k, sha]) => k && SHA.test(sha || ''));
    } else if (v && typeof v === 'object') ok = Object.values(v).every((sha) => SHA.test(String(sha)));
    else ok = SHA.test(String(v || ''));
    if (!ok) errors.push(`${rel}: verified_commit '${v}' is not a git sha (7-40 hex) or a {repo: sha} map`);
  }
  {
    // A frozen part: the repositories in `frozen_repositories` are retired, so what
    // the topic says of them is history at its stamp, while the rest of the topic
    // stays maintained. The drift report skips those repositories for this topic.
    // The dated note is required, as for `frozen:`, and the two do not combine.
    const fr = fm.frozen_repositories;
    const note = fm.frozen_repositories_note;
    if (fr !== undefined || note !== undefined) {
      const keys = Array.isArray(fr) ? fr : [];
      const cited = new Set((fm.sources || []).map((s) => { const r = repoOf(String(s).split(':')[0]); return r ? r.key : null; }).filter(Boolean));
      if (!Array.isArray(fr) || keys.length === 0) errors.push(`${rel}: frozen_repositories must be a non-empty list of repository keys, e.g. [agentbox]`);
      for (const k of keys) if (!cited.has(k)) errors.push(`${rel}: frozen_repositories names '${k}', which no entry in sources: is in`);
      if (typeof note !== 'string' || !/^\d{4}-\d{2}-\d{2}\. \S/.test(note)) errors.push(`${rel}: frozen_repositories needs frozen_repositories_note: "YYYY-MM-DD. <why that part is history>"`);
      if (fm.frozen && String(fm.frozen).trim()) errors.push(`${rel}: frozen_repositories with frozen: the whole topic is already frozen`);
    }
  }

  // headings + mermaid blocks
  const lines = body.split('\n');
  const diagrams = [];
  let currentH2 = null;
  let inFence = false, fenceLang = null, fenceStart = 0, buf = [];
  let proseLines = 0;
  // Narrative areas only: prose is cut into units (a paragraph; each list item
  // and table row starts a new one) so a bare `:N` continues the last path in
  // its own unit, never one from an unrelated paragraph.
  const narrative = NARRATIVE_AREAS.has(fm.area);
  const prose = [];
  let unit = null;
  const closeUnit = () => { if (unit) prose.push(unit); unit = null; };
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    if (!inFence) {
      const f = ln.match(/^```(\w*)/);
      if (f) { closeUnit(); inFence = true; fenceLang = f[1]; fenceStart = i; buf = []; continue; }
      const h = ln.match(/^##\s+(\S+)\s*(.*)$/);
      if (h) { closeUnit(); currentH2 = { id: h[1], title: h[2].trim(), line: i }; continue; }
      if (ln.startsWith('#')) { closeUnit(); continue; }
      if (ln.trim() && !ln.trim().startsWith('<!--')) proseLines++;
      if (narrative) {
        if (!ln.trim()) { closeUnit(); continue; }
        if (/^\s*(?:[-*+]|\d+\.|\|)\s/.test(ln) || /^\s*\|/.test(ln)) closeUnit();
        // A range written across two code spans (`P:a`-`b`) is one range, and a
        // sentence's full stop after a line number (`at :12.`) is not a version
        // suffix: without the split the bare-ref matcher skips it unchecked.
        const text = ln.replace(/`([^`\s]+:\d+)`\s*(?:-|–|to)\s*`(\d+)`/g, '$1-$2').replace(/:(\d+)\.(?=\s|$)/g, ':$1 .');
        if (!unit) unit = { id: `${fm.id}.prose@L${i + 1}`, title: 'prose', src: text, line: i + 1, kind: 'prose' };
        else unit.src += '\n' + text;
      }
    } else {
      if (ln.startsWith('```')) {
        inFence = false;
        if (fenceLang === 'mermaid') {
          if (!currentH2) errors.push(`${rel}: mermaid block at line ${fenceStart + 1} has no H2 heading`);
          else {
            const expect = new RegExp(`^${(fm.id || '').replace('-', '\\-')}\\.\\d+$`);
            if (!expect.test(currentH2.id)) errors.push(`${rel}: H2 id '${currentH2.id}' must be '${fm.id}.<n>'`);
            const src = buf.join('\n');
            for (const m of src.matchAll(/rect\s+rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/g)) {
              const lum = 0.299 * +m[1] + 0.587 * +m[2] + 0.114 * +m[3];
              if (lum < 140) errors.push(`${rel}:${currentH2.id} — dark rect fill rgb(${m[1]},${m[2]},${m[3]}) makes message text unreadable on the light render; use a pastel (luminance >= 140)`);
            }
            if (/^\s*(mindmap|pie|quadrantChart|timeline|journey)\b/m.test(src)) errors.push(`${rel}:${currentH2.id} — forbidden diagram kind (no information density)`);
            diagrams.push({ id: currentH2.id, title: currentH2.title, src, line: fenceStart + 1, kind: (buf[0] || '').trim().split(/\s/)[0] });
          }
        }
        continue;
      }
      buf.push(ln);
    }
  }
  closeUnit();
  if (inFence) errors.push(`${rel}: unterminated code fence`);
  if (diagrams.length === 0) errors.push(`${rel}: no mermaid diagrams`);
  // The Superseded banner is convention, not prose: freezing a panel must not trip the cap.
  const bodyStart = text.slice(0, text.length - body.length).split('\n').length;
  const pan = conv.extractPanels(body, fm.id, bodyStart);
  for (const pr of pan.problems) errors.push(`${rel}:${pr}`);
  for (const d of diagrams) { const pp = pan.panels.find((x) => x.id === d.id); if (pp && pp.banner && pp.banner.frozenAt) d.frozenAt = pp.banner.frozenAt; }
  // Frozen panels can keep citing files deleted from the topic's current
  // revision. The strict citation check still checks each citation at its own revision.
  const frozenRevisions = new Set(diagrams.map((d) => d.frozenAt).filter(Boolean));
  let atRevision = 0;
  const judge = (p, what, revisions) => {
    if (flags.noSourcePaths) return;
    const where = existsForTopic(fm, p, revisions);
    if (!where) errors.push(`${rel}: ${what} does not exist: ${p}`);
    else if (where === 'revision') atRevision++;
  };
  for (const source of fm.sources || []) judge(source.split(':')[0], 'source path', frozenRevisions);
  for (const doc of fm.governing || []) judge(doc.split('#')[0], 'governing doc');
  if (atRevision) SOURCE_AT_REVISION.push(`${rel}: ${atRevision} source(s) exist at a declared revision but not in the working tree`);
  proseLines -= pan.panels.filter((p) => p.banner).length;
  if (!narrative && proseLines > diagrams.length * 3) errors.push(`${rel}: ${proseLines} prose lines for ${diagrams.length} diagrams — this tree is diagrams-only (max 3 lines per diagram; narrative areas: ${[...NARRATIVE_AREAS].join(', ')})`);
  const lineCount = text.split('\n').length - (text.endsWith('\n') ? 1 : 0);
  return { file, rel, sourceDigest: sha256(text), fm, diagrams, prose, panels: pan.panels, headings: pan.headings, lineCount, body };
}

// ---------------------------------------------------------------- citation check
// Every fact in this tree is anchored as a `path:line` (or `path:a-b`) inside a
// participant, message or Note. The path is usually written short (a basename or
// a trailing fragment), so resolve it against the file's own `sources:` list.
const CITE_RE = /([A-Za-z0-9_./-]*[A-Za-z0-9_-]\.[A-Za-z0-9]{1,12}):(\d+)(?:\s*-\s*(\d+))?/g;

// ── Revision-pinned reads ────────────────────────────────────────────────────
// Citations are verified against the topic's DECLARED revision, not the working
// tree: another session's uncommitted edits must not flag a correct anchor, and a
// stamp must mean "true at that sha". Repo of a source path = longest matching
// prefix below; sha = the topic's verified_commit (string → the area's own repo
// only; {repo: sha} map → by key, case-insensitive). Unknown sha or non-git path
// falls back to the working tree.
const REPO_PREFIXES = [
  { key: 'agentbox', prefix: '../project/agentbox/' },
  { key: 'unmute', prefix: '../project/voice-stack/unmute/' },   // nested repo, not tracked by visionclaw
  { key: 'codescape', prefix: '../project/codescape/' },         // git submodule since ADR-2143 A5: its own repository and revision
  { key: 'codescape', prefix: '../codescape/' },                 // standalone checkout of the same repository; each topic pins its own revision
  { key: 'visionclaw', prefix: '../project/' },
  { key: 'solid-pod-rs', prefix: '../solid-pod-rs/' },
  { key: 'nostr-rust-forum', prefix: '../nostr-rust-forum/' },
  { key: 'dreamlab-ai-website', prefix: '../dreamlab-ai-website/' },
  { key: 'vowl-wasm', prefix: '../vowl-wasm/' },
  { key: 'knowledgegraph', prefix: '../knowledgeGraph/' },
  { key: 'visiongraph', prefix: '../visionGraph/' },
  { key: 'ontomark', prefix: '../ontomark/' },
  { key: 'ontomark-obsidian', prefix: '../ontomark-obsidian/' }, // separate host repository and engine consumer
  { key: 'visiontouch-rs', prefix: '../visiontouch-rs/' },
  { key: 'ruview', prefix: '../RuView/' },
  { key: 'wasmvowl', prefix: '../WasmVOWL/' },
  { key: 'loom', prefix: '../loom/' },
  { key: 'sidestr-rs', prefix: '../sidestr-rs/' },
  { key: 'dream-engine', prefix: '../dream-engine/' },
  { key: 'sealmap', prefix: '../sealmap/' },
  { key: 'visioncraft', prefix: '../visioncraft/' },
  { key: 'dream-machine', prefix: '../dream-machine/' },
  { key: 'prose-sanitiser', prefix: '../prose-sanitiser/' },
  { key: 'diagram-ir', prefix: '../diagram-ir/' },
  { key: 'vitrine-object-sidecar', prefix: '../vitrine-object-sidecar/' },
  { key: 'thg-world-record-attempt', prefix: '../THG-world-record-attempt/' },
  { key: 'stratum', prefix: '../stratum/' },
  { key: 'visionflow', prefix: '' },
];
// Where each sibling is checked out (sibling layout, DIAGRAM_REPO_ROOT, /projects,
// or DIAGRAM_REPO_ROOTS pairs): see scripts/lib/diagram-repo-roots.cjs. The
// prefixes above stay the corpus's spelling; only the directory behind them moves.
let LOCATOR;
try { LOCATOR = createRepoLocator({ repoRoot, prefixes: REPO_PREFIXES }); }
catch (e) { usage(e.message); }
const AREA_REPO = { visionflow: 'visionflow', visionclaw: 'visionclaw', agentbox: 'agentbox', 'solid-pod-rs': 'solid-pod-rs', 'nostr-rust-forum': 'nostr-rust-forum', 'dreamlab-ai-website': 'dreamlab-ai-website', 'vowl-wasm': 'vowl-wasm', knowledgegraph: 'knowledgegraph', visiongraph: 'visiongraph', 'sidestr-rs': 'sidestr-rs', ontomark: 'ontomark', 'dream-engine': 'dream-engine' , 'visiontouch-rs': 'visiontouch-rs', sealmap: 'sealmap', codescape: 'codescape', visioncraft: 'visioncraft', 'prose-sanitiser': 'prose-sanitiser', 'diagram-ir': 'diagram-ir', loom: 'loom', 'ontomark-obsidian': 'ontomark-obsidian', 'vitrine-object-sidecar': 'vitrine-object-sidecar', 'thg-world-record-attempt': 'thg-world-record-attempt', wasmvowl: 'wasmvowl', stratum: 'stratum' };
function repoOf(p) {
  const clean = p.replace(/^\.\//, '');
  for (const r of REPO_PREFIXES) if (r.prefix && clean.startsWith(r.prefix)) return { key: r.key, prefix: r.prefix, rel: clean.slice(r.prefix.length), abs: LOCATOR.dirFor(r) };
  if (!clean.startsWith('../')) return { key: 'visionflow', rel: clean, abs: repoRoot };
  return null;
}
// Every repository outside VisionFlow that the topics' `sources:` and
// `governing:` paths reach, where it was found, and which topics need it. A run
// that judges citations must be able to say what it could not read.
function declaredRepositories(topics) {
  const out = new Map();
  for (const t of topics) {
    const paths = [...(t.fm.sources || []).map((s) => String(s).split(':')[0]), ...(t.fm.governing || []).map((g) => String(g).split('#')[0])];
    for (const p of paths) {
      const clean = p.replace(/^\.\//, '');
      if (!clean.startsWith('../')) continue;
      const seg = clean.split('/')[1];
      const r = repoOf(clean);
      const key = r ? r.key : `../${seg}`;
      if (!out.has(key)) {
        const sib = LOCATOR.sibling(seg);
        const dir = r ? r.abs : sib.dir;
        let present = false;
        try { present = fs.statSync(dir).isDirectory(); } catch { present = false; }
        const pinned = r && LOCATOR.pairs.has(r.key);
        out.set(key, { key, dir, spelt: r ? r.prefix : `../${seg}/`, present, via: pinned ? 'DIAGRAM_REPO_ROOTS' : sib.via, as: pinned || sib.as === seg ? null : sib.as, topics: new Set() });
      }
      out.get(key).topics.add(t.fm.id);
    }
  }
  return [...out.values()].sort((a, b) => a.key.localeCompare(b.key));
}
function printRepositories(repos) {
  const absent = repos.filter((r) => !r.present);
  console.log(`repositories: ${repos.length} declared outside VisionFlow, ${repos.length - absent.length} present, ${absent.length} absent`);
  for (const r of repos) {
    if (r.present) console.log(`  ${r.key}: ${r.dir} (${r.via}${r.as ? `, as ${r.as}` : ''})`);
    else console.log(`  ${r.key}: ABSENT — ${r.spelt} not found (${r.topics.size} topic${r.topics.size === 1 ? '' : 's'})`);
  }
}
function shaFor(t, repoKey) {
  if (FROZEN_SHA && AREA_REPO[t.fm.area] === repoKey) return FROZEN_SHA;
  const v = t.fm.verified_commit;
  if (!v) return null;
  if (typeof v === 'string' && v.trim().startsWith('{')) {
    for (const pair of v.trim().slice(1, -1).split(',')) {
      const [k, sha] = pair.split(':').map((x) => x.trim());
      if (k && sha && k.toLowerCase() === repoKey) return sha;
    }
    return null;
  }
  if (typeof v === 'object') { for (const [k, sha] of Object.entries(v)) if (k.toLowerCase() === repoKey) return sha; return null; }
  return AREA_REPO[t.fm.area] === repoKey && /^[0-9a-f]{7,40}$/.test(String(v)) ? String(v) : null;
}
const revCache = new Map();
let CURRENT_TOPIC = null;
// A frozen panel's citations are read at the revision its banner names (`frozen at`),
// not at the topic's verified_commit, which has moved on. Set per diagram; applies
// to the topic's own repository only (other repositories in a {repo: sha} map keep the topic's sha).
let FROZEN_SHA = null;
// Every path that does NOT end in 'revision' means the bytes judged were the
// working tree's, not the declared revision's. That fallback is why a corpus
// can report zero warnings while a slice of it was never verified against any
// commit, so each reason is named and counted rather than silently absorbed.
const UNVERIFIED_REASON = {
  'no-repo-mapping': 'its repository has no entry in REPO_PREFIXES, so no declared revision can apply',
  'no-sha-for-repo': 'its repository is absent from this topic\'s verified_commit map',
  'revision-read-failed': 'the declared revision does not contain that file (bad sha, or the file did not exist yet)',
};
function revisionLines(t, p) {
  const r = repoOf(p);
  let resolution = null, sha = null;
  if (flags.worktreeCitations) resolution = 'worktree-flag';
  else if (!r) resolution = 'no-repo-mapping';
  else {
    sha = shaFor(t, r.key);
    if (!sha) resolution = 'no-sha-for-repo';
  }
  const key = `${sha || resolution || 'WT'}:${p}`;
  if (revCache.has(key)) return revCache.get(key);
  let lines = null;
  if (sha) {
    try {
      const out = require('child_process').execFileSync('git', ['-C', r.abs, 'show', `${sha}:${r.rel}`], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], maxBuffer: 64 * 1024 * 1024 });
      lines = out.split('\n');
      resolution = 'revision';
    } catch { lines = null; resolution = 'revision-read-failed'; }
  }
  if (!lines) { try { lines = fs.readFileSync(LOCATOR.physical(p), 'utf8').split('\n'); } catch { lines = null; } }
  const res = { lines, resolution, repoKey: r ? r.key : null, sha };
  revCache.set(key, res);
  return res;
}
// ── The citation allowlist ───────────────────────────────────────────────────
// Some citations can never be verified at a declared revision because the file
// they name exists in no commit — a gitignored build artefact is the honest
// case. Refusing them forever keeps the strict gate red; ignoring them silently
// is the failure mode this whole checker exists to prevent. So they are named,
// one per citation, in <dir>/citation-allowlist.json with a reason, and then
// counted and printed SEPARATELY from what was actually verified.
//
// A sidecar JSON rather than a frontmatter field: the frontmatter parser above
// is a flat scalar/list reader with no nested maps, so a {path, line, reason}
// record cannot be expressed in a topic's frontmatter without growing a YAML
// implementation; and a debt register wants one reviewable surface.
const ALLOWLIST_FILE = path.join(root, 'citation-allowlist.json');
function loadAllowlist(errors) {
  if (!fs.existsSync(ALLOWLIST_FILE)) return [];
  let doc;
  try { doc = JSON.parse(fs.readFileSync(ALLOWLIST_FILE, 'utf8')); }
  catch (e) { errors.push(`citation-allowlist.json: not valid JSON (${e.message})`); return []; }
  if (!doc || !Array.isArray(doc.allow)) { errors.push('citation-allowlist.json: missing an `allow` array'); return []; }
  const out = [];
  doc.allow.forEach((e, i) => {
    const at = `citation-allowlist.json: allow[${i}]`;
    if (!e || typeof e !== 'object') { errors.push(`${at} is not an object`); return; }
    for (const k of ['topic', 'path', 'reason']) if (typeof e[k] !== 'string' || !e[k].trim()) { errors.push(`${at} is missing a non-empty '${k}'`); return; }
    if ('diagram' in e && typeof e.diagram !== 'string') { errors.push(`${at} has a non-string 'diagram'`); return; }
    if ('line' in e && !Number.isInteger(e.line)) { errors.push(`${at} has a non-integer 'line'`); return; }
    if (e.diagram && !e.diagram.startsWith(e.topic + '.')) { errors.push(`${at} names diagram '${e.diagram}', which is not in topic '${e.topic}'`); return; }
    out.push({ ...e, used: 0, index: i });
  });
  return out;
}
let ALLOWLIST = [];
// `cited` is the path as written in the diagram, `src` the sources: entry it
// resolved to (absent when it resolved to nothing). Either may be named.
function allowMatch(topic, diagramId, cited, src, line) {
  const n = Number(line);
  for (const e of ALLOWLIST) {
    if (e.topic !== topic.fm.id) continue;
    if (e.diagram && e.diagram !== diagramId) continue;
    if ('line' in e && e.line !== n) continue;
    const p = e.path;
    const namesIt = [cited, src].filter(Boolean).some((c) => c === p || c.endsWith('/' + p) || p.endsWith('/' + c));
    if (!namesIt) continue;
    e.used++;
    return e;
  }
  return null;
}

// Reset per citeCheck run; surfaced on the summary line and in COVERAGE.md.
let CITE_STATS = null;
// Citations the gate resolved, kept for the Jev option (VF-06-S1-02): the same
// file, lines and diagram line the gate judged, so Jev reviews exactly what passed.
const CITE_RESOLVED = [];
let CITE_LINE = '';
// Allowlisted citations: reported, never failed. Kept apart from `warnings` so
// that --strict-citations, which turns every warning into an error, cannot turn
// a waiver into one.
let CITE_NOTES = [];
// Resolved live citations, for the drift report.
const DRIFT_CITES = [];
function newCiteStats() { return { checked: 0, unverified: 0, unresolvable: 0, allowlisted: 0, byReason: {}, byTopic: {} }; }

// ── The citation set each topic makes ─────────────────────────────────────────
// Per topic file: one token per citation, `<panel> <repo>@<sha>:<path>:<a>[-<b>]`
// (or `<panel> ?<as written>` for one that resolves to no sources: entry), and,
// when the bytes were read, the cited lines themselves. The tokens are computed
// from the topic text and frontmatter alone, so a hosted runner with no other
// repository can recompute them; that is what binds VERIFICATION.md to the
// citations rather than only to the revisions. The content is recorded by the
// local run that read it and cannot be recomputed without the repositories.
// A prose unit's id carries its line number, so prose citations are keyed by
// `<topic>.prose` instead: moving a paragraph is not a citation change.
let CITE_SET = new Map();
// Set by --check-verification without --cite-check: enumerate citations, read nothing.
let CITE_COLLECT_ONLY = false;
const sha256 = (s) => require('crypto').createHash('sha256').update(s).digest('hex');
function citationDigests(topics) {
  const out = new Map();
  for (const t of topics) {
    const e = CITE_SET.get(t.rel) || { tokens: [], content: [] };
    out.set(t.rel, {
      count: e.tokens.length,
      set: sha256([...e.tokens].sort().join('\n')),
      content: sha256([...e.content].sort().join('\n\0')),
    });
  }
  return out;
}
const DIGESTS_ANCHOR = '<!-- citation-digests: v1 -->';
const SUMMARY_RE = /<!-- verification-summary: verified=(\d+) repositories=(\d+) date=(\d{4}-\d{2}-\d{2}) -->/;
// The one sentence that says what a green CI run means, used verbatim in the
// gate's output, the record's header and docs/diagrams/README.md.
const ciMeaning = (n, date, k) => `${n} citations recorded as verified on ${date} against ${k} repositories; CI checks that the record matches the citations and does not re-resolve them`;

// The set of revisions the tree currently declares, as sorted `repo@sha` tokens.
// Derived from frontmatter alone, so it is computable without any source access —
// which is what lets a hosted runner check that VERIFICATION.md is current.
function declaredRevisions(topics) {
  const vcs = new Set();
  for (const t of topics) {
    const v = t.fm.verified_commit;
    if (v && typeof v === 'object') for (const [k, sha] of Object.entries(v)) vcs.add(`${k}@${sha}`);
    else if (typeof v === 'string' && v.trim().startsWith('{')) {
      // inline-map form kept as a string by the frontmatter parser: {repo: sha, repo: sha}
      for (const pair of v.trim().slice(1, -1).split(',')) { const [k, sha] = pair.split(':').map((x) => x.trim()); if (k && sha) vcs.add(`${k}@${sha}`); }
    } else vcs.add(String(v));
  }
  return [...vcs].sort();
}
const REVISIONS_ANCHOR = '<!-- declared-revisions: ';

// Per repository key: the revisions topics declare for it and the paths they
// cite there, from frontmatter alone. A sha may be short, as written.
function revisionsByRepository(topics) {
  const out = {};
  for (const t of topics) {
    const frozen = [...new Set(t.diagrams.map((d) => d.frozenAt).filter(Boolean))];
    const paths = [...(t.fm.sources || []).map((x) => String(x).split(':')[0]), ...(t.fm.governing || []).map((g) => String(g).split('#')[0])];
    for (const p of paths) {
      const r = repoOf(p);
      if (!r) continue;
      const shas = [shaFor(t, r.key), ...(AREA_REPO[t.fm.area] === r.key ? frozen : [])].filter(Boolean);
      const e = (out[r.key] = out[r.key] || { prefix: r.prefix || '', revisions: {} });
      for (const sha of shas) (e.revisions[sha] = e.revisions[sha] || new Set()).add(r.rel);
    }
  }
  for (const e of Object.values(out)) for (const sha of Object.keys(e.revisions)) e.revisions[sha] = [...e.revisions[sha]].sort();
  return out;
}

const PARTIAL_ANCHOR = '<!-- partial-record: ';
function writeVerificationReport(st, topics, repos = []) {
  const absent = repos.filter((r) => !r.present);
  // The repositories outside VisionFlow the run found on disk (VisionFlow, this
  // checkout, is always read and not counted, as in the run's own summary line).
  const reached = repos.filter((r) => r.present).length;
  const date = new Date().toISOString().slice(0, 10);
  const rows = Object.entries(st.byTopic).filter(([, r]) => r.unverified || r.unresolvable || r.allowlisted).sort();
  const out = [
    '<!-- GENERATED BY scripts/diagram-index-gen.cjs --cite-check — DO NOT EDIT BY HAND -->',
    '# Citation verification',
    '',
    `<!-- verification-summary: verified=${st.checked} repositories=${reached} date=${date} -->`,
    `**${ciMeaning(st.checked, date, reached)}.**`,
    '',
    `The resolution below was done by a local run with VisionFlow and the ${reached} other repositories the topics cite checked out${absent.length ? ` (${absent.length} more absent)` : ''}.`,
    'No CI job repeats it: `.github/workflows/diagram-index.yml` runs',
    '`--check-verification`, which recomputes from the topics alone the revisions they',
    'declare and, per topic, the digest of every citation it makes, and refuses this',
    'file when either differs from what is recorded here. So a citation added, removed',
    'or renumbered without a new local run fails CI; whether the cited lines say what',
    'the diagrams claim is known only from the local run recorded here.',
    '',
    'What the last local `--cite-check` run actually resolved. A citation counts as',
    'verified only when its bytes were read from the revision its topic declares',
    '(`git show <sha>:<path>`). Anything else was read from the working tree, which',
    'means it was judged against whatever happens to be checked out, not against a',
    'commit. That distinction is invisible in a warning count, which is why it is',
    'stated here: a green run reports what it checked, not merely that nothing objected.',
    '',
    ...(absent.length ? [
      `${PARTIAL_ANCHOR}${absent.map((r) => r.key).join(' ')} -->`,
      '',
      `**This is a partial record.** It was written on purpose (\`--partial-verification\`) by a run that could not reach ${absent.length} of the repositories the topics cite, so every citation into them is counted unresolvable below and nothing about them was verified. \`--check-verification\` refuses this file; regenerate it on a machine with every repository checked out.`,
      '',
      '| Absent repository | Spelt in sources: | Topics |',
      '|---|---|---|',
      ...absent.map((r) => `| ${r.key} | \`${r.spelt}\` | ${r.topics.size} |`),
      '',
    ] : []),
    `- **${st.checked}** verified at the declared revision`,
    `- **${st.unverified}** unverified (read from the working tree)`,
    `- **${st.unresolvable}** unresolvable (never checked at all)`,
    `- **${st.allowlisted}** allowlisted (unverifiable), waived by [citation-allowlist.json](citation-allowlist.json)`,
    '',
    'An allowlisted citation names a file that exists in no commit, so no declared',
    'revision can ever contain it. It is waived by name, one entry per citation, with',
    'a reason; it is never counted as verified. The line checks still applied to it.',
    '',
    `${REVISIONS_ANCHOR}${declaredRevisions(topics).join(' ')} -->`,
    '',
    'The comment above records the revisions the tree declared when this file was',
    'written. `--check-verification` recomputes it from the topics and refuses a',
    'mismatch, so a topic re-stamped without a new local run fails CI. It does the',
    'same with the citation digests at the end of this file.',
    '',
  ];
  for (const [reason, n] of Object.entries(st.byReason).sort((a, b) => b[1] - a[1])) {
    out.push(`Unverified, ${n}: ${UNVERIFIED_REASON[reason] || reason}.`);
    out.push('');
  }
  if (rows.length) {
    out.push('| Topic | unverified | unresolvable | allowlisted |', '|---|---|---|---|');
    for (const [rel, r] of rows) out.push(`| [${rel}](${rel}) | ${r.unverified} | ${r.unresolvable} | ${r.allowlisted} |`);
    out.push('');
  } else {
    out.push('Every citation in the tree resolved against its declared revision.', '');
  }
  out.push(
    '## Citation digests',
    '',
    'Per topic file: how many citations it makes, the sha256 of its citation set (each',
    '`<panel> <repo>@<sha>:<path>:<lines>`, sorted) and the sha256 of the cited lines',
    'this run read. `--check-verification` recomputes the first two from the topic and',
    'refuses any difference; the third is the record of what was read and needs the',
    'repositories to recompute.',
    '',
    DIGESTS_ANCHOR,
    '| Topic | Citations | Citation set (sha256) | Resolved content (sha256) |',
    '|---|---|---|---|',
  );
  for (const [rel, d] of [...citationDigests(topics)].sort((a, b) => a[0].localeCompare(b[0]))) out.push(`| \`${rel}\` | ${d.count} | ${d.set} | ${d.content} |`);
  out.push('');
  fs.writeFileSync(path.join(root, 'VERIFICATION.md'), out.join('\n'));
  console.log(absent.length ? `wrote VERIFICATION.md (PARTIAL: ${absent.length} repositor${absent.length === 1 ? 'y' : 'ies'} absent)` : 'wrote VERIFICATION.md');
}
function bumpTopic(t, k) {
  const r = (CITE_STATS.byTopic[t.rel] = CITE_STATS.byTopic[t.rel] || { checked: 0, unverified: 0, unresolvable: 0, allowlisted: 0 });
  r[k]++;
}
function citeCheck(topics) {
  const warnings = [];
  CITE_STATS = newCiteStats();
  CITE_NOTES = [];
  let linesOf = (p) => revisionLines(CURRENT_TOPIC, p); // bound per topic below
  // Bare `:NNN` (no path) is a continuation of the last path cited earlier on
  // the SAME line/label (`proxy.mjs:100<br/>verify :340`); with no path on the
  // line it is unresolvable (or a port) and is reported as such. Previously
  // bare cites were never resolved and never checked (23 % of all citations).
  // The lookahead keeps `:1.2` (a version, a decimal) out, but must not reject a
  // citation that ends a sentence (`…at :936.`): that skipped real line numbers.
  const BARE_RE = /(^|[^A-Za-z0-9_./:-]):(\d+)(?:\s*-\s*(\d+))?(?!\d|\.\d)/g;
  CITE_SET = new Map();
  for (const t of topics) {
    CURRENT_TOPIC = t;
    const entry = { tokens: [], content: [] };
    CITE_SET.set(t.rel, entry);
    for (const d of [...t.diagrams, ...(t.prose || [])]) {
      FROZEN_SHA = d.frozenAt || null;
      const panel = d.kind === 'prose' ? `${t.fm.id}.prose` : d.id;
      const range = (a, b) => `${a}${b ? '-' + b : ''}`;
      const check = (cited, a, b, offset) => {
        if (/^\d+(\.\d+)+$/.test(cited)) return; // host:port such as 127.0.0.1:8080, not a citation
        // Record the citation before anything can return early: the set must hold
        // every citation the topic makes, resolved or not, waived or not.
        const srcPathsAll = (t.fm.sources || []).map((s) => s.split(':')[0]);
        const exactAll = srcPathsAll.filter((sp) => sp === cited || sp === './' + cited);
        const hitsAll = exactAll.length ? exactAll : srcPathsAll.filter((sp) => sp.endsWith('/' + cited));
        let token;
        if (hitsAll.length !== 1) token = `${panel} ?${cited}:${range(a, b)}`;
        else {
          const r = repoOf(hitsAll[0]);
          token = r ? `${panel} ${r.key}@${shaFor(t, r.key) || '-'}:${r.rel}:${range(a, b)}` : `${panel} ?${hitsAll[0]}:${range(a, b)}`;
        }
        entry.tokens.push(token);
        if (CITE_COLLECT_ONLY) return;
        if (b && Number(b) < Number(a)) warnings.push(`${t.rel}:${panel} — ${cited}:${a}-${b} is a reversed range`);
        const recordContent = (lines) => {
          if (!lines) { entry.content.push(`${token}\n<unread>`); return; }
          const lo = Number(a), hi = Number(b || a);
          entry.content.push(`${token}\n${lines.slice(lo - 1, hi).join('\n')}`);
        };
        if (hitsAll.length !== 1) recordContent(null);
        else recordContent(linesOf(hitsAll[0]).lines);
        // An allowlisted citation is waived, counted apart and printed as such.
        // Returns true when the caller should stop: the diagnostic it was about
        // to raise is the one the allowlist exists to waive.
        const waive = (src) => {
          const e = allowMatch(t, d.id, cited, src, a);
          if (!e) return false;
          CITE_STATS.allowlisted++;
          bumpTopic(t, 'allowlisted');
          CITE_NOTES.push(`${t.rel}:${d.id} — ${src || cited}:${a} allowlisted (unverifiable): ${e.reason}`);
          return true;
        };
        // Exact match wins over suffix match: a repo-root file (README.md) is a
        // suffix of every deeper twin, so `README.md:12` must resolve to it alone.
        const srcPaths = (t.fm.sources || []).map((s) => s.split(':')[0]);
        const exact = srcPaths.filter((sp) => sp === cited || sp === './' + cited);
        const hits = exact.length ? exact : srcPaths.filter((sp) => sp.endsWith('/' + cited));
        if (hits.length === 0) { if (waive(null)) return; CITE_STATS.unresolvable++; bumpTopic(t, 'unresolvable'); warnings.push(`${t.rel}:${d.id} — ${cited}:${a} cites a file that is not in this topic's sources: (unresolvable, never checked)`); return; }
        if (hits.length > 1) { if (waive(null)) return; CITE_STATS.unresolvable++; bumpTopic(t, 'unresolvable'); warnings.push(`${t.rel}:${d.id} — ${cited}:${a} is ambiguous: matches ${hits.length} sources: entries`); return; }
        const src = hits[0];
        const { lines, resolution } = linesOf(src);
        if (lines && jevWanted()) {
          const lo = Number(a), hi = Number(b || a), cl = [];
          for (let i = lo; i <= hi && i <= lines.length; i++) cl.push({ n: i, t: lines[i - 1] || '' });
          CITE_RESOLVED.push({ topic: t.rel, where: d.id, claim: CITE_LINE.trim().slice(0, 400), cite: `${src}:${a}${b ? '-' + b : ''}`, file: src, lines: cl });
        }
        if (!lines) { if (waive(src)) return; CITE_STATS.unresolvable++; bumpTopic(t, 'unresolvable'); warnings.push(`${t.rel}:${d.id} — ${src} could not be read`); return; }
        // Judged against working-tree bytes rather than the declared revision:
        // the line checks below still run, but this citation is NOT verified.
        // An allowlisted citation is waived HERE, not earlier: the line checks
        // below still run against the working-tree bytes, because the waiver is
        // of the revision requirement alone, never of whether the line is right.
        if (resolution !== 'revision' && resolution !== 'worktree-flag') {
          if (!waive(src)) {
            CITE_STATS.unverified++;
            CITE_STATS.byReason[resolution] = (CITE_STATS.byReason[resolution] || 0) + 1;
            bumpTopic(t, 'unverified');
            warnings.push(`${t.rel}:${d.id} — ${src}:${a} was read from the working tree, not the declared revision: ${UNVERIFIED_REASON[resolution] || resolution} (unverified)`);
          }
        } else if (resolution === 'revision') {
          CITE_STATS.checked++; bumpTopic(t, 'checked');
          // The drift report measures live panels against their topic's stamp; a
          // frozen panel is read at its own revision and is left out.
          if (!d.frozenAt) DRIFT_CITES.push({ topic: t, panel, src, a, b, line: CITE_LINE, offset });
        }
        // Both endpoints must exist; only the anchor line's CONTENT is judged —
        // a range legitimately ends on a closing brace.
        for (const n of [a, b].filter(Boolean).map(Number)) {
          if (n > lines.length) warnings.push(`${t.rel}:${d.id} — ${src}:${n} past EOF (file has ${lines.length} lines)`);
        }
        const n = Number(a);
        if (n <= lines.length) {
          const txt = (lines[n - 1] || '').trim();
          if (!txt) warnings.push(`${t.rel}:${d.id} — ${src}:${n} is blank`);
          else if (/^[)\]}>;,]+$/.test(txt)) warnings.push(`${t.rel}:${d.id} — ${src}:${n} is punctuation only ('${txt}')`);
        }
      };
      // A literal \n inside a classDiagram `note for` runs straight into the path
      // (`…\npath.rs:NN`) and CITE_RE would swallow the `n`; split on it first.
      const text = d.src.replace(/\\n/g, '\n');
      // sequenceDiagram convention: `participant X as Label<br/>path:NN` binds a
      // file to X; a message `X->>Y: … (:NNN)` or `Note over X,Y: … :NNN` with a
      // bare line then means that line in the SENDER's (first named) file.
      const partFile = new Map();   // participant id → bound file, or null when declared without a path
      for (const pm of text.matchAll(/^[ \t]*(?:participant|actor)\s+(\w+)(?:\s+as\s+(.+))?$/gm)) {
        const c = new RegExp(CITE_RE.source).exec(pm[2] || '');
        partFile.set(pm[1], c ? c[1] : null);
      }
      // Returns a file, or the string 'UNBOUND' when the line's participant is
      // declared WITHOUT a path — a bare ref there must not silently inherit the
      // last path in the diagram (it lands on a real line of the wrong file).
      const lineContext = (line) => {
        const msg = /^[ \t]*(\w+)\s*(?:-->>|->>|-->|->|--x|-x|--\)|-\))\s*[+-]?\s*(\w+)\s*:/.exec(line);
        const note = /^[ \t]*Note\s+(?:over|left of|right of)\s+(\w+)(?:\s*,\s*(\w+))?\s*:/.exec(line);
        const ids = msg ? [msg[1], msg[2]] : note ? [note[1], note[2]].filter(Boolean) : [];
        if (!ids.length) return null;
        for (const id of ids) if (partFile.get(id)) return partFile.get(id);
        return ids.some((id) => partFile.has(id)) ? 'UNBOUND' : null;
      };
      // Fallback for flowchart nodes and alt/loop/else lines: a bare :NNN continues
      // the most recent path cited earlier in the diagram (document order).
      let lastPath = null;
      for (const rawLine of text.split('\n')) {
        CITE_LINE = rawLine;
        // `:987,1053,1060` cites three lines; expand so every number is checked.
        const line = rawLine.replace(/:(\d+)((?:,\s*\d+)+)/g, (m0, a, rest) => ':' + a + rest.replace(/,\s*(\d+)/g, ' :$1'));
        const paths = [];
        const stripped = line.replace(CITE_RE, (m0, cited, a, b, off) => {
          paths.push({ cited, off });
          lastPath = cited;
          check(cited, a, b, off + cited.length);
          return ' '.repeat(m0.length);
        });
        for (const bm of stripped.matchAll(BARE_RE)) {
          const off = bm.index + bm[1].length;
          const before = paths.filter((p) => p.off < off);
          const lc = before.length ? null : lineContext(line);
          if (lc === 'UNBOUND') { entry.tokens.push(`${panel} ?unbound:${range(bm[2], bm[3])}`); warnings.push(`${t.rel}:${d.id} — bare :${bm[2]} on a message whose participant is declared without a path (bind the participant to a file, or qualify the ref)`); continue; }
          const ctx = before.length ? before[before.length - 1].cited : (lc || lastPath);
          if (!ctx) { entry.tokens.push(`${panel} ?bare:${range(bm[2], bm[3])}`); warnings.push(`${t.rel}:${d.id} — bare :${bm[2]} has no path anywhere before it in the diagram (qualify it, or reword if it is a port)`); continue; }
          check(ctx, bm[2], bm[3], off);
        }
      }
    }
  }
  FROZEN_SHA = null;
  // An allowlist entry that matches nothing is stale: the citation it waived has
  // been fixed, renumbered or deleted. Left alone it silently broadens over time
  // into a blanket waiver, so it fails the run instead. (--only sees part of the
  // tree, so a miss there means nothing.)
  if (!flags.only) {
    for (const e of ALLOWLIST) {
      if (e.used) continue;
      const at = `${e.topic}${e.diagram ? ' ' + e.diagram : ''} ${e.path}${'line' in e ? ':' + e.line : ''}`;
      warnings.push(`citation-allowlist.json: allow[${e.index}] (${at}) matched no citation — it is stale; remove it`);
    }
  }
  return warnings;
}

// A relocation that preserves a line's text preserves whatever the citation
// meant — including a citation that was already pointing at the wrong line. The
// one cheap check that catches THAT: a participant labelled with a function name
// should cite a line inside (or immediately above) that function's definition.
const PART_RE = /^[ \t]*(?:participant|actor)\s+\w+\s+as\s+(.+)$/gm;
const FN_RE = /\b([a-z_][a-z0-9_]{3,})\b/g;
function symbolCheck(topics) {
  const warnings = [];
  let linesOf = (p) => revisionLines(CURRENT_TOPIC, p); // bound per topic below
  for (const t of topics) {
    CURRENT_TOPIC = t;
    for (const [m, dFrozen] of t.diagrams.flatMap((d) => [...d.src.matchAll(PART_RE)].map((x) => [x, d.frozenAt || null]))) {
      FROZEN_SHA = dFrozen;
      const label = m[1];
      const c = new RegExp(CITE_RE.source).exec(label);
      if (!c) continue;
      const [, cited, a, b] = c, ln = +a, end = b ? +b : ln;
      const hits = (t.fm.sources || []).filter((s) => {
        const sp = s.split(':')[0];
        return sp === cited || sp.endsWith('/' + cited);
      });
      if (hits.length !== 1) continue;
      const src = hits[0].split(':')[0], lines = linesOf(src).lines;
      if (!lines || ln > lines.length) continue;
      const near = lines.slice(Math.max(0, ln - 4), ln + 3).join('\n');
      const names = [...new Set([...label.slice(0, c.index).matchAll(FN_RE)].map((x) => x[1]))];
      // A participant deliberately covering several operations carries its own
      // comma-list of citations; only the first is parsed here, so leave it be.
      // ...as does one written `path:a,b` with a line per operation.
      if (names.length > 1 || /^\s*,\s*\d+/.test(label.slice(c.index + c[0].length))) continue;
      for (const name of names) {
        if (near.includes(name)) continue;
        const def = new RegExp(`^\\s*(?:pub\\s+)?(?:async\\s+)?fn\\s+${name}\\b|^\\s*(?:export\\s+)?(?:async\\s+)?function\\s+${name}\\b`);
        const at = lines.reduce((acc, txt, i) => (def.test(txt) ? acc.concat(i + 1) : acc), []);
        if (at.length !== 1) continue;
        // Citing a STEP INSIDE the named function is correct and common, so the
        // test is body containment, not proximity: walk braces from the
        // definition to its close and accept anything from its doc comment to
        // its last line.
        let depth = 0, endOfBody = at[0], seen = false;
        for (let i = at[0] - 1; i < lines.length; i++) {
          for (const ch of lines[i]) { if (ch === '{') { depth++; seen = true; } else if (ch === '}') depth--; }
          if (seen && depth <= 0) { endOfBody = i + 1; break; }
        }
        if ((ln < at[0] - 3 && end < at[0]) || ln > endOfBody)
          warnings.push(`${t.rel} — ${src}:${ln} is labelled '${name}' but that function spans :${at[0]}-${endOfBody}`);
      }
    }
  }
  FROZEN_SHA = null;
  return warnings;
}

// ---------------------------------------------------------------- render
// Pele (scripts/vendor/pele, sha256-pinned) renders in-process: no browser, no
// mmdc, no Puppeteer. Widths are measured on Pele's own layout with its Node
// text-width table, so they are not comparable with numbers from the earlier
// mmdc/Chromium renders. The SVG written to rendered/ is flattened to concrete
// colours so it stays legible outside a page that defines --pele-* variables.
const peleStatic = require('./lib/pele-static.cjs');
function renderOne(pele, topic, d, outDir) {
  fs.writeFileSync(path.join(outDir, `${d.id}.mmd`), d.src + '\n');
  let r;
  try {
    r = peleStatic.renderStatic(pele, d.src);
  } catch (e) {
    return `${topic.rel}:${d.id} (md line ${d.line}) — ${peleStatic.describeError(e)}`;
  }
  fs.writeFileSync(path.join(outDir, `${d.id}.svg`), r.svg);
  if (r.width > MAX_WIDTH) return `${topic.rel}:${d.id} (md line ${d.line}) — rendered ${r.width}px wide (max ${MAX_WIDTH}); wrap long Notes with <br/>, cap them at ~90 chars, or split the diagram`;
  return null;
}
async function renderAll(topics) {
  const pele = await peleStatic.loadPele();
  const errors = [];
  let count = 0;
  for (const t of topics) {
    CURRENT_TOPIC = t;
    const outDir = path.join(root, 'rendered', t.rel.replace(/\.md$/, ''));
    fs.mkdirSync(outDir, { recursive: true });
    for (const d of t.diagrams) {
      count++;
      const e = renderOne(pele, t, d, outDir);
      if (e) errors.push(e);
    }
  }
  return { errors, count };
}

// ---------------------------------------------------------------- indexes
// Sibling checkouts are not reachable through relative links on GitHub.
// Use the topic's declared revision even when generating without source trees.
function governingHref(topic, source) {
  const r = repoOf(source);
  if (!r || r.key === 'visionflow') return '../../' + source;
  const remote = require('./diagram-repositories.json').repositories[r.key]?.github;
  const stamp = shaFor(topic, r.key);
  if (!remote || !stamp) return null;
  const [file, fragment] = r.rel.split('#');
  const encoded = file.split('/').map(encodeURIComponent).join('/');
  return `https://github.com/${remote}/blob/${stamp}/${encoded}${fragment ? '#' + fragment : ''}`;
}

function mdLink(rel, anchor) {
  return anchor ? `${rel}#${anchor}` : rel;
}
function slug(id, title) {
  return conv.slug(id, title);
}
function writeIndexes(topics, convention) {
  const byArea = Object.fromEntries([...AREAS].map((a) => [a, []]));
  for (const t of topics) byArea[t.fm.area].push(t);
  for (const k of Object.keys(byArea)) byArea[k].sort((a, b) => a.fm.id.localeCompare(b.fm.id, undefined, { numeric: true }));

  // README table (regenerated block between markers)
  const readme = path.join(root, 'README.md');
  let text = fs.existsSync(readme) ? fs.readFileSync(readme, 'utf8') : '';
  const START = '<!-- BEGIN GENERATED DIAGRAM INDEX -->', END = '<!-- END GENERATED DIAGRAM INDEX -->';
  const rows = [];
  for (const area of AREAS) {
    if (!byArea[area] || byArea[area].length === 0) continue;
    rows.push(`\n### ${area}\n`);
    rows.push('| ID | Topic | Diagrams | Kinds | Governing | ADRs |');
    rows.push('|----|-------|----------|-------|-----------|------|');
    for (const t of byArea[area]) {
      const kinds = [...new Set(t.diagrams.map((d) => d.kind))].join(', ');
      const gov = t.fm.governing.map((g) => {
        const url = governingHref(t, g);
        const name = path.basename(g.split('#')[0]);
        return url ? `[${name}](${url})` : name;
      }).join(', ');
      rows.push(`| ${t.fm.id} | [${t.fm.title}](${t.rel}) | ${t.diagrams.length} | ${kinds} | ${gov} | ${t.fm.adrs.join(', ')} |`);
    }
  }
  const total = topics.reduce((n, t) => n + t.diagrams.length, 0);
  rows.push(...conv.indexLines(convention, '', '###'));
  const gen = `${START}\n_${topics.length} topic files, ${total} diagrams. Regenerate with_ \`node scripts/diagram-index-gen.cjs docs/diagrams\`.\n${rows.join('\n')}\n${END}`;
  if (text.includes(START) && text.includes(END)) {
    text = text.slice(0, text.indexOf(START)) + gen + text.slice(text.indexOf(END) + END.length);
  } else {
    text = text.trimEnd() + '\n\n## Diagram index\n\n' + gen + '\n';
  }
  fs.writeFileSync(readme, text);

  // COVERAGE.md — three inverted indexes
  const adrIdx = new Map(), govIdx = new Map(), srcIdx = new Map();
  for (const t of topics) {
    CURRENT_TOPIC = t;
    for (const a of t.fm.adrs) {
      // ADR numbers are repository-local. Estate topics must supply an owner
      // explicitly; do not infer adoption from a coincidentally matching number.
      const key = a.includes(':') ? a : `${t.fm.area === 'estate' ? 'estate-unresolved' : t.fm.area}:${a}`;
      if (!adrIdx.has(key)) adrIdx.set(key, []);
      adrIdx.get(key).push(t);
    }
    for (const g of t.fm.governing) { const k = g.split('#')[0]; if (!govIdx.has(k)) govIdx.set(k, []); govIdx.get(k).push(t); }
    for (const s of t.fm.sources) { const k = s.split(':')[0]; if (!srcIdx.has(k)) srcIdx.set(k, []); srcIdx.get(k).push(t); }
  }
  const sortKeys = (m) => [...m.keys()].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  const out = [];
  out.push('<!-- GENERATED BY scripts/diagram-index-gen.cjs — DO NOT EDIT BY HAND -->');
  out.push('# Diagram coverage index\n');
  // verified_commit is a sha (single-repo topic) or a {repo: sha} map (estate topic
  // whose sources span repos); render both forms as `repo@sha` / `sha`.
  out.push(`${topics.length} topic files · ${total} diagrams · declared source revisions: ${declaredRevisions(topics).join(', ')}\n`);
  out.push('Revision labels are author declarations. This index checks structure and references, not semantic accuracy, clean working trees, deployment or system acceptance. See the [dated estate audit](../estate-review/2026-09-07-estate-audit.md) for evidence and limits.\n');
  out.push('## Diagrams\n');
  out.push('| Diagram | Kind | Topic file |');
  out.push('|---------|------|------------|');
  for (const area of AREAS) for (const t of byArea[area] || []) for (const d of t.diagrams) out.push(`| [${d.id} ${d.title}](${t.rel}#${slug(d.id, d.title)})${conv.frozenMark(convention, d.id, '')} | ${d.kind} | ${t.fm.id} |`);
  out.push(...conv.indexLines(convention, '', '##'));
  out.push('\n## By ADR\n');
  out.push('Keys are repository-qualified. `estate-unresolved` preserves an unqualified cross-repository reference pending owner resolution; it must not be read as one shared decision.\n');
  out.push('| ADR | Topic files |');
  out.push('|-----|-------------|');
  for (const k of sortKeys(adrIdx)) out.push(`| ${k} | ${adrIdx.get(k).map((t) => `[${t.fm.id}](${t.rel})`).join(', ')} |`);
  out.push('\n## By governing document\n');
  out.push('| Governing doc | Topic files |');
  out.push('|---------------|-------------|');
  for (const k of sortKeys(govIdx)) {
    const byRevision = new Map();
    for (const t of govIdx.get(k)) {
      const url = governingHref(t, k);
      if (!byRevision.has(url)) byRevision.set(url, []);
      byRevision.get(url).push(`[${t.fm.id}](${t.rel})`);
    }
    for (const [url, refs] of byRevision) out.push(`| ${url ? `[${k}](${url})` : k} | ${refs.join(', ')} |`);
  }
  out.push('\n## By source path\n');
  out.push('| Source | Topic files |');
  out.push('|--------|-------------|');
  for (const k of sortKeys(srcIdx)) out.push(`| \`${k}\` | ${srcIdx.get(k).map((t) => `[${t.fm.id}](${t.rel})`).join(', ')} |`);
  fs.writeFileSync(path.join(root, 'COVERAGE.md'), out.join('\n') + '\n');
}

// ── The Jev option (VF-06-S1-02): advisory per-citation review ──
// OFF by default (`--jev` / VISIONFLOW_JEV=diagram) and needs --cite-check: it
// asks one question per citation the gate resolved, in batches of 24, and runs
// AFTER every deterministic check, on stderr only (or --jev-report PATH). It can
// never add an error, change an exit code, write an index, touch VERIFICATION.md
// or restamp verified_commit: a flag is a pointer for a human reviewer. The cited
// lines go to the public (cloud) endpoint; the corpus code is not private. See
// docs/jev-option.md.
const jev = require('./lib/jev.cjs');
const jevQ = require('./lib/jev-questions.cjs');
function jevWanted() { return jev.enabled('diagram', { env: process.env, cli: flags.jev }); }
async function jevCitationReview(deps = {}) {
  if (!jevWanted()) return;
  if (!flags.cite) { console.error('jev: citation review needs --cite-check (it reviews the citations the gate resolved)'); return; }
  const maxRequests = flags.jevMax || 5;
  const flagAt = Number(process.env.VISIONFLOW_JEV_FLAG_AT) || jevQ.CITATION_FLAG_AT;
  const batches = jevQ.citationBatches(CITE_RESOLVED).slice(0, maxRequests);
  const asked = batches.reduce((n, b) => n + b.length, 0);
  if (asked < CITE_RESOLVED.length) console.error(`jev: reviewing ${asked} of ${CITE_RESOLVED.length} citations (raise with --jev-max N requests of ${jevQ.CITATION_BATCH})`);
  const report = [];
  let uncalibratedNoted = false;
  for (const items of batches) {
    const q = jevQ.citationCheck(items);
    // Any noul is useful here: the flag is the threshold, so no per-answer confidence floor.
    const r = await jev.decide({ ...q, dataClass: 'public', minConfidence: 0, env: process.env, ...deps });
    if (r.outcome !== 'accepted') continue;
    const flags = jevQ.citationFlags(r.answers, items, flagAt, r.model);
    if (flags.length && !flags[0].calibrated && !uncalibratedNoted) {
      uncalibratedNoted = true;
      console.error(`jev: ${r.model} is not the model the ${flagAt} flag was fitted on; citations are reported, not flagged`);
    }
    for (const f of flags) {
      report.push({ topic: f.topic, diagram: f.where, cite: f.cite, p_defect: Number(f.p_defect.toFixed(3)), calibrated: f.calibrated, flagged: f.flagged, question_set: q.version, model: r.model });
      if (f.flagged) console.error(`JEV-ADVISORY ${f.topic}:${f.where} ${f.cite} p_defect=${f.p_defect.toFixed(2)} (cited lines may not hold this label; check by hand)`);
    }
  }
  if (flags.jevReport && report.length) {
    try { fs.writeFileSync(flags.jevReport, JSON.stringify({ advisory: true, flag_at: flagAt, results: report }, null, 2) + '\n'); } catch { /* report is best-effort */ }
  }
}

// ---------------------------------------------------------------- repair convention
// Whole-tree facts (aliases, panel IDs, the ratchet) are judged against EVERY topic
// even under --only, so a banner or alias that targets a panel outside the filter
// still resolves; only the findings for the selected topics are reported.
function lightTopic(file) {
  const rel = path.relative(root, file);
  const text = fs.readFileSync(file, 'utf8');
  const parsed = parseFrontmatter(text, rel, []);
  if (!parsed) return null;
  const { fm, body } = parsed;
  fm.aliases = conv.normaliseAliases(fm.aliases, rel, []);
  const bodyStart = text.slice(0, text.length - body.length).split('\n').length;
  const pan = conv.extractPanels(body, fm.id, bodyStart);
  return { rel, fm, panels: pan.panels, headings: pan.headings, lineCount: text.split('\n').length - (text.endsWith('\n') ? 1 : 0), body };
}
function runConvention(topics, allFiles, errors) {
  const mine = new Map(topics.map((t) => [t.rel, t]));
  const registry = allFiles.map((f) => mine.get(path.relative(root, f)) || lightTopic(f)).filter(Boolean);
  if (flags.updateBaseline) {
    const w = conv.writeBaseline(root, registry);
    console.log(w.wrote ? `${conv.BASELINE_FILE}: ${w.before} -> ${w.after} entr${w.after === 1 ? 'y' : 'ies'}` : `${conv.BASELINE_FILE}: nothing to prune (${w.after} entr${w.after === 1 ? 'y' : 'ies'})`);
  }
  const baseline = conv.loadBaseline(root, errors);
  const extraTexts = [];
  for (const name of fs.readdirSync(root).sort()) {
    if (/^REGISTER.*\.md$/.test(name) || name === 'review-ledger.jsonl') extraTexts.push({ where: name, text: fs.readFileSync(path.join(root, name), 'utf8'), kind: name });
  }
  // Historical references may resolve to a real archived heading. Archives
  // cannot satisfy active aliases, successor banners or coverage requirements.
  const archived = new Map();
  const archive = path.join(root, 'archive');
  if (fs.existsSync(archive)) {
    for (const file of walk(archive, [])) {
      const rel = path.relative(root, file).split(path.sep).join('/');
      for (const panel of lightTopic(file)?.panels || []) archived.set(panel.id, rel);
    }
  }
  const result = conv.check({ topics: registry, archived, selected: new Set(topics.map((t) => t.rel)), partial: !!flags.only, baseline, extraTexts });
  errors.push(...result.errors);
  const d = result.data;
  console.log(`convention: ${d.panels} panels, ${d.aliases.length} alias(es), ${d.frozen.length} frozen, ${d.resolved.marked.length} RESOLVED panel(s) vs ${d.resolved.baseline.length} in ${conv.BASELINE_FILE}, ${d.size.warnings.length} oversize topic(s) (warning only), ${d.references.viaAlias.length} reference(s) followed via alias`);
  for (const w of result.warnings) console.warn(`  ! ${w}`);
  return result;
}
function writeReport(topics, result, errors, total) {
  const d = result.data;
  const report = {
    generatedAt: new Date().toISOString(),
    root,
    totals: { topics: topics.length, diagrams: total, panels: d.panels, aliases: d.aliases.length, frozen: d.frozen.length, resolvedBaseline: d.resolved.baseline.length, sizeWarnings: d.size.warnings.length, errors: errors.length, warnings: result.warnings.length },
    errors: errors.slice(),
    warnings: result.warnings.slice(),
    convention: d,
    topics: topics.map((t) => ({ id: t.fm.id || null, file: t.rel.split(path.sep).join('/'), area: t.fm.area || null, title: t.fm.title || null, lines: t.lineCount, panels: t.panels.length, diagrams: t.diagrams.map((x) => x.id) })),
  };
  const abs = path.resolve(flags.report);
  fs.mkdirSync(path.dirname(abs), { recursive: true });
  fs.writeFileSync(abs, JSON.stringify(report, null, 2) + '\n');
  console.log(`wrote report ${abs}`);
}

// ---------------------------------------------------------------- main
(async () => {
  const errors = [];
  ALLOWLIST = loadAllowlist(errors);
  const allFiles = walk(root, []);
  let files = allFiles;
  if (flags.only) files = files.filter((f) => path.relative(root, f).includes(flags.only));
  const topics = files.map((f) => parseTopic(f, errors)).filter(Boolean);
  const seenTopic = new Map(), seenDiag = new Map();
  for (const t of topics) {
    CURRENT_TOPIC = t;
    if (seenTopic.has(t.fm.id)) errors.push(`${t.rel}: duplicate topic id ${t.fm.id} (also ${seenTopic.get(t.fm.id)})`);
    seenTopic.set(t.fm.id, t.rel);
    for (const d of t.diagrams) {
      if (seenDiag.has(d.id)) errors.push(`${t.rel}: duplicate diagram id ${d.id} (also ${seenDiag.get(d.id)})`);
      seenDiag.set(d.id, t.rel);
    }
  }
  const total = topics.reduce((n, t) => n + t.diagrams.length, 0);
  console.log(`parsed ${topics.length} topic files, ${total} mermaid diagrams`);
  // Nothing parsed is nothing checked: an empty (or wrongly named) tree used to
  // pass every mode, the render gate included, with "rendered 0/0".
  if (!topics.length) errors.push(flags.only ? `no topic file matches --only ${flags.only}` : `no topic files under ${root}: an empty diagrams tree is refused, not read as valid`);
  const convention = runConvention(topics, allFiles, errors);
  if (flags.revisionsJson) {
    const abs = path.resolve(flags.revisionsJson);
    fs.mkdirSync(path.dirname(abs), { recursive: true });
    fs.writeFileSync(abs, JSON.stringify(revisionsByRepository(topics), null, 2) + '\n');
    console.log(`wrote revisions JSON ${abs}`);
  }
  const REPOS = flags.noSourcePaths ? [] : declaredRepositories(topics);
  if (!flags.noSourcePaths) printRepositories(REPOS);
  for (const x of SOURCE_AT_REVISION) console.log(`  ~ ${x}`);
  // An allowlist entry for a topic that no longer exists is as stale as one for a
  // citation that no longer exists, and is caught here because it never reaches
  // the citation loop at all.
  if (!flags.only) {
    for (const e of ALLOWLIST) {
      if (!seenTopic.has(e.topic)) errors.push(`citation-allowlist.json: allow[${e.index}] names topic '${e.topic}', which is not in this tree`);
    }
  }
  if (flags.cite) {
    const w = citeCheck(topics).concat(symbolCheck(topics));
    const st = CITE_STATS;
    console.log(`cite-check: ${w.length} warning(s)`);
    // A green run must state what it checked, not merely that nothing objected.
    console.log(`citations: ${st.checked} verified at the declared revision, ${st.unverified} unverified (working-tree fallback), ${st.unresolvable} unresolvable, ${st.allowlisted} allowlisted (unverifiable)`);
    for (const [reason, n] of Object.entries(st.byReason).sort((a, b) => b[1] - a[1])) {
      console.log(`  unverified: ${n} — ${UNVERIFIED_REASON[reason] || reason}`);
    }
    // Written only by a run that actually resolved citations, and deliberately
    // NOT part of COVERAGE.md: the hosted runner has no sibling checkouts, so
    // its counts would differ from a local run and the in-sync diff would fail
    // on a true statement. The gate stays honest by not diffing this file.
    // A partial (--only) run would overwrite the whole-tree report with its own
    // subset counts, which --check-verification then refuses.
    // A run that could not reach every declared repository counts each citation
    // into the missing ones as unresolvable; written down, that reads as a
    // degraded corpus rather than a degraded machine. So it is not written
    // unless a partial record is asked for by name, and then it says so.
    if (!flags.only) {
      const absent = REPOS.filter((r) => !r.present);
      if (absent.length && !flags.partialVerification) {
        console.log(`VERIFICATION.md not written: ${absent.length} declared repositor${absent.length === 1 ? 'y' : 'ies'} absent: ${absent.map((r) => `${r.key} (${r.topics.size} topic${r.topics.size === 1 ? '' : 's'})`).join(', ')}. Check them out or map them (DIAGRAM_REPO_ROOT, DIAGRAM_REPO_ROOTS), or pass --partial-verification to record a partial run on purpose.`);
      } else writeVerificationReport(st, topics, REPOS);
    }
    for (const x of CITE_NOTES) console.log(`  ~ ${x}`);
    for (const x of w) console.warn(`  ! ${x}`);
    if (flags.strictCitations) errors.push(...w.map(x => `citation: ${x}`));
  }
  if (flags.drift) {
    // The citation pass is what resolves each `path:line` to a file and range;
    // run it quietly when only the drift report was asked for.
    if (!flags.cite) citeCheck(topics);
    let overrides;
    try { overrides = drift.parseRefOverrides(flags.driftRefs); } catch (e) { usage(e.message); }
    const result = drift.measure({ topics, repoOf, shaFor: (t, k) => { FROZEN_SHA = null; return shaFor(t, k); }, citations: DRIFT_CITES, overrides, present: (d) => { try { return fs.statSync(d).isDirectory(); } catch { return false; } } });
    drift.printSummary(result);
    if (flags.rejectDeleted) {
      for (const t of result.topics) for (const r of t.repositories) {
        if (r.status === 'frozen-part') continue;
        if (r.status !== 'measured') errors.push(`${t.id}: cannot check deleted sources for ${r.repository} (${r.status})`);
        for (const source of r.deletedSources) errors.push(`${t.id}: deleted source ${r.repository}/${source}`);
      }
    }
    if (!flags.only) { fs.writeFileSync(path.join(root, 'DRIFT.md'), drift.renderMarkdown(result)); console.log('wrote DRIFT.md'); }
    if (flags.driftJson) {
      const abs = path.resolve(flags.driftJson);
      fs.mkdirSync(path.dirname(abs), { recursive: true });
      fs.writeFileSync(abs, JSON.stringify(result, null, 2) + '\n');
      console.log(`wrote drift JSON ${abs}`);
    }
    if (flags.maxDrift !== undefined || flags.minMeasured !== undefined) {
      errors.push(...drift.unjudgeable(result, flags.minMeasured === undefined ? 1 : flags.minMeasured).filter((e) => flags.maxDrift !== undefined || !/: not measured \(/.test(e)));
    }
    if (flags.maxDrift !== undefined) {
      for (const t of drift.overLimit(result, flags.maxDrift)) errors.push(`drift: ${t.id}: ${t.commits} commits touching cited files since its stamp exceed --max-drift ${flags.maxDrift}`);
    }
  }
  await jevCitationReview().catch(() => {});
  if (flags.checkVerification) {
    // The runner cannot resolve cross-repository revisions, so it cannot repeat
    // the citation check. What it CAN do, from the topics alone, is refuse a
    // VERIFICATION.md written against revisions the tree no longer declares, or
    // against a citation set any topic no longer makes: a re-stamp, or a citation
    // added, removed or renumbered, without a new local run.
    const vfile = path.join(root, 'VERIFICATION.md');
    const text = fs.existsSync(vfile) ? fs.readFileSync(vfile, 'utf8') : null;
    const m = text && text.match(/<!-- declared-revisions:([^>]*?)-->/);
    const regen = 'node scripts/diagram-index-gen.cjs docs/diagrams --check --strict-citations';
    if (!text) errors.push(`VERIFICATION.md is absent — run: ${regen}`);
    else if (!m) errors.push(`VERIFICATION.md carries no declared-revisions anchor — regenerate it: ${regen}`);
    else if (text.includes(PARTIAL_ANCHOR)) {
      const pm = text.match(/<!-- partial-record:([^>]*?)-->/);
      errors.push(`VERIFICATION.md is a partial record (absent: ${pm ? pm[1].trim().split(/\s+/).join(', ') : 'unknown'}): it does not verify the corpus. Regenerate it on a machine with every repository: ${regen}`);
    } else if (!text.includes(DIGESTS_ANCHOR) || !SUMMARY_RE.test(text)) {
      errors.push(`VERIFICATION.md carries no citation digests or no verification summary (it predates the citation-set binding): CI cannot tell whether its citations are the ones it verified. Regenerate it: ${regen}`);
    } else {
      const before = errors.length;
      const [, vN, vK, vDate] = text.match(SUMMARY_RE);
      const recorded = m[1].trim().split(/\s+/).filter(Boolean);
      const current = declaredRevisions(topics);
      const added = current.filter((x) => !recorded.includes(x));
      const gone = recorded.filter((x) => !current.includes(x));
      if (added.length || gone.length) {
        errors.push(`VERIFICATION.md is stale: declared revisions have moved since it was written${added.length ? `; now declared but not recorded: ${added.join(', ')}` : ''}${gone.length ? `; recorded but no longer declared: ${gone.join(', ')}` : ''}. Re-resolve the citations locally and commit the result: ${regen}`);
      }
      // Recompute every topic's citation set from its text; no file is read.
      if (!flags.cite) { CITE_COLLECT_ONLY = true; citeCheck(topics); CITE_COLLECT_ONLY = false; }
      const now = citationDigests(topics);
      const rec = new Map();
      const tail = text.slice(text.indexOf(DIGESTS_ANCHOR));
      for (const dm of tail.matchAll(/^\| `([^`]+)` \| (\d+) \| ([0-9a-f]{64}) \| ([0-9a-f]{64}) \|$/gm)) rec.set(dm[1], { count: Number(dm[2]), set: dm[3] });
      const changed = [], unrecorded = [], vanished = [];
      for (const [rel, d] of now) {
        const r = rec.get(rel);
        if (!r) unrecorded.push(rel);
        else if (r.set !== d.set || r.count !== d.count) changed.push(`${rel} (${r.count} recorded, ${d.count} now)`);
      }
      for (const rel of rec.keys()) if (!now.has(rel)) vanished.push(rel);
      const list = (xs) => xs.slice(0, 20).join(', ') + (xs.length > 20 ? `, and ${xs.length - 20} more` : '');
      if (changed.length) errors.push(`VERIFICATION.md does not match the citations: ${changed.length} topic(s) cite differently from the set recorded as verified: ${list(changed)}. Re-resolve the citations locally and commit the result: ${regen}`);
      if (unrecorded.length) errors.push(`VERIFICATION.md does not match the citations: ${unrecorded.length} topic(s) have no recorded citation set: ${list(unrecorded)}. ${regen}`);
      if (vanished.length) errors.push(`VERIFICATION.md does not match the citations: ${vanished.length} recorded topic(s) are no longer in the tree: ${list(vanished)}. ${regen}`);
      const total = [...now.values()].reduce((n, d) => n + d.count, 0);
      console.log(`verification: ${ciMeaning(vN, vDate, vK)}.`);
      if (errors.length === before) console.log(`verification: record matches — ${now.size} topic citation set(s), ${total} citation(s), ${current.length} declared revision(s)`);
    }
    console.log(`allowlist: ${ALLOWLIST.length} well-formed entr${ALLOWLIST.length === 1 ? 'y' : 'ies'}`);
  }
  if (flags.render) {
    const { errors: rerr, count } = await renderAll(topics);
    console.log(`rendered ${count - rerr.length}/${count} diagrams via pele`);
    errors.push(...rerr);
  }
  if (flags.report) writeReport(topics, convention, errors, total);
  if (errors.length) {
    console.error(`\n${errors.length} error(s):`);
    for (const e of errors) console.error(`  - ${e}`);
    process.exit(1);
  }
  if (!flags.check && !flags.only) {
    writeIndexes(topics, convention);
    console.log('wrote README.md index block + COVERAGE.md');
  }
})().catch((e) => { console.error(e); process.exit(2); });
