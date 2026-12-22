'use strict';

/*
 * diagram-repo-roots.cjs — where the repositories a diagram topic cites are
 * checked out.
 *
 * Topic files spell every path into another repository as a sibling of
 * VisionFlow: `../project/src/main.rs`, `../solid-pod-rs/src/lib.rs`,
 * `../project/agentbox/flake.nix`. That spelling is the corpus's stable name for
 * a file and never changes here. What changes from machine to machine is where
 * the sibling actually lives, so this module maps each sibling name to a
 * directory on disk.
 *
 * For a sibling name N (the first path segment after `../`), the first rule that
 * yields an existing directory wins:
 *
 *   1. DIAGRAM_REPO_ROOTS, explicit `name=path` pairs separated by commas,
 *      semicolons or whitespace (so a path may contain none of those). `name` is
 *      either the sibling name as spelt in `sources:` (`project`, `knowledgeGraph`)
 *      or a repository key from the generator's prefix table (`visionclaw`,
 *      `agentbox`, `codescape`). A pair is final: if its path is absent the
 *      repository is reported absent, never looked for elsewhere. A name that is
 *      neither a sibling nor a key is refused, so a typo cannot pass silently.
 *      Relative paths resolve against the current directory.
 *   2. DIAGRAM_REPO_ROOT, a directory holding checkouts side by side. Tried
 *      before the sibling layout, and it replaces the `/projects` auto-detection.
 *   3. The sibling layout: the directory containing this VisionFlow checkout.
 *      This is the original layout and is unchanged.
 *   4. `/projects`, when DIAGRAM_REPO_ROOT is unset (the layout of a Stratum
 *      workspace).
 *
 * Under every root, N is tried first, then its aliases (ALIASES below). The
 * aliases record renames: VisionClaw's sibling spelling is `project`, but its
 * checkout in a Stratum workspace is `AR-AI-Knowledge-Graph`; codescape is also
 * a submodule inside VisionClaw. A repository found under none of the roots is
 * absent, and is reported by its sibling spelling.
 */

const fs = require('fs');
const path = require('path');

const ALIASES = Object.freeze({
  project: ['AR-AI-Knowledge-Graph', 'VisionClaw'],
  codescape: ['AR-AI-Knowledge-Graph/codescape', 'project/codescape'],
});
const DEFAULT_WORKSPACE = '/projects';

/** Parse DIAGRAM_REPO_ROOTS into a Map of name to absolute path. Throws on a malformed entry. */
function parsePairs(text, cwd = process.cwd()) {
  const out = new Map();
  for (const item of String(text || '').split(/[\s,;]+/).filter(Boolean)) {
    const eq = item.indexOf('=');
    if (eq <= 0 || eq === item.length - 1) throw new Error(`DIAGRAM_REPO_ROOTS: '${item}' is not a name=path pair`);
    const name = item.slice(0, eq);
    if (out.has(name)) throw new Error(`DIAGRAM_REPO_ROOTS: '${name}' is given twice`);
    out.set(name, path.resolve(cwd, item.slice(eq + 1)));
  }
  return out;
}

function isDir(p) {
  try { return fs.statSync(p).isDirectory(); } catch { return false; }
}

/**
 * Build a locator for one VisionFlow checkout.
 *
 * @param {object} o
 * @param {string} o.repoRoot   the VisionFlow checkout (parent of docs/)
 * @param {{key: string, prefix: string}[]} o.prefixes  the generator's prefix table
 * @param {object} [o.env]      environment (defaults to process.env)
 * @param {(p: string) => boolean} [o.exists]  directory test (injected by tests)
 * @param {string} [o.defaultWorkspace]  auto-detected workspace root
 */
function createRepoLocator({ repoRoot, prefixes, env = process.env, exists = isDir, defaultWorkspace = DEFAULT_WORKSPACE, cwd = process.cwd() }) {
  const pairs = parsePairs(env.DIAGRAM_REPO_ROOTS, cwd);
  const explicitRoot = env.DIAGRAM_REPO_ROOT ? path.resolve(cwd, env.DIAGRAM_REPO_ROOT) : null;
  const siblingRoot = path.dirname(repoRoot);
  const entries = prefixes.filter((e) => e.prefix && e.prefix.startsWith('../'));
  const segsOf = (prefix) => prefix.slice(3).split('/').filter(Boolean);
  const siblingNames = new Set(entries.map((e) => segsOf(e.prefix)[0]));
  const keys = new Set(entries.map((e) => e.key));
  // A key whose only prefix is a single sibling segment names that sibling.
  const keyForSibling = new Map();
  for (const e of entries) { const s = segsOf(e.prefix); if (s.length === 1 && !keyForSibling.has(s[0])) keyForSibling.set(s[0], e.key); }
  for (const name of pairs.keys()) {
    if (!siblingNames.has(name) && !keys.has(name)) {
      throw new Error(`DIAGRAM_REPO_ROOTS: '${name}' is neither a sibling name (${[...siblingNames].sort().join(', ')}) nor a repository key`);
    }
  }
  const roots = [];
  if (explicitRoot) roots.push({ dir: explicitRoot, via: 'DIAGRAM_REPO_ROOT' });
  roots.push({ dir: siblingRoot, via: 'sibling' });
  if (!explicitRoot && path.resolve(defaultWorkspace) !== siblingRoot) roots.push({ dir: path.resolve(defaultWorkspace), via: defaultWorkspace });

  const memo = new Map();
  /** Resolve a sibling name: { dir, via, present, as }. */
  function sibling(name) {
    if (memo.has(name)) return memo.get(name);
    let out = null;
    const pinned = pairs.get(name) || pairs.get(keyForSibling.get(name));
    if (pinned) out = { dir: pinned, via: 'DIAGRAM_REPO_ROOTS', present: exists(pinned), as: name };
    else {
      const names = [name, ...(ALIASES[name] || [])];
      for (const r of roots) {
        for (const n of names) {
          const dir = path.join(r.dir, n);
          if (exists(dir)) { out = { dir, via: r.via, present: true, as: n }; break; }
        }
        if (out) break;
      }
      if (!out) out = { dir: path.join(siblingRoot, name), via: 'absent', present: false, as: name };
    }
    memo.set(name, out);
    return out;
  }
  /** Directory of a prefix-table entry. */
  function dirFor(entry) {
    if (!entry.prefix) return repoRoot;
    const segs = segsOf(entry.prefix);
    if (segs.length > 1 && pairs.has(entry.key)) return pairs.get(entry.key);
    return path.join(sibling(segs[0]).dir, ...segs.slice(1));
  }
  /** Where a corpus path (`../project/src/x.rs`, `docs/a.md`) is on disk. */
  function physical(p) {
    const clean = String(p).replace(/^\.\//, '');
    if (!clean.startsWith('../')) return path.join(repoRoot, clean);
    for (const e of entries) if (clean.startsWith(e.prefix)) return path.join(dirFor(e), clean.slice(e.prefix.length));
    const segs = clean.slice(3).split('/');
    return path.join(sibling(segs[0]).dir, ...segs.slice(1));
  }
  return { sibling, dirFor, physical, roots: roots.map((r) => ({ ...r })), pairs: new Map(pairs) };
}

module.exports = { createRepoLocator, parsePairs, ALIASES, DEFAULT_WORKSPACE };
