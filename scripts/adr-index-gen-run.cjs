#!/usr/bin/env node
'use strict';

/*
 * adr-index-gen-run.cjs — run the estate's canonical ADR checker in this
 * repository without changing a byte of it.
 *
 *   node scripts/adr-index-gen-run.cjs <dir> [--check] [--check-index] [--exclude NAME]...
 *
 * scripts/adr-index-gen.js is CommonJS, but this repository's package.json
 * declares "type": "module", so `node scripts/adr-index-gen.js` loads it as an
 * ES module and it dies on its first `require`. Its bytes are pinned by sha256
 * in docs/architecture/adr-status-contract.md (consumers verify them before
 * running it), so it cannot be renamed or edited, and a scripts/package.json
 * declaring CommonJS would break scripts/check-diagram-text.js, which is an ES
 * module. This launcher compiles the file as a CommonJS module instead; the
 * checker reads process.argv and exits itself, exactly as when run directly.
 *
 * The gate does not call this directly: scripts/adr-ledger-check.cjs runs it
 * and applies the named allowlist of errors that cannot apply to this ledger.
 */

const fs = require('fs');
const path = require('path');
const Module = require('module');

const file = path.join(__dirname, 'adr-index-gen.js');
const checker = new Module(file, module);
checker.filename = file;
checker.paths = Module._nodeModulePaths(__dirname);
checker._compile(fs.readFileSync(file, 'utf8'), file);
