#!/usr/bin/env python3
"""Reverse index core implementation files and entry points against Mermaid evidence."""
import argparse
import csv
import json
import os
import re
import subprocess
import tomllib
from collections import defaultdict
from pathlib import Path, PurePosixPath
from functools import lru_cache

CORE = 'visionflow visionclaw stratum solid-pod-rs nostr-rust-forum ontomark loom visiongraph codescape'.split()
CODE = set('rs ts tsx js jsx cjs mjs py sh gd cu cuh wgsl glsl gdshader sql go swift kt c h cpp lean gdextension proto frag vert'.split())
SKIP = set('docs archive legacy vendor third_party tests test __tests__ fixtures examples benches bench benchmarks target dist node_modules generated uplift-results'.split())
ROUTE = re.compile(r'(?:\.(?:route|service|nest|scope|at|resource|get|post|put|patch|delete|options)|web::(?:resource|scope)|#\[(?:get|post|put|delete|patch)|signed_(?:in|only))\s*\(\s*"(/[^"\n]*)"')
SYMBOL = re.compile(r'\b(?:struct|enum|class|trait|fn|function)\s+(\w+)')
BOUNDARY = re.compile(r'(?:Actor|Supervisor|Coordinator|Authori[sz]er|Authenticator|Verifier|Middleware|Repository|Store|ReplayCache|Backup|Recovery|Transport|Gateway|Protocol|Session|Dispatcher|Scheduler|Broadcaster|Message|Request|Response|State|Phase|Event|Frame|Adapter|Worker|Listener|Bridge|Pipeline|Resolver)$')


class Tree:
    def __init__(self, root, rev):
        self.root = root
        if not re.fullmatch('[a-f0-9]{40}', rev):
            raise ValueError('expected full revision')
        self.rev = rev
        entries = self.git('ls-tree', '-rz', rev).decode().split('\0')[:-1]
        self.paths = {path: info.split()[0] for entry in entries
                      for info, path in [entry.split('\t', 1)] if info.startswith('100')}
        self.reader = subprocess.Popen(['git', '-C', root, 'cat-file', '--batch'],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def git(self, *args):
        return subprocess.check_output(['git', '-C', self.root, *args])

    @lru_cache(maxsize=128)
    def read(self, rev, path):
        if not re.fullmatch('[0-9a-f]{7,40}', rev) or '\n' in path or '\r' in path:
            raise ValueError(path)
        proc = self.reader
        proc.stdin.write(f'{rev}:{path}\n'.encode())
        proc.stdin.flush()
        header = proc.stdout.readline().split()
        if len(header) != 3 or header[1] != b'blob':
            raise ValueError(f'Unavailable blob {rev}:{path}')
        data = proc.stdout.read(int(header[2]))
        if proc.stdout.read(1) != b'\n':
            raise ValueError('truncated git response')
        return data.split(b'\n')

    def close(self):
        self.reader.stdin.close()
        self.reader.stdout.close()
        if self.reader.wait():
            raise RuntimeError('git reader failed')


def native(tree):
    """Only literal, uniquely bound citations in Stratum's own Mermaid blocks."""
    for path in tree.paths:
        if not re.match(r'docs/diagrams/[^/]+/\d+-.+\.md$', path):
            continue
        text = b'\n'.join(tree.read(tree.rev, path)).decode()
        sources = re.findall(r'^  - (\S+)', text.partition('\n---\n')[0].split('sources:\n')[-1], re.M)
        rev = re.search(r'^verified_commit: ([a-f0-9]{7,40})$', text, re.M)
        if not rev:
            raise ValueError('unsupported native stamp ' + path)
        panel = None
        fence = False
        for line in text.splitlines():
            if line.startswith('## '):
                panel = line.split()[1]
            if line.startswith('```'):
                fence = line == '```mermaid'
            if not fence or not panel:
                continue
            for f, a, b in re.findall(r'([\w./-]+\.\w+):(\d+)(?:-(\d+))?', line):
                matches = [s for s in sources if s == f or s.endswith('/' + f)]
                if len(matches) == 1:
                    yield matches[0], rev[1], int(a), int(b or a), 'stratum/' + panel


def citations(drift, repo):
    for t in drift['topics']:
        for r in t['repositories']:
            if r['repository'] != repo or r['status'] == 'frozen-part':
                continue
            if r['status'] != 'measured':
                raise ValueError('unmeasured ' + repo)
            for o in r['occurrences']:
                if o['panel'].endswith('.prose'):
                    continue
                path, span = o['range'].rsplit(':', 1)
                nums = list(map(int, span.split('-')))
                yield path, r['stamp'], nums[0], nums[-1], o['panel']


def links(drift, tree, slug):
    """Read pinned line links inside numbered sections of the audited corpus."""
    pattern = re.compile(r'https://github.com/' + re.escape(slug) +
                         r'/blob/([a-f0-9]{40})/([^\s#)]+)#L(\d+)(?:-L?(\d+))?', re.I)
    for topic in drift['topics']:
        path = 'docs/diagrams/' + topic['file']
        panel = None
        for raw in tree.read(tree.rev, path):
            line = raw.decode()
            if line.startswith('## '):
                section = re.match(r'## ([A-Z0-9-]+\.\d+)\b', line)
                panel = section[1] if section else None
            if panel:
                for rev, source, start, end in pattern.findall(line):
                    yield source, rev, int(start), int(end or start), panel


def locate(old, live, a, b):
    """Accept unchanged bytes at original coordinates or a unique exact relocation."""
    if not 1 <= a <= b <= len(old):
        return None
    excerpt = old[a-1:b]
    if live[a-1:b] == excerpt:
        return a, b
    hits = [i for i, line in enumerate(live) if line == excerpt[0] and live[i:i+len(excerpt)] == excerpt]
    return (hits[0]+1, hits[0]+len(excerpt)) if len(hits) == 1 else None


def category(path, mode=None):
    p = PurePosixPath(path)
    if path.startswith('.github/workflows/') and p.suffix in ('.yml', '.yaml'):
        return 'workflow'
    if mode == '100755' and not p.suffix and not SKIP.intersection(p.parts):
        return 'tool'
    if SKIP.intersection(p.parts) or any(s.startswith('.') for s in p.parts[:-1]):
        return None
    if re.search(r'(^test_|[._](test|spec|d)\.)', p.name):
        return None
    if p.name in ('Cargo.toml', 'package.json'):
        return 'manifest'
    if p.name in ('wrangler.toml', 'wrangler.jsonc', 'project.godot') or p.name.startswith(('Dockerfile','docker-compose','compose.')):
        return 'deployment'
    if p.suffix == '.lean':
        return 'proof'
    if p.suffix[1:] not in CODE:
        return None
    if p.suffix in ('.cu','.cuh','.wgsl','.glsl','.gdshader'):
        return 'gpu'
    if p.suffix == '.sql':
        return 'schema'
    if p.name in ('main.rs','__main__.py','main.tsx','main.ts','main.gd') or re.search(r"(^|/)src/bin/([^/]+\.rs|[^/]+/main\.rs)$", path):
        return 'entry'
    if 'scripts' in p.parts or p.suffix == '.sh' or p.name == 'build.rs':
        return 'tool'
    return 'source'


def details(path, text):
    if path.endswith('Cargo.toml'):
        manifest = tomllib.loads(text)
        if "package" in manifest:
            yield "package", manifest["package"]["name"], 0
        for item in manifest.get("bin", []):
            yield 'binary', item['name'], 0
    if path.endswith('package.json'):
        manifest = json.loads(text)
        if manifest.get("name"):
            yield "package", manifest["name"], 0
        for name in (manifest.get("scripts") or {}):
            yield 'npm', name, 0
    if not path.endswith(('.rs','.ts','.js','.tsx','.mjs','.py')):
        return
    text = text.split('#[cfg(test)]\nmod tests')[0]
    for m in ROUTE.finditer(text):
        start = text.rfind('\n',0,m.start())+1
        if not text[start:m.start()].lstrip().startswith(('//','*')):
            yield 'route', m[1], text.count('\n',0,m.start())+1
    for n, line in enumerate(text.splitlines(),1):
        if line.lstrip().startswith(('//','*','#')):
            continue
        m = SYMBOL.search(line)
        if m and BOUNDARY.search(m[1]):
            yield 'boundary', m[1], n


def run(tree, repo, drift, writer, urls):
    index = defaultdict(set)
    for path, rev, a, b, panel in [*citations(drift, repo), *urls]:
        index[path].add((rev,a,b,panel))
    if repo == 'stratum':
        for path, rev, a, b, panel in native(tree):
            index[path].add((rev,a,b,panel))
    for path in tree.paths:
        kind = category(path, tree.paths[path])
        if not kind:
            continue
        live = tree.read(tree.rev,path)
        text = b'\n'.join(live).decode(errors='replace')
        stable, changed = defaultdict(set), set()
        for rev, a, b, panel in index[path]:
            span = locate(tree.read(rev,path),live,a,b)
            if span:
                stable[panel].add(span)
            else:
                changed.add(panel)
        def emit(kind, label, n):
            direct = {p for p,spans in stable.items() if any(a <= n <= b for a,b in spans)}
            status = ('line' if direct else 'file' if stable else 'review' if changed else 'gap')
            writer.writerow([repo,tree.rev,path,n or '',kind,label,status,
                             ' '.join(sorted(direct or stable)), ' '.join(sorted(changed))])
        emit(kind,'',0)
        for item in details(path,text):
            emit(*item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('drift', type=Path)
    parser.add_argument('heads', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    drift = json.loads(args.drift.read_text())
    heads = json.loads(args.heads.read_text())
    roots = dict(p.split('=',1) for p in re.split(r'[,;\s]+',os.getenv('DIAGRAM_REPO_ROOTS','')) if '=' in p)
    roots['visionflow'] = '.'
    registry = json.loads(Path('scripts/diagram-repositories.json').read_text())['repositories']
    registry['visionflow'] = {'github': 'DreamLab-AI/VisionFlow'}
    corpus = Tree('.', heads['visionflow'])
    try:
        urls = {k: list(links(drift, corpus, registry[k]['github'])) for k in CORE}
    finally:
        corpus.close()
    import io
    with io.StringIO(newline='') as dest:
        writer = csv.writer(dest,lineterminator='\n')
        writer.writerow(['repo','revision','path','line','kind','item','evidence','panels','review'])
        for repo in CORE:
            tree = Tree(roots[repo],heads[repo])
            try:
                run(tree,repo,drift,writer,urls[repo])
            finally:
                tree.close()
        args.output.write_bytes(dest.getvalue().encode())


if __name__ == '__main__':
    main()
