#!/usr/bin/env python3
"""Print a reviewable patch for byte-identical moves from a fresh --drift-json report.

Run from VisionFlow with DIAGRAM_REPO_ROOTS set as for diagram-index-gen.
No topic files are written. Re-run strict verification after applying the patch.
"""
import argparse
import atexit
import csv
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path


def git(directory, *args):
    return subprocess.check_output(['git', '-C', directory, *args])


# Keep one Git reader per repository. Spawning Git for every range makes a
# full-estate audit need thousands of processes. A bounded cache holds blobs.
readers = {}


@atexit.register
def close_readers():
    for reader in readers.values():
        reader.stdin.close()
        reader.stdout.close()
        reader.wait()
    readers.clear()


@lru_cache(maxsize=128)
def lines(directory, rev, path):
    if not re.fullmatch('[0-9a-f]{7,40}', rev):
        raise ValueError('invalid revision')
    if '\n' in path or '\r' in path:
        raise ValueError('invalid source path')
    if directory not in readers:
        readers[directory] = subprocess.Popen(['git', '-C', directory, 'cat-file', '--batch'],
                                              stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    reader = readers[directory]
    reader.stdin.write(f'{rev}:{path}\n'.encode())
    reader.stdin.flush()
    header = reader.stdout.readline().split()
    if len(header) != 3 or header[1] != b'blob':
        raise ValueError(f'cannot read blob {rev}:{path}')
    data = reader.stdout.read(int(header[2]))
    if reader.stdout.read(1) != b'\n':
        raise ValueError('incomplete Git response')
    return data.split(b'\n')


def span(label):
    path, coords = label.rsplit(':', 1)
    nums = list(map(int, coords.split('-')))
    if len(nums) > 2 or not 0 < nums[0] <= nums[-1]:
        raise ValueError('invalid span')
    return path, nums[0], nums[-1]


def verify(directory, old, new, source, target):
    path, lo, hi = span(source)
    dest, start, end = span(target)
    before = lines(directory, old, path)
    after = lines(directory, new, dest)
    if (path != dest or hi > len(before) or end > len(after)
            or before[lo-1:hi] != after[start-1:end]):
        raise ValueError('changed bytes at ' + source)


def replace_line(raw, edits):
    # The parser expands compact comma-separated coordinates before binding
    # bare references. Reject any position that cannot be mapped exactly.
    expanded = re.sub(r':(\d+)((?:,\s*\d+)+)',
                      lambda m: ':' + m[1] + re.sub(r',\s*(\d+)', r' :\1', m[2]), raw)
    for offset, (source, target) in sorted(edits.items(), reverse=True):
        # JavaScript offsets count UTF-16 code units.
        pos = len(expanded.encode('utf-16-le')[:offset * 2].decode('utf-16-le'))
        match = re.match(r':(\d+)(?:\s*-\s*(\d+))?', expanded[pos:])
        _, lo, hi = span(source)
        if not match or (int(match[1]), int(match[2] or match[1])) != (lo, hi):
            raise ValueError('ambiguous coordinate')
        expanded = expanded[:pos] + ':' + target.rsplit(':', 1)[1] + expanded[pos+match.end():]
    return expanded


def plan(text, row, directory):
    old, tip = row['stamp'], row['tip']
    if not all(re.fullmatch('[0-9a-f]{7,40}', v) for v in (old, tip)):
        raise ValueError('invalid revision')
    new = git(directory, 'rev-parse', '--verify', tip + '^{commit}').decode().strip()
    moves = {m['from']: m['to'] for m in row['relocations']}
    occurrences = row['occurrences']
    labels = {o['range'] for o in occurrences}
    if len(labels) != row['rangesCited'] or not moves.keys() <= labels:
        raise ValueError('incomplete occurrence inventory')
    for label in sorted(labels):
        verify(directory, old, new, label, moves.get(label, label))
    edits = defaultdict(dict)
    counts = Counter()
    for o in occurrences:
        label = o['range']
        if label in moves:
            counts[o['line'], o['offset']] += 1
            prev = edits[o['line']].get(o['offset'])
            if prev and prev != (label, moves[label]):
                raise ValueError('conflicting source bindings')
            edits[o['line']][o['offset']] = label, moves[label]
    header, body = text.split('\n---\n', 1)
    stamp = re.compile(r'^(verified_commit: [^\n]*?)\b' + old + r'\b', re.M)
    if header.count(old) != 1 or not stamp.search(header):
        raise ValueError('shared or missing stamp')
    updated = stamp.sub(lambda m: m[1] + new, header)
    # Apply in one pass so a destination cannot be mistaken for another source.
    seen = Counter()
    output = []
    for raw in body.splitlines(keepends=True):
        line = raw.rstrip('\n')
        if line not in edits:
            line = re.sub(r'`([^`\s]+:\d+)`\s*(?:-|–|to)\s*`(\d+)`', r'\1-\2', line)
            line = re.sub(r':(\d+)\.(?=\s|$)', r':\1 .', line)
        if line in edits:
            seen[line] += 1
            revised = replace_line(line, edits[line])
            # Preserve Markdown code spans and punctuation in narrative topics.
            if raw.rstrip('\n') != line:
                revised = re.sub(r':(\d+) \.', r':\1.', revised)
                spans = re.findall(r'`([^`\s]+):\d+`\s*(?:-|–|to)\s*`\d+`', raw)
                for name in set(spans):
                    revised = re.sub(r'(?<!`)(' + re.escape(name) + r':\d+-\d+)(?![\d`])', r'`\1`', revised)
            raw = revised + ('\n' if raw.endswith('\n') else '')
        output.append(raw)
    if any(seen[line] != count for (line, _), count in counts.items()):
        raise ValueError('missing or repeated source line')
    return updated + '\n---\n' + ''.join(output)


def locations(topics, roots, writer):
    """Output live coordinates even when another claim prevents a whole-topic restamp."""
    writer.writerow(['topic', 'panel', 'repository', 'stamp', 'source', 'tip', 'destination', 'status'])
    for topic in topics:
        for row in topic['repositories']:
            key = row['repository']
            if row['status'] == 'frozen-part':
                continue
            if row['status'] != 'measured':
                raise ValueError(f"{topic['id']}: {key} was not measured")
            moves = {m['from']: m['to'] for m in row['relocations']}
            removed = set(row['removedRanges'])
            changed = set(row['changedRanges'])
            for o in row['occurrences']:
                label = o['range']
                target = ''
                if label in removed:
                    status = 'deleted'
                elif label in changed:
                    status = 'review'
                else:
                    target = moves.get(label, label)
                    status = 'moved' if label in moves else 'same'
                    verify(roots[key], row['stamp'], row['tip'], label, target)
                writer.writerow([topic['id'], o['panel'], key, row['stamp'], label,
                                 row['tip'], target, status])


def review(topics, repos, writer):
    """Bind changed excerpts to the exact Mermaid or prose line for human review."""
    writer.writerow(['topic', 'panel', 'repository', 'source', 'diagram line', 'pinned lines', 'comparison'])
    for topic in topics:
        for row in topic['repositories']:
            if row['status'] == 'frozen-part':
                continue
            key = row['repository']
            if row['status'] != 'measured':
                raise ValueError(f'{key} was not measured')
            changed = set(row['changedRanges'])
            if not changed:
                continue
            url = 'https://github.com/' + repos[key]['github']
            old, tip = row['stamp'], row['tip']
            for item in row['occurrences']:
                if item['range'] not in changed:
                    continue
                path, coords = item['range'].rsplit(':', 1)
                pinned = f"{url}/blob/{old}/{path}#L{coords.replace('-', '-L')}"
                line = item['line'].strip()
                if line.startswith(('=', '+', '-', '@')):
                    line = "'" + line
                writer.writerow([topic['id'], item['panel'], key, item['range'], line,
                                 pinned, f'{url}/compare/{old}...{tip}'])


def coverage(topics, roots, writer):
    """Inventory candidate package gaps. A declared file is not proof of behaviour."""
    declared = defaultdict(set)
    tips = {}
    for topic in topics:
        for row in topic['repositories']:
            if row['status'] == 'frozen-part':
                continue
            key = row['repository']
            if row['status'] != 'measured' or tips.setdefault(key, row['tip']) != row['tip']:
                raise ValueError(f'{key}: missing or inconsistent tip')
            declared[key].update(row['sources'])
    writer.writerow(['repository', 'tip', 'group', 'files', 'declared', 'example'])
    ignore = {'vendor', 'third_party', 'node_modules', 'tests', 'test', 'fixtures', 'archive',
              'dist', 'generated', 'target', 'deprecated', '__tests__', 'docs', 'assets'}
    for key, tip in sorted(tips.items()):
        if not re.fullmatch('[0-9a-f]{7,40}', tip):
            raise ValueError('invalid tip')
        groups = defaultdict(set)
        for path in git(roots[key], 'ls-tree', '-rz', '--name-only', tip).decode().split('\0'):
            parts = path.split('/')
            if not path or ignore.intersection(parts) or any(p.startswith('.') for p in parts):
                continue
            if not re.search(r'\.(rs|py|tsx?|jsx?|[cm]js|gd|cu|go|sh|swift|kt)$', path):
                continue
            if re.search(r'\.(test|spec|d)\.', path):
                continue
            depth = 2 if parts[0] in {'crates', 'packages', 'apps', 'services', 'workers', 'plugins', 'tools'} else 1
            group = '/'.join(parts[:-1][:depth]) or '.'
            groups[group].add(path)
        for group, files in sorted(groups.items()):
            writer.writerow([key, tip, group, len(files), len(files & declared[key]), min(files)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--review', action='store_true',
                      help='export changed claims, pinned lines and comparison links as CSV')
    mode.add_argument('--coverage', action='store_true',
                      help='inventory source groups and declared paths as CSV')
    mode.add_argument('--locations', action='store_true',
                        help='emit independently verified coordinates as CSV instead of a patch')
    args = parser.parse_args()
    roots = dict(pair.split('=', 1) for pair in
                 re.split(r'[,;\s]+', os.getenv('DIAGRAM_REPO_ROOTS', '')) if '=' in pair)
    roots['visionflow'] = '.'
    tree = Path('docs/diagrams').resolve()
    topics = json.loads(args.report.read_text())['topics']
    if args.review:
        repos = json.loads(Path('scripts/diagram-repositories.json').read_text())['repositories']
        repos['visionflow'] = {'github': 'DreamLab-AI/VisionFlow'}
        review(topics, repos, csv.writer(sys.stdout))
        return
    if args.coverage:
        coverage(topics, roots, csv.writer(sys.stdout))
        return
    if args.locations:
        locations(topics, roots, csv.writer(sys.stdout))
        return
    for topic in topics:
        path = (tree / topic['file']).resolve()
        if tree not in path.parents or 'archive' in path.parts or path.suffix != '.md':
            raise ValueError('invalid topic path')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != topic.get('sourceDigest'):
            raise ValueError(f'{path}: stale report, regenerate --drift-json')
        before = after = data.decode()
        for row in topic['repositories']:
            if (row['status'] != 'measured' or row['rangesChanged'] or row['filesDeleted']
                    or not row['rangesMoved'] or not row['stampOnTip']):
                continue
            try:
                after = plan(after, row, roots[row['repository']])
            except (KeyError, ValueError, subprocess.CalledProcessError) as exc:
                print(topic['id'], row['repository'], exc, file=sys.stderr)
        name = str(path.relative_to(Path.cwd()))
        sys.stdout.writelines(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                                   'a/' + name, 'b/' + name))


if __name__ == '__main__':
    main()
