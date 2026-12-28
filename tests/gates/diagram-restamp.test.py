"""Regression controls for the read-only relocation planner."""
import csv
import io
import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path

tool = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts/diagram-restamp.py'))


class Relocation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

        def git(*args):
            return subprocess.check_output(['git', '-C', tmp.name, *args]).decode().strip()

        git('init', '-q')
        git('config', 'user.name', 'Fixture')
        git('config', 'user.email', 'fixture@example.invalid')

        def snapshot(text):
            (self.root / 'code.js').write_text(text)
            git('add', 'code.js')
            git('commit', '-qm', 'snapshot')
            return git('rev-parse', 'HEAD')

        self.old = snapshot('a\nb\nc\n')
        self.tip = snapshot('new\na\nb\nchanged\n')
        line = '    A["code.js:1"]'
        self.row = dict(status='measured', repository='fixture', stamp=self.old,
                        tip=self.tip, rangesCited=1, changedRanges=[], removedRanges=[],
                        occurrences=[dict(line=line, offset=line.index(':'), panel='X-01.1',
                                          range='code.js:1')],
                        relocations=[{'from': 'code.js:1', 'to': 'code.js:2'}])
        self.topic = '---\nverified_commit: ' + self.old + '\n---\n' + line + '\n'

    def test_moves_only_identical_bytes(self):
        patch = tool['plan'](self.topic, self.row, self.root)
        self.assertIn(self.tip, patch)
        self.assertIn('code.js:2', patch)
        self.row['relocations'][0]['to'] = 'code.js:3'
        with self.assertRaises(ValueError):
            tool['plan'](self.topic, self.row, self.root)

    def test_stale_or_ambiguous_input(self):
        for topic in [self.topic.replace('code.js', 'other.js'), self.topic * 2]:
            with self.assertRaises(ValueError):
                tool['plan'](topic, self.row, self.root)

    def test_mixed_topic_keeps_review_and_deletion_distinct(self):
        for label, key in [('code.js:3', 'changedRanges'), ('gone.js:1', 'removedRanges')]:
            self.row[key].append(label)
            self.row['occurrences'].append(dict(panel='X-01.2', range=label))
        output = io.StringIO()
        tool['locations']([dict(id='X-01', repositories=[self.row])],
                          {'fixture': self.root}, csv.writer(output))
        records = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual([r['status'] for r in records], ['moved', 'review', 'deleted'])
        self.assertEqual([r['destination'] for r in records], ['code.js:2', '', ''])

    def test_review_links_changed_claim_only(self):
        self.row['changedRanges'] = ['code.js:1']
        self.row['occurrences'].append(dict(panel='X-01.2', range='code.js:3'))
        output = io.StringIO()
        tool['review']([dict(id='X-01', repositories=[self.row])],
                       {'fixture': {'github': 'fixture/repo'}}, csv.writer(output))
        records = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['panel'], 'X-01.1')
        self.assertTrue(records[0]['pinned lines'].endswith('/code.js#L1'))
        self.assertTrue(records[0]['comparison'].endswith(self.old + '...' + self.tip))

    def test_coverage_distinguishes_units_and_ignores_history(self):
        for path in ['crates/a/lib.rs', 'crates/b/main.rs', 'archive/old.rs', 'vendor/dep.rs']:
            file = self.root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text('fn main() {}')
        tool['git'](self.root, 'add', '.')
        tool['git'](self.root, 'commit', '-qm', 'packages')
        self.row.update(tip=tool['git'](self.root, 'rev-parse', 'HEAD').decode().strip(),
                        sources=['crates/a/lib.rs'])
        output = io.StringIO()
        tool['coverage']([dict(repositories=[self.row])], {'fixture': self.root}, csv.writer(output))
        groups = {r['group']: r['declared'] for r in csv.DictReader(io.StringIO(output.getvalue()))}
        self.assertEqual(groups, {'.': '0', 'crates/a': '1', 'crates/b': '0'})

    def test_utf16_and_compact_continuations(self):
        self.assertEqual(tool['replace_line']('🌐 code.js:1,2',
                         {10: ('code.js:1', 'code.js:2'), 13: ('code.js:2', 'code.js:3')}),
                         '🌐 code.js:2 :3')


if __name__ == '__main__':
    unittest.main()
