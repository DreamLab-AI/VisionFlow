import runpy
import unittest
from pathlib import Path

audit = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts/diagram-core-audit.py'))


class ReverseAudit(unittest.TestCase):
    def test_relocation(self):
        locate = audit['locate']
        self.assertEqual(locate([b'a'], [b'b', b'a'], 1, 1), (2, 2))
        self.assertIsNone(locate([b'a'], [b'b', b'a', b'a'], 1, 1))
        self.assertIsNone(locate([b'a'], [b'b'], 1, 1))

    def test_scope(self):
        category = audit['category']
        self.assertIsNone(category('tests/main.rs'))
        self.assertIsNone(category('client/auth.spec.ts'))
        self.assertEqual(category('src/bin/a.rs'), 'entry')
        self.assertEqual(category('deploy/run', '100755'), 'tool')
        self.assertEqual(category('.github/workflows/publish.yml'), 'workflow')

    def test_candidate_coordinates(self):
        text = '// .get("/ignored")\n.route(\n "/health", get(check))\nenum JobState {}'
        self.assertEqual(list(audit['details']('src/routes.rs', text)),
                         [('route', '/health', 2), ('boundary', 'JobState', 4)])

    def test_numbered_sections(self):
        url = b'https://github.com/org/repo/blob/' + b'a' * 40 + b'/src/lib.rs#L3-L8'
        class Corpus:
            rev = 'a' * 40
            def read(self, rev, path):
                return [url, b'## VC-14.7 Frames', url, b'## Notes', url]
        self.assertEqual(list(audit['links']({'topics': [{'file': 'x'}]}, Corpus(), 'org/repo')),
                         [('src/lib.rs', 'a' * 40, 3, 8, 'VC-14.7')])


if __name__ == '__main__':
    unittest.main()
