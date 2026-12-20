import io
from types import SimpleNamespace
import unittest

import residency_prefix_probe as p


class PrefixTests(unittest.TestCase):
    def test_edit_changes_answer_not_body(self):
        for seed in p.m.SEEDS:
            old, revised, back = p.branch(seed, 2048, list)
            n = revised[2]
            self.assertEqual(old[0][:n], revised[0][:n])
            self.assertNotEqual(old[0][n], revised[0][n])
            self.assertNotEqual(old[1], revised[1])
            self.assertIn(revised[1], ''.join(revised[0][n:]))
            self.assertEqual((old[0], old[1], n), back)

    def run_lines(self, change=None):
        lines = ['RESUME 2', 'PP 3 3 5 1000', 'REUSED 2', 'T 1',
                 'DONE 1 3 5 2 stop 0 0 2 0 0 0 0 0.0 1 0 chunk=1 experts_streamed=10']
        if change:
            i, value = change
            lines[i] = value
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO('\n'.join(lines)))
        return p.query(proc, SimpleNamespace(decode=lambda ids: '123456'), [1, 2, 3], '123456', 2)

    def test_reuse(self):
        row = self.run_lines()
        self.assertEqual((row['fresh'], row['reused']), (1, 2))
        self.assertGreaterEqual(row['elapsed_ms'], row['ttft_ms'])

    def test_reject_incomplete_or_stale_reuse(self):
        for change in [(0, 'RESUME 3'), (2, 'REUSED 0'), (3, 'ERR failed'), (4, ''),
                       (4, 'DONE 1 3 5 2 stop 0 0 2 0 0 0 0 0.0 2 0'),
                       (4, 'DONE 1 3 nan 2 stop 0 0 2 0 0 0 0 0.0 1 0')]:
            with self.subTest(change=change), self.assertRaises(p.m.ProtocolError):
                self.run_lines(change)


if __name__ == '__main__':
    unittest.main()
