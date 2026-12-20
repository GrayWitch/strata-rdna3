from types import SimpleNamespace
import unittest
from unittest import mock

import residency_quality_probe as p


class QualityScreenTests(unittest.TestCase):
    def test_final_text(self):
        self.assertEqual(p.final_text('99</think> 21 ', True), '21')
        self.assertEqual(p.final_text('21', True), '')
        self.assertEqual(p.final_text('1</think>2</think>3', True), '')
        self.assertEqual(p.final_text('21', False), '21')

    def run_screen(self, focus=False, finish='stop', reused=0):
        inputs = []
        answers = p.q.answers()
        long_keys = p.q.long_prompt(1450, 1)[1]

        def encode(text, parse_special):
            inputs.append(text)
            self.assertTrue(parse_special)
            return [1, 2, 3]

        def generate(_stdin, _stdout, ids, limit, _decode):
            self.assertEqual(inputs[-1].endswith('<think>'), focus)
            self.assertEqual(limit, 12288 if focus else (1024 if len(inputs) == 1 else 512))
            if len(inputs) == 1:
                text = '[' + ','.join(answers[k] for k in long_keys) + ']'
            else:
                text = '21' if len(inputs) == 2 else 'invalid'
            return dict(read_tokens=len(ids), reused=reused, answer=('x</think>' if focus else '') + text,
                        generated=3, sha256='mock',
                        done=f'DONE 3 3 1 2 {finish} 0 0 {reused} 0 0 0 0 0.0 3 0')

        with mock.patch.object(p.m, 'generate', side_effect=generate):
            return p.run_quality(SimpleNamespace(stdin=None, stdout=None),
                                 SimpleNamespace(encode=encode, decode=None), 1, focus)

    def test_scope_and_order(self):
        for focus, count in [(False, 81), (True, 4)]:
            result = self.run_screen(focus)
            self.assertEqual(len(result['requests']), count)
            self.assertEqual(result['requests'][1]['ids'], ['math20'])
            self.assertEqual(result['correct'], 21)
            self.assertIn('invalid', [r['unparsed'] for r in result['requests']])

    def test_truncated_not_accepted(self):
        result = self.run_screen(True, finish='length')
        self.assertEqual(result['correct'], 0)
        self.assertEqual(len(result['wrong']), 23)

    def test_rejected_reuse(self):
        with self.assertRaises(p.m.ProtocolError):
            self.run_screen(True, reused=1)


if __name__ == '__main__':
    unittest.main()
