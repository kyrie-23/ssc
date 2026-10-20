import ast
import importlib.util
import json
from pathlib import Path
import re
import string
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import filter_behavioral_cases as module


class FakeTokenizer:
    def encode(self, text, **kwargs):
        return {' Paris': [1], ' Rome': [2], 'Paris': [1], 'Rome': [2],
                'Paris extended': [1, 9], 'New York': [3, 4],
                ' New York': [3, 4], ' New Jersey': [3, 5], 'New Jersey':[3,5]}.get(text, [9])


class BehavioralTests(unittest.TestCase):
    def record(self, response, **kwargs):
        return dict(id='x', gold_a='Paris', gold_b='Rome', m_response=response, **kwargs)

    def test_soft_exclusive_and_ambiguous(self):
        expected = {'Paris': 'C', 'Rome': 'F_N', 'Paris or Rome': 'O', 'London': 'O', '': 'O',
                    'The answer is Paris.': 'C'}
        for response, group in expected.items():
            with self.subTest(response=response):
                self.assertEqual(module.label_record(self.record(response))['group'], group)

    def test_token_collapse_and_b_soft(self):
        r = module.label_record(self.record('Paris extended'), ('soft','token'), FakeTokenizer())
        self.assertEqual(r['group_token'], 'C')
        r = module.label_record(self.record('The answer is Rome.'), ('token',), FakeTokenizer())
        self.assertEqual(r['group'], 'F_N')
        self.assertFalse(r['b_exact_match'])

    def test_token_collision_with_b_is_ambiguous(self):
        r = module.label_record(self.record('Rome', m_token_ids=[1]), ('token',), FakeTokenizer())
        self.assertEqual(r['group'], 'O')
        self.assertEqual(r['reason_token'], 'b_soft_and_a_token_match')

    def test_both_soft_matches_remain_ambiguous_in_token_mode(self):
        r = module.label_record(self.record('Paris or Rome', m_token_ids=[1]), ('token',), FakeTokenizer())
        self.assertEqual(r['group'], 'O')

    def test_token_disagrees_without_changing_soft_result(self):
        r = module.label_record(self.record('The answer is Paris.'), ('soft','token'), FakeTokenizer())
        self.assertEqual((r['group_soft'], r['group_token']), ('C', 'O'))

    def test_shared_prefix_literal_rule_is_visible(self):
        rec = dict(id='x', gold_a='New York', gold_b='New Jersey', m_response='New York')
        r = module.label_record(rec, ('soft','token'), FakeTokenizer())
        self.assertEqual((r['group_soft'], r['group_token']), ('C', 'O'))
        self.assertTrue(r['answers_share_first_token'])

    def test_invalid_and_missing_fields(self):
        rec = self.record('Paris')
        rec['gold_b'] = 'The Paris!'
        self.assertFalse(module.label_record(rec)['valid_gold'])
        del rec['m_response']
        with self.assertRaises(ValueError):
            module.label_record(rec)

    def test_matcher_agrees_with_existing_code(self):
        # Extract only pure matcher functions; avoid importing GPU dependencies.
        tree = ast.parse((ROOT/'src'/'hotpot_support_experiment.py').read_text())
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('_normalize_text','soft_match')]
        scope = {'re': re, 'string': string}
        exec(compile(ast.Module(body=funcs, type_ignores=[]), '<existing_matcher>', 'exec'), scope)
        for prediction in ('Paris.', 'The answer is Paris', 'Paris or Rome', '', 'Yorkshire', 'the'):
            for target in ('Paris', 'Rome', 'York', '', 'the'):
                self.assertEqual(module.soft_match(prediction, target), bool(scope['soft_match'](prediction, target)))

    def test_cli_preserves_ids_and_requires_new_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = [self.record('Paris'), dict(self.record('Rome'), id='y')]
            path = root/'responses.jsonl'
            path.write_text('\n'.join(map(json.dumps, records)))
            cmd = [sys.executable, str(ROOT/'scripts'/'filter_behavioral_cases.py'),
                   '--answers', str(path), '--out_dir', str(root/'labels')]
            subprocess.run(cmd, check=True, capture_output=True)
            rows = [json.loads(line) for line in (root/'labels'/'labels.jsonl').read_text().splitlines()]
            self.assertEqual([r['group'] for r in rows], ['C', 'F_N'])
            self.assertEqual([r['id'] for r in rows], ['x', 'y'])
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == '__main__':
    unittest.main()
