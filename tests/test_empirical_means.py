import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'compute_empirical_means.py'
sys.path.insert(0,str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location('empirical_means', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class EmpiricalMeansTests(unittest.TestCase):
    def test_exact_arithmetic_and_leave_one_out_threshold(self):
        h = np.arange(24, dtype=float).reshape(6, 2, 2)
        ids = [str(i) for i in range(6)]
        pool = module.build_pool(h, ids, ['Paris'] * 6, 5)
        np.testing.assert_allclose(pool['means'][0], h.mean(0))
        mean, count = module.get_mean(pool, 'Paris', exclude_id='0', exclude_state=h[0])
        self.assertEqual(count, 5)
        np.testing.assert_allclose(mean, h[1:].mean(0))
        small = module.build_pool(h[:5], ids[:5], ['Paris'] * 5, 5)
        self.assertTrue(small['eligible'][0])
        self.assertIsNone(module.get_mean(small, 'Paris', exclude_id='0', exclude_state=h[0])[0])
        with self.assertRaises(ValueError):
            module.get_mean(pool, 'Paris', exclude_id='0')

    def test_sparse_classes_retained_and_missing_not_zero(self):
        h = np.ones((3, 2, 2))
        pool = module.build_pool(h, ['a', 'b', 'c'], ['Paris', 'Rome', None], 5)
        self.assertEqual(pool['counts'].tolist(), [1, 1])
        self.assertFalse(pool['eligible'].any())
        self.assertEqual(pool['class_index'].tolist(), [0, 1, -1])
        self.assertEqual(module.get_mean(pool, 'missing'), (None, 0))
        empty = module.build_pool(h, ['a', 'b', 'c'], [None] * 3, 5)
        self.assertEqual(empty['means'].shape, (0, 2, 2))

    def test_token_prefix_and_shared_token_classes(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return {'alpha': [1, 2], 'beta': [1, 3], 'prefix': [1],
                        'gamma': [1, 2, 4]}[text]
        tok = Tokenizer()
        self.assertEqual(module.first_divergent_tokens(tok, 'alpha', 'beta'), (2, 3))
        self.assertEqual(module.first_divergent_tokens(tok, 'prefix', 'alpha'), (-1, -1))
        self.assertEqual(module.first_divergent_tokens(tok, 'gamma', 'beta'), (2, 3))

    def test_answer_normalization_preserves_identity(self):
        self.assertEqual(module.canonical_answer(' New  York\n'), 'New York')
        self.assertNotEqual(module.canonical_answer('US'), module.canonical_answer('us'))

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            module.validate_ids(['one', 'one'])

    def test_cli_join_masks_nonfinite_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h = np.arange(24, dtype=float).reshape(6, 2, 2)
            h[4, 0, 0] = np.nan
            np.savez(root/'states.npz', ids=np.array(['0','1','2','3','4','5']),
                     H_s_minus=h, ok_s_minus=np.array([True,True,False,True,True,True]))
            records = [dict(id=str(i), gold_a='New York', gold_b='Rome') for i in (5,4,2,1,0)]
            (root/'answers.jsonl').write_text('\n'.join(map(json.dumps, records)))
            cmd = [sys.executable, str(SCRIPT), '--states', str(root/'states.npz'),
                   '--answers', str(root/'answers.jsonl'), '--state', 's_minus',
                   '--definition', 'answer', '--min_per_class', '2', '--out_dir', str(root/'out')]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            with np.load(root/'out'/'answer_a.npz', allow_pickle=False) as p:
                self.assertEqual(p['counts'].tolist(), [3])
                np.testing.assert_allclose(p['means'][0], h[[0,1,5]].mean(0))
            report = json.loads((root/'out'/'metadata.json').read_text())
            self.assertEqual({v['reason'] for v in report['exclusions']},
                             {'capture_failed', 'missing_answer_record', 'nonfinite_state'})
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == '__main__':
    unittest.main()
