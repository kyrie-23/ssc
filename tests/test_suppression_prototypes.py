import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compute_empirical_means import build_pool, digest
from answer_tokenization import TOKEN_CONVENTION
from plot_suppression_prototypes import analyze, score_conditions


class PrototypeTests(unittest.TestCase):
    def test_direct_D_edit_has_no_perpendicular_alignment_change(self):
        rng=np.random.default_rng(1)
        h=rng.normal(size=(4,5));edited=h.copy();edited[:,0]+=3
        prototypes={s:rng.normal(size=(4,5)) for s in ('a','b')}
        center=rng.normal(size=(4,5))
        scores=score_conditions(dict(baseline=h,edited=edited),prototypes,center,np.array([1,0,0,0,0]))
        for s in ('a','b'):
            np.testing.assert_allclose(scores['edited'][s+'_perp'],scores['baseline'][s+'_perp'],atol=1e-12)
            self.assertFalse(np.allclose(scores['edited'][s],scores['baseline'][s]))

    def make_run(self,root):
        (root/'readouts').mkdir();(root/'means').mkdir();(root/'suppression').mkdir()
        ids=np.array(['q','r','s','t','u']);h=np.random.default_rng(3).normal(size=(5,4,5))
        source=root/'readouts/s_minus.npz';np.savez(source,ids=ids,H_s_minus=h)
        (root/'responses.jsonl').write_text('{}\n')
        metadata=dict(state='s_minus',token_convention_id=TOKEN_CONVENTION,inputs={'source':digest(source)})
        (root/'means/metadata.json').write_text(json.dumps(metadata))
        for side,token in [('a','1'),('b','2')]:
            pool=build_pool(h,ids,[token]*3+['9']*2,2)
            np.savez(root/f'means/token_{side}.npz',**pool)
        np.savez(root/'suppression/states.npz',baseline=h[0],D_lambda_1=h[0]+2)
        status=dict(status='COMPLETE',example_id='q',window=[2,3],
                    hashes={'responses':digest(root/'responses.jsonl')})
        (root/'suppression/status.json').write_text(json.dumps(status))
        return h

    def test_query_excluded_from_fixed_means_and_center(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);h=self.make_run(root)
            report=analyze(root,root/'suppression',root/'means',root/'out',2,np.array([1,0,0,0,0]))
            self.assertEqual(report['remaining_class_counts'],dict(a=2,b=2))
            with np.load(root/'out/fixed_references.npz') as z:
                np.testing.assert_allclose(z['prototype_a'],h[1:3].mean(0))
                np.testing.assert_allclose(z['center'],h[1:].mean(0))
            self.assertTrue((root/'out/prototype_alignment.png').is_file())
            self.assertTrue((root/'out/alignment.csv').is_file())
            with self.assertRaises(ValueError):analyze(root,root/'suppression',root/'means',root/'out')

    def test_insufficient_counts_not_silently_relaxed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.make_run(root)
            report=analyze(root,root/'suppression',root/'means',root/'out',5)
            self.assertEqual(report['prototype_status'],dict(a='insufficient_references',b='insufficient_references'))
            self.assertFalse((root/'out/alignment.csv').exists())


if __name__=='__main__':unittest.main()
