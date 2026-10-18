import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from compute_empirical_means import build_pool
from plot_behavior_nc import select_groups
from test_cached_plots import fixture


class BehaviorNCTests(unittest.TestCase):
    def test_threshold_is_within_both_groups_not_global(self):
        ids=np.array([str(i) for i in range(10)])
        pool=build_pool(np.ones((10,3,4)),ids,['2']*4+['3']*6,2)
        groups=np.array(['F_N']*3+['C']+['F_N']*3+['C']*3)
        tokens,selected,_=select_groups(pool,groups,np.ones(10,bool),2)
        self.assertEqual(tokens.tolist(),[3])
        self.assertEqual(selected['C'][0].sum(),3)
        self.assertEqual(selected['F_N'][0].sum(),3)

    def test_group_class_sets_match_and_eligibility_is_respected(self):
        ids=np.array([str(i) for i in range(12)])
        pool=build_pool(np.ones((12,3,4)),ids,['2']*6+['3']*6,2)
        groups=np.array(['F_N','C']*6)
        eligible=np.ones(12,bool);eligible[0]=False
        tokens,selected,_=select_groups(pool,groups,eligible,2)
        self.assertEqual(tokens.tolist(),[2,3])
        self.assertFalse(selected['F_N'][0][0])
        self.assertEqual(set(selected['F_N'][1]),set(selected['C'][1]))

    @unittest.skipUnless(importlib.util.find_spec('neural_collapse'),'Optional NC dependency')
    def test_end_to_end_actual_nc_metrics_and_layer_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root)
            path=root/'cleaning/audited.jsonl'
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            for i,row in enumerate(rows): row['cleaning']['labels']['group_soft']='F_N' if i%2==0 else 'C'
            path.write_text('\n'.join(map(json.dumps,rows)))
            cmd=[sys.executable,str(ROOT/'scripts/plot_behavior_nc.py'),'--run_dir',str(root),
                 '--weights_npz',str(root/'weights.npz'),'--out_dir',str(root/'plots')]
            result=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            report=json.loads((root/'plots/summary.json').read_text())
            self.assertEqual(report['min_per_class_within_group'],2)
            for target in ('a','b'):
                self.assertEqual(report['targets'][target]['n_common_classes'],3)
                self.assertEqual(report['targets'][target]['groups']['C']['retained'],9)
                self.assertEqual(report['targets'][target]['status'],'complete')
            with (root/'plots/nc_a.csv').open() as stream: metrics=list(csv.DictReader(stream))
            self.assertEqual({int(row['layer']) for row in metrics},{1,2,3})
            self.assertEqual({row['condition'] for row in metrics},{'real','shuffled'})
            self.assertEqual(len(list((root/'plots').glob('*.png'))),8)
            for group in ('F_N','C'):
                with np.load(root/'plots'/f'cohort_a_{group}.npz') as z:
                    np.testing.assert_array_equal(np.sort(z['labels']),np.sort(z['shuffled'][0]))
            cmd[-1]=str(root/'empty');cmd+=['--min_per_class','10']
            result=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('not_estimable',json.loads((root/'empty/summary.json').read_text())['targets']['a']['status'])
            self.assertFalse(list((root/'empty').glob('*.png')))


if __name__=='__main__': unittest.main()
