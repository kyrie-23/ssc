import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from compute_empirical_means import build_pool, digest
from plot_behavior_alignment import score_alignment
from plot_cached_nc import class_selection, resolve_checkpoint
from plot_cache_utils import CONTEXTS


def fixture(root):
    rng=np.random.default_rng(4)
    ids=np.array([str(i) for i in range(18)])
    baseline=rng.normal(size=(18,4,5)).astype(np.float32)
    states={context:baseline+offset for context,offset in zip(CONTEXTS,(0,.1,-.1))}
    (root/'readouts').mkdir()
    for context,h in states.items():
        np.savez(root/'readouts'/f'{context}.npz',ids=ids,**{'H_'+context:h})
    means=root/'means_sminus'; means.mkdir()
    pools=[]
    for side,labels in (('a',np.repeat(['2','3','4'],6)),('b',np.tile(['5','6','7'],6))):
        pool=build_pool(baseline,ids,labels,5); pools.append(pool)
        np.savez(means/f'token_{side}.npz',**pool)
    (means/'metadata.json').write_text(json.dumps(dict(state='s_minus',token_convention_id='answer_start_no_added_space_v2',inputs={'baseline':digest(root/'readouts/s_minus.npz')})))
    (root/'cleaning').mkdir()
    rows=[dict(id=sid,cleaning=dict(labels={'group_soft':'F_N' if i<9 else 'C'},eligible={'soft':True})) for i,sid in enumerate(ids)]
    (root/'cleaning/audited.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    np.savez(root/'weights.npz',token_ids=np.arange(2,8),weights=rng.normal(size=(6,5)).astype(np.float32))
    return ids,states,pools


class CachedPlotTests(unittest.TestCase):
    def test_missing_checkpoint_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(ValueError,'actual checkpoint path'):
                resolve_checkpoint(root/'missing')
            result=subprocess.run([sys.executable,str(ROOT/'scripts/plot_cached_nc.py'),
                '--run_dir',str(root),'--model_dir',str(root/'missing'),
                '--out_dir',str(root/'plots')],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('actual checkpoint path',result.stderr)
            self.assertFalse((root/'plots').exists())

    def test_checkpoint_index_selects_output_head_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'lm_head.weight':'head.safetensors'}}))
            with self.assertRaisesRegex(ValueError,'Missing output-head'):
                resolve_checkpoint(root)
            (root/'head.safetensors').touch()
            self.assertEqual(resolve_checkpoint(root),root.resolve())

    def test_hub_resolution_downloads_only_head_shard_at_index_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot=Path(tmp)/('a'*40); snapshot.mkdir()
            index=snapshot/'model.safetensors.index.json'
            index.write_text(json.dumps({'weight_map':{'lm_head.weight':'head.safetensors','model.layers.0.weight':'other.safetensors'}}))
            with patch('huggingface_hub.hf_hub_download',side_effect=[str(index),str(snapshot/'head.safetensors')]) as download:
                self.assertEqual(resolve_checkpoint(model_name='Qwen/test',revision='main'),snapshot)
                self.assertEqual(download.call_count,2)
                self.assertEqual(download.call_args.args,('Qwen/test','head.safetensors'))
                self.assertEqual(download.call_args.kwargs['revision'],'a'*40)
    def test_leave_one_out_cosine_and_fixed_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids,states,pools=fixture(Path(tmp))
            scores,counts,matched=score_alignment(ids,states,pools)
            self.assertTrue(matched.all())
            np.testing.assert_array_equal(counts,5)
            target=states['s_minus'][1:6].mean(0,dtype=np.float64)
            h=states['s_plus'][0].astype(np.float64)
            expected=(h*target).sum(-1)/(np.linalg.norm(h,axis=-1)*np.linalg.norm(target,axis=-1))
            np.testing.assert_allclose(scores[0,1,0],expected)
            np.testing.assert_allclose(scores[:,:,2],scores[:,:,1]-scores[:,:,0])
            pools[0]['min_per_class']=np.array(6)
            self.assertFalse(score_alignment(ids,states,pools)[2].any())

    def test_class_filter_is_total_not_loo(self):
        h=np.ones((7,2,3))
        pool=build_pool(h,list(map(str,range(7))),['20']*5+['3']*2,5)
        keep,labels,tokens=class_selection(pool,5)
        self.assertEqual(keep.sum(),5)
        self.assertEqual(tokens.tolist(),[20])
        self.assertEqual(labels.tolist(),[0]*5)

    def test_alignment_cli_writes_coverage_and_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); ids,states,_=fixture(root)
            # Old artifacts retain low-count sums even when saved eligibility
            # was five. New default must actually admit these three-member classes.
            for side,labels in (('a',np.repeat(np.arange(6).astype(str),3)),
                                ('b',np.tile(np.arange(6).astype(str),3))):
                pool=build_pool(states['s_minus'],ids,labels,5)
                self.assertFalse(pool['eligible'].any())
                np.savez(root/'means_sminus'/f'token_{side}.npz',**pool)
            cmd=[sys.executable,str(ROOT/'scripts/plot_behavior_alignment.py'),'--run_dir',str(root),'--out_dir',str(root/'plots')]
            subprocess.run(cmd,check=True,capture_output=True)
            report=json.loads((root/'plots/summary.json').read_text())
            self.assertEqual(report['min_remaining'],[2,2])
            self.assertEqual(report['saved_artifact_thresholds'],[5,5])
            self.assertEqual(report['coverage']['F_N']['plotted'],9)
            self.assertEqual(report['coverage']['C']['plotted'],9)
            self.assertTrue((root/'plots/alignment.png').stat().st_size>1000)
            for target in ('a','b'):
                self.assertGreater((root/'plots/layer_diagnostics'/f'empirical_{target}_layers.png').stat().st_size,1000)
            layers=json.loads((root/'plots/layer_diagnostics/layer_diagnostics.json').read_text())
            self.assertEqual(layers['coverage']['F_N']['n'],report['coverage']['F_N']['plotted'])
            self.assertEqual({p.name for p in (root/'plots').iterdir()},
                             {'alignment.png','per_example.npz','per_layer.csv','summary.json','layer_diagnostics'})
            previous=(root/'plots/summary.json').read_bytes()
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
            self.assertEqual((root/'plots/summary.json').read_bytes(),previous)
            subprocess.run(cmd[:-1]+[str(root/'centered'),'--centering','reference'],check=True,capture_output=True)

    @unittest.skipUnless(importlib.util.find_spec('neural_collapse'),'Optional NC dependency not installed')
    def test_actual_nc_suite_real_and_shuffle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); fixture(root)
            cmd=[sys.executable,str(ROOT/'scripts/plot_cached_nc.py'),'--run_dir',str(root),
                 '--weights_npz',str(root/'weights.npz'),'--out_dir',str(root/'nc')]
            result=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            report=json.loads((root/'nc/summary.json').read_text())
            self.assertEqual(report['targets']['a']['n_examples'],18)
            self.assertEqual(report['targets']['b']['status'],'complete')
            with np.load(root/'nc/labels_a.npz') as z:
                np.testing.assert_array_equal(np.sort(z['labels']),np.sort(z['shuffled'][0]))
            self.assertTrue((root/'nc/nc_a.png').stat().st_size>1000)
            self.assertEqual({p.name for p in (root/'nc').iterdir()},
                             {'nc_a.png','nc_b.png','nc_a.csv','nc_b.csv',
                              'labels_a.npz','labels_b.npz','weights_a.npz','weights_b.npz','summary.json'})
            previous=(root/'nc/summary.json').read_bytes()
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
            self.assertEqual((root/'nc/summary.json').read_bytes(),previous)


if __name__=='__main__': unittest.main()
