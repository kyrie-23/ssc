import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from answer_tokenization import TOKEN_CONVENTION
from compute_empirical_means import digest
from capture_suppression_batch import make_plan,main as capture_main
from plot_suppression_batch_nc import select_classes,structural_metrics,main as plot_main,outcome_membership
from plot_suppression_outcomes import coverage_report,main as outcome_main


class BatchTests(unittest.TestCase):
    def make_source(self,root,n=6,a=1,b=2):
        (root/'scanner').mkdir()
        (root/'run.json').write_text(json.dumps(dict(status='COMPLETE',args={'model_name':'fake','torch_dtype':'float32'})))
        records=[dict(id=str(i),gold_a='Alpha',gold_b='Beta',m_response='Alpha',p_response='Alpha') for i in range(n)]
        (root/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        candidates=[dict(r,pilot_eligible=True,a_div=a,b_div=b,a_tokens=[a],b_tokens=[b],
                         peak_layer=1,proposed_suppression_blocks=[2]) for r in records]
        (root/'scanner/candidates.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in candidates))
        (root/'scanner/summary.json').write_text(json.dumps(dict(token_convention_id=TOKEN_CONVENTION,
            hashes={'responses':digest(root/'responses.jsonl')})))

    def test_plan_sampling_and_coverage_without_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.make_source(root)
            a=make_plan(root,root/'scanner/candidates.jsonl',4,17)
            b=make_plan(root,root/'scanner/candidates.jsonl',4,17)
            self.assertEqual(a,b);self.assertEqual(a['n_selected'],4)
            self.assertEqual(a['coverage']['a']['thresholds']['2'],dict(n_classes=1,n_examples=4))

    def test_relational_geometry_distinguishes_rotation_and_scale(self):
        h=np.random.default_rng(2).normal(size=(6,4));y=np.array([0,0,0,1,1,1])
        rotation=np.linalg.qr(np.random.default_rng(3).normal(size=(4,4)))[0]
        rotated=structural_metrics(h@rotation,y,h)
        self.assertAlmostEqual(rotated['pairwise_squared_distance_relative_change'],0,places=12)
        self.assertAlmostEqual(rotated['normalized_gram_change'],0,places=12)
        self.assertGreater(rotated['state_displacement_mean'],0)
        scaled=structural_metrics(2*h,y,h)
        self.assertAlmostEqual(scaled['normalized_gram_change'],0,places=12)
        self.assertAlmostEqual(scaled['centered_gram_relative_change'],3,places=12)

    def test_fixed_token_selection(self):
        keep,y,tokens=select_classes(np.array([1,1,2,3,3,3]),2)
        np.testing.assert_array_equal(keep,[True,True,False,True,True,True])
        np.testing.assert_array_equal(y,[0,0,1,1,1]);np.testing.assert_array_equal(tokens,[1,3])

    def test_outcome_join_and_sparse_coverage(self):
        ids=np.array(['x','y','z','w','v'])
        outcomes=['F_N','C','F_N','O','C']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            records=[dict(id=sid,baseline_group='C',outcomes={
                'baseline':{'post_group':'C'},'D_lambda_1':{'post_group':label}}) for sid,label in zip(ids,outcomes)]
            (root/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in reversed(records)))
            labels=outcome_membership(root,ids,'D_lambda_1')
            np.testing.assert_array_equal(labels,outcomes)
            report=coverage_report(ids,{'a':np.array([1,1,1,2,2]),'b':np.array([3,4,5,6,4])},labels,2)
            self.assertEqual(sum(r['n_raw'] for r in report.values()),5)
            self.assertEqual(report['switched']['targets']['a']['n_examples'],2)
            self.assertFalse(report['switched']['targets']['a']['estimable'])
            self.assertEqual(report['other']['targets']['b']['n_classes'],0)
            np.savez(root/'states.npz',ids=ids,groups=np.array(['C']*5),a_div=np.array([1,1,1,2,2]),b_div=np.array([3,4,5,6,4]))
            (root/'status.json').write_text(json.dumps(dict(status='COMPLETE',token_convention_id=TOKEN_CONVENTION,
                conditions=['baseline','D_lambda_1'])))
            with patch.object(sys,'argv',['outcomes','--batch_dir',str(root),'--out_dir',str(root/'out')]):outcome_main()
            summary=json.loads((root/'out/summary.json').read_text())
            self.assertEqual(summary['status'],'COMPLETE')
            self.assertTrue(all(r['status'].startswith('not_estimable') for r in summary['coverage'].values()))
            records[0]['outcomes']['baseline']['post_group']='O'
            (root/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            with self.assertRaisesRegex(ValueError,'verified baseline collapse'):outcome_membership(root,ids,'D_lambda_1')

    def test_capture_checkpoint_and_resume_with_tiny_model(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        from causal_patch_example import generate
        torch.manual_seed(4)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,
            max_position_embeddings=64,eos_token_id=31,pad_token_id=31)).eval()
        inp=dict(input_ids=torch.tensor([[1,2,3]]),attention_mask=torch.ones(1,3,dtype=torch.long))
        with torch.inference_mode():a=int(model(**inp).logits[0,-1].argmax())
        b=(a+1)%31
        class Tok:
            eos_token_id=31
            def decode(self,ids,skip_special_tokens=False,**kwargs):return 'Alpha' if skip_special_tokens else 'PROMPT'
            def encode(self,text,**kwargs):
                if text=='PROMPT':return [1,2,3]
                if text.startswith('PROMPT'):return [1,2,3]+self.encode(text[6:])
                return [a] if text=='Alpha' else [b]
        ids,_=generate(model,Tok(),inp,2)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.make_source(root,2,a,b)
            plan=make_plan(root,root/'scanner/candidates.jsonl');(root/'plan.json').write_text(json.dumps(plan))
            for i in range(2):
                folder=root/f'example_{i:06d}/s_minus';folder.mkdir(parents=True)
                (folder/'manifest.json').write_text(json.dumps(dict(id=str(i),status='COMPLETE',
                    input_ids=[1,2,3],attention_mask=[1,1,1],generated_token_ids=ids,max_new_tokens=2)))
            argv=['batch','--run_dir',str(root),'--plan',str(root/'plan.json'),'--out_dir',str(root/'out'),
                  '--device','cpu','--random_repeats','0']
            for resume in (False,True):
                with patch.object(sys,'argv',argv+(['--resume'] if resume else [])),\
                     patch('transformers.AutoTokenizer.from_pretrained',return_value=Tok()),\
                     patch('transformers.AutoModelForCausalLM.from_pretrained',return_value=model):capture_main()
            report=json.loads((root/'out/status.json').read_text())
            self.assertEqual(report['status'],'COMPLETE');self.assertEqual(report['n_complete'],2)
            with np.load(root/'out/states.npz') as z:self.assertEqual(z['H_baseline'].shape,(2,3,16))

    def test_original_nc_suite_paired_scale_response_and_rendering(self):
        try:from get_nc import compute_layer_nc_metrics
        except ModuleNotFoundError:self.skipTest('Optional original NC dependency unavailable')
        rng=np.random.default_rng(9);h=rng.normal(size=(8,3,5)).astype('float32');y=np.repeat([0,1],4)
        w=torch.from_numpy(rng.normal(size=(2,5)).astype('float32'))
        before=compute_layer_nc_metrics(torch.from_numpy(h[:,1]),torch.from_numpy(y),w,10,'log')
        after=compute_layer_nc_metrics(torch.from_numpy(2*h[:,1]),torch.from_numpy(y),w,10,'log')
        self.assertAlmostEqual(after['nc1_cdnv'],before['nc1_cdnv']/4,places=5)
        self.assertAlmostEqual(after['simcos_mean'],before['simcos_mean'],places=5)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            np.savez(root/'states.npz',ids=np.array([str(i) for i in range(8)]),groups=np.array(['C']*8),
                a_div=y+1,b_div=y+3,H_baseline=h,H_D_lambda_1=2*h)
            np.savez(root/'weights.npz',token_ids=np.array([1,2,3,4]),weights=np.concatenate([w.numpy(),w.numpy()]))
            status=dict(status='COMPLETE',token_convention_id=TOKEN_CONVENTION,conditions=['baseline','D_lambda_1'],
                        post_groups={'baseline':{'C':8},'D_lambda_1':{'F_N':8}})
            (root/'status.json').write_text(json.dumps(status))
            with patch.object(sys,'argv',['plot','--batch_dir',str(root),'--out_dir',str(root/'plots')]):plot_main()
            self.assertTrue((root/'plots/nc_a.png').exists())
            self.assertTrue((root/'plots/nc_b_changes.png').exists())
            self.assertEqual(json.loads((root/'plots/summary.json').read_text())['status'],'COMPLETE')
            responses=[dict(id=str(i),baseline_group='C',outcomes={'baseline':{'post_group':'C'},
                'D_lambda_1':{'post_group':'F_N' if i%2 else 'C'}}) for i in range(8)]
            (root/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in responses))
            with patch.object(sys,'argv',['plot','--batch_dir',str(root),'--outcome_group','switched',
                    '--out_dir',str(root/'switched')]):plot_main()
            subgroup=json.loads((root/'switched/summary.json').read_text())
            self.assertEqual(subgroup['n_input'],4)
            self.assertEqual(subgroup['targets']['a']['n_classes'],2)
            self.assertEqual(subgroup['targets']['a']['ids'],['1','3','5','7'])
            with patch.object(sys,'argv',['outcomes','--batch_dir',str(root),'--out_dir',str(root/'outcomes')]):outcome_main()
            self.assertTrue((root/'outcomes/outcome_changes_b.png').exists())
            self.assertTrue((root/'outcomes/stayed_collapsed/nc_a.csv').exists())


if __name__=='__main__':unittest.main()
