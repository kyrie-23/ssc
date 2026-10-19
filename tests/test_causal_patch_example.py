from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from causal_patch_example import (capture_baseline,choose_example,clean_flip,decoder_components,
                                  evaluate_patch,exact_inputs,generate,patch_output)


class Tokenizer:
    def decode(self,ids,**kwargs): return ' '.join(map(str,ids))


class PatchTests(unittest.TestCase):
    def test_select_only_exports_review_record_without_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'run.json').write_text(json.dumps(dict(status='COMPLETE',args={'model_name':'not-a-real-model'})))
            record=dict(id='test',gold_a='Paris',gold_b='Rome',p_response='Paris',m_response='Rome',
                        s0_response='Paris',p_token_ids=[2],m_token_ids=[3])
            (root/'responses.jsonl').write_text(json.dumps(record)+'\n')
            for c in ('s_minus','s_plus','s_null'):
                folder=root/'example_000000'/c;folder.mkdir(parents=True)
                (folder/'manifest.json').write_text(json.dumps(dict(id='test',context=c,status='COMPLETE',
                    input_ids=[1,4,5],attention_mask=[1,1,1],generated_token_ids=[3],max_new_tokens=32)))
            script=Path(__file__).resolve().parents[1]/'scripts/causal_patch_example.py'
            result=subprocess.run([sys.executable,str(script),'--run_dir',str(root),'--select_only',
                                   '--out_dir',str(root/'selection')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            saved=json.loads((root/'selection/selection.json').read_text())
            self.assertEqual(saved['record']['id'],'test')
            self.assertEqual(saved['manifests']['s_minus']['input_ids'],[1,4,5])
            self.assertEqual({p.name for p in (root/'selection').iterdir()},{'selection.json'})

    def test_selection_uses_baseline_only_and_prefers_null_a(self):
        def record(sid,null):
            return dict(id=sid,gold_a='Paris',gold_b='Rome',p_response='Paris',m_response='Rome',
                        s0_response=null,p_token_ids=[2,9],m_token_ids=[3,9])
        records={'one':record('one','unknown'),'two':record('two','Paris')}
        self.assertEqual(choose_example(records)['id'],'two')
        self.assertEqual(choose_example(records,'one')['id'],'one')
        records['two']['m_token_ids']=[2,3]
        self.assertFalse(clean_flip(records['two']))
        with self.assertRaises(ValueError): choose_example(records,'two')

    def test_patch_changes_only_target_and_fires_once(self):
        module=torch.nn.Identity()
        x=torch.arange(12,dtype=torch.float32).reshape(1,3,4)
        donor=torch.full((4,),-1.)
        with patch_output(module,2,donor) as state:
            output=module(x)
            torch.testing.assert_close(output[:,:2],x[:,:2])
            torch.testing.assert_close(output[0,2],donor)
            torch.testing.assert_close(module(x),x) # never applies twice
        self.assertEqual(state['calls'],1)
        self.assertFalse(module._forward_hooks)

    def test_random_control_has_matched_edit_norm(self):
        module=torch.nn.Identity();x=torch.zeros(1,3,5);donor=torch.arange(5,dtype=torch.float32)
        with patch_output(module,2,donor,mode='random',reference=x[0,2]) as state:
            output=module(x)
        self.assertAlmostEqual(state['edit_norm'],float(donor.norm()),places=5)
        self.assertFalse(torch.equal(output[0,2],donor))

    def test_hook_cleanup_after_failure_and_padding_rejected(self):
        module=torch.nn.Identity()
        with self.assertRaises(RuntimeError):
            with patch_output(module,0,torch.ones(4)): raise RuntimeError('test')
        self.assertFalse(module._forward_hooks)
        with self.assertRaises(ValueError): exact_inputs(dict(input_ids=[1,2],attention_mask=[0,1]),'cpu')

    def test_real_qwen_identity_patch_preserves_logits_and_generated_tokens(self):
        torch.manual_seed(5)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=24,hidden_size=16,intermediate_size=32,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=64,
            eos_token_id=None,pad_token_id=0)).eval()
        inputs=exact_inputs(dict(input_ids=[1,4,5],attention_mask=[1,1,1]),'cpu')
        baseline_ids,_=generate(model,Tokenizer(),inputs,3)
        for component in ('mlp','attention'):
            modules=decoder_components(model,component)
            activations,baseline=capture_baseline(model,inputs,modules,2,3)
            for layer in (1,2):
                trial=evaluate_patch(model,Tokenizer(),inputs,modules[layer-1],activations[layer],2,3,3)
                self.assertEqual(trial['generated_token_ids'],baseline_ids)
                self.assertAlmostEqual(trial['margin_b_minus_a'],baseline['margin_b_minus_a'],places=6)
                self.assertEqual(trial['edit_norm'],0.)
                self.assertFalse(modules[layer-1]._forward_hooks)


if __name__=='__main__': unittest.main()
