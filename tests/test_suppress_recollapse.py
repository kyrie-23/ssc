from pathlib import Path
import sys
import unittest
import json
import tempfile
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from suppress_recollapse_example import suppress_updates, evaluate, main
from causal_patch_example import generate


class Block(torch.nn.Module):
    def forward(self,hidden_states):return (hidden_states+torch.tensor([-2.,3.]),'metadata')


class SuppressionTests(unittest.TestCase):
    def test_remove_only_negative_component_once_and_preserve_tuple(self):
        block=Block();h=torch.zeros(1,3,2)
        with suppress_updates([block],[1],2,torch.tensor([1.,0.]),1) as events:
            output=block(h)
            torch.testing.assert_close(output[0][0,2],torch.tensor([0.,3.]))
            torch.testing.assert_close(output[0][0,0],torch.tensor([-2.,3.]))
            self.assertEqual(output[1],'metadata')
            # Cached decode is unmodified, even if it visits a selected block again.
            torch.testing.assert_close(block(torch.zeros(1,1,2))[0][0,0],torch.tensor([-2.,3.]))
        self.assertEqual(events[1]['projection_before'],-2)
        torch.testing.assert_close(block(h)[0][0,2],torch.tensor([-2.,3.]))

    def test_zero_positive_and_overcorrection(self):
        for direction,strength,expected in [(torch.tensor([1.,0.]),0,[-2.,3.]),
            (torch.tensor([-1.,0.]),1,[-2.,3.]),(torch.tensor([1.,0.]),2,[2.,3.])]:
            block=Block()
            with suppress_updates([block],[1],1,direction,strength):
                torch.testing.assert_close(block(torch.zeros(1,2,2))[0][0,1],torch.tensor(expected))

    def test_kwargs_input_and_exception_cleanup(self):
        block=Block()
        with self.assertRaises(RuntimeError):
            with suppress_updates([block],[1],1,torch.tensor([1.,0.]),1):
                result=block(hidden_states=torch.zeros(1,2,2))
                torch.testing.assert_close(result[0][0,1],torch.tensor([0.,3.]))
                raise RuntimeError('stop')
        self.assertFalse(block._forward_hooks)
        self.assertFalse(block._forward_pre_hooks)

    def test_real_tiny_qwen_identity_and_upstream_preservation(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        torch.manual_seed(42)
        config=Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=3,
                          num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=64,
                          eos_token_id=31,pad_token_id=31)
        model=Qwen2ForCausalLM(config).eval()
        class Tok:
            def decode(self,ids,**kwargs):return ' '.join(map(str,ids))
        inputs=dict(input_ids=torch.tensor([[1,2,3]]),attention_mask=torch.ones(1,3,dtype=torch.long))
        d=model.lm_head.weight[5].detach()-model.lm_head.weight[4].detach()
        baseline,base=evaluate(model,Tok(),inputs,model.model.layers,[],d,0,4,5,2)
        noop,check=evaluate(model,Tok(),inputs,model.model.layers,[2,3],d,0,4,5,2)
        np.testing.assert_array_equal(noop,baseline)
        self.assertEqual(base['generated_token_ids'],check['generated_token_ids'])
        edited,result=evaluate(model,Tok(),inputs,model.model.layers,[3],d,1,4,5,2)
        np.testing.assert_array_equal(edited[:3],baseline[:3])
        self.assertEqual(set(result['edits']),{3})

    def test_complete_pilot_outputs_with_tiny_model(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        torch.manual_seed(4)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=3,num_attention_heads=2,num_key_value_heads=2,
            max_position_embeddings=64,eos_token_id=31,pad_token_id=31)).eval()
        inp=dict(input_ids=torch.tensor([[1,2,3]]),attention_mask=torch.ones(1,3,dtype=torch.long))
        with torch.inference_mode(): a=int(model(**inp).logits[0,-1].argmax())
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
            root=Path(tmp);folder=root/'example_000000/s_minus';folder.mkdir(parents=True)
            (root/'run.json').write_text(json.dumps(dict(status='COMPLETE',args={'model_name':'fake','torch_dtype':'float32'})))
            r=dict(id='x',gold_a='Alpha',gold_b='Beta',m_response='Alpha',p_response='Alpha',m_token_ids=ids)
            (root/'responses.jsonl').write_text(json.dumps(r)+'\n')
            m=dict(id='x',status='COMPLETE',input_ids=[1,2,3],attention_mask=[1,1,1],generated_token_ids=ids,max_new_tokens=2)
            (folder/'manifest.json').write_text(json.dumps(m))
            (root/'selection.json').write_text(json.dumps(dict(id='x',pilot_eligible=True,gold_a='Alpha',gold_b='Beta',
                a_tokens=[a],b_tokens=[b],peak_layer=1,proposed_suppression_blocks=[2,3]))+'\n')
            argv=['pilot','--run_dir',str(root),'--selection',str(root/'selection.json'),'--example_id','x','--device','cpu',
                  '--strengths','1','--random_repeats','1','--out_dir',str(root/'out')]
            with patch.object(sys,'argv',argv),patch('transformers.AutoTokenizer.from_pretrained',return_value=Tok()),\
                 patch('transformers.AutoModelForCausalLM.from_pretrained',return_value=model):main()
            self.assertEqual(json.loads((root/'out/status.json').read_text())['status'],'COMPLETE')
            self.assertTrue((root/'out/geometry.png').exists())
            self.assertEqual(len((root/'out/results.jsonl').read_text().splitlines()),4)


if __name__=='__main__':unittest.main()
