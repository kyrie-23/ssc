import sys
from pathlib import Path
import unittest
import json
import tempfile
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from probe_suppression_mediation import hybrid_vectors,evaluate_hybrid


class MediationTests(unittest.TestCase):
    def test_complete_eight_condition_mediation_run(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        from suppress_recollapse_example import evaluate
        from probe_suppression_mediation import main
        from compute_empirical_means import digest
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
        d=model.lm_head.weight[b].detach()-model.lm_head.weight[a].detach()
        base,base_result=evaluate(model,Tok(),inp,model.model.layers,[],d,0,a,b,2)
        supp,supp_result=evaluate(model,Tok(),inp,model.model.layers,[2],d,1,a,b,2)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'suppression').mkdir();(root/'example_000000/s_minus').mkdir(parents=True)
            record=dict(id='q',gold_a='Alpha',gold_b='Beta')
            (root/'responses.jsonl').write_text(json.dumps(record)+'\n')
            (root/'run.json').write_text(json.dumps(dict(status='COMPLETE',args={'model_name':'fake','torch_dtype':'float32'})))
            m=dict(id='q',status='COMPLETE',input_ids=[1,2,3],attention_mask=[1,1,1],max_new_tokens=2)
            (root/'example_000000/s_minus/manifest.json').write_text(json.dumps(m))
            (root/'suppression/status.json').write_text(json.dumps(dict(status='COMPLETE',example_id='q',
                hashes={'responses':digest(root/'responses.jsonl')})))
            base_result['condition']='baseline';supp_result.update(condition='D_lambda_1',strength=1,window=[2])
            (root/'suppression/results.jsonl').write_text(json.dumps(base_result)+'\n'+json.dumps(supp_result)+'\n')
            import numpy as np
            np.savez(root/'suppression/states.npz',baseline=base,D_lambda_1=supp)
            argv=['mediation','--run_dir',str(root),'--suppression_dir',str(root/'suppression'),
                  '--out_dir',str(root/'out'),'--device','cpu']
            with patch.object(sys,'argv',argv),patch('transformers.AutoTokenizer.from_pretrained',return_value=Tok()),\
                 patch('transformers.AutoModelForCausalLM.from_pretrained',return_value=model):main()
            report=json.loads((root/'out/summary.json').read_text())
            self.assertEqual(report['status'],'COMPLETE')
            results=[json.loads(line) for line in (root/'out/results.jsonl').read_text().splitlines()]
            self.assertEqual(len(results),8)
            self.assertEqual(sum(r['identity_control'] for r in results),2)

    def test_hybrid_coordinate_transfer(self):
        b=torch.tensor([1.,2.,3.]);s=torch.tensor([4.,5.,6.]);d=torch.tensor([1.,0.,0.])
        v=hybrid_vectors(b,s,d)
        torch.testing.assert_close(v['baseline_perp_suppressed_D'],torch.tensor([4.,2.,3.]))
        torch.testing.assert_close(v['suppressed_perp_baseline_D'],torch.tensor([1.,5.,6.]))

    def test_final_state_patch_preserves_recipient_cache_and_decode(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        torch.manual_seed(42)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,
            max_position_embeddings=64,eos_token_id=31,pad_token_id=31)).eval()
        inp=dict(input_ids=torch.tensor([[1,2,3]]),attention_mask=torch.ones(1,3,dtype=torch.long))
        class Tok:
            def decode(self,ids,**kwargs):return str(ids)
        with torch.inference_mode():
            out=model(**inp,output_hidden_states=True,use_cache=True)
            final=out.hidden_states[-1][0,-1].float()
        d=model.lm_head.weight[5].detach()-model.lm_head.weight[4].detach()
        base=evaluate_hybrid(model,Tok(),inp,[2],d,0,4,5,3)
        identity=evaluate_hybrid(model,Tok(),inp,[2],d,0,4,5,3,final)
        self.assertEqual(base['generated_token_ids'],identity['generated_token_ids'])
        self.assertAlmostEqual(base['margin_b_minus_a'],identity['margin_b_minus_a'])
        # Observe K/V before and after an arbitrary post-normalization patch.
        from causal_patch_example import patch_output
        with torch.inference_mode(),patch_output(model.model.norm,2,final+2):
            changed=model(**inp,use_cache=True)
        for layer in range(2):
            torch.testing.assert_close(out.past_key_values.layers[layer].keys,changed.past_key_values.layers[layer].keys)
            torch.testing.assert_close(out.past_key_values.layers[layer].values,changed.past_key_values.layers[layer].values)


if __name__=='__main__':unittest.main()
