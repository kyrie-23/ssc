import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import find_recollapse_examples as scan


class RecollapseTests(unittest.TestCase):
    def test_peak_window_and_readout_disagreement(self):
        result=scan.assess([-1,2,1,-3],[-1,-1,-1,-2])
        self.assertTrue(result['recollapse'])
        self.assertFalse(result['div_recollapse'])
        self.assertEqual(result['peak_layer'],2)
        self.assertEqual(result['proposed_suppression_blocks'],[3,4])

    def test_no_uptake_final_positive_and_tiny_crossing(self):
        for values in ([-2,-1,-3],[-1,2,3],[-1,.01,-2]):
            self.assertFalse(scan.assess(values,values)['recollapse'])
        self.assertTrue(scan.assess([-1,.01,-2],[-1,.01,-2],0)['recollapse'])

    def test_norm_skips_already_normalized_final_state(self):
        h=np.array([[3.,4.],[9.,12.]])
        result=scan.normalized_states(h,torch.tensor([2.,3.]),1e-6)
        np.testing.assert_array_equal(result[-1].numpy(),h[-1])
        np.testing.assert_allclose(result[0].numpy(),h[0]/np.sqrt(12.5+1e-6)*[2,3],rtol=1e-6)
        np.testing.assert_array_equal(h,[[3,4],[9,12]])

    def test_end_to_end_cached_scan_without_model_forward(self):
        from types import SimpleNamespace
        class Tokenizer:
            def encode(self,text,**kw):
                if text=='PROMPT':return [9]
                if text.startswith('PROMPT'):return [9]+self.encode(text[6:])
                if text.startswith(' '):return [7]  # legacy ID must not pass v2 pilot checks
                return [0] if text.strip()=='Alpha' else [1]
            def decode(self,ids,**kw):return 'PROMPT'
        config=SimpleNamespace(model_type='qwen2',num_hidden_layers=3,hidden_size=2,rms_norm_eps=1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'readouts').mkdir(); (root/'checkpoint').mkdir()
            (root/'run.json').write_text(json.dumps(dict(status='COMPLETE',args={})))
            record=dict(id='x',gold_a='Alpha',gold_b='Beta',m_response='Alpha',p_response='Alpha',
                        m_token_ids=[0],p_token_ids=[0])
            (root/'responses.jsonl').write_text(json.dumps(record)+'\n')
            (root/'example_000000/s_minus').mkdir(parents=True)
            (root/'example_000000/s_minus/manifest.json').write_text(json.dumps(dict(id='x',input_ids=[9])))
            np.savez(root/'readouts/s_minus.npz',ids=np.array(['x']),
                     H_s_minus=np.array([[[0.,0.],[-1.,1.],[-2.,2.],[2.,-2.]]]))
            def weight(folder,key,tokens=None):
                return torch.ones(2) if key=='model.norm.weight' else torch.eye(2)
            argv=['scan','--run_dir',str(root),'--model_dir',str(root/'checkpoint'),'--out_dir',str(root/'out')]
            with patch.object(sys,'argv',argv),patch.object(scan,'resolve_checkpoint',return_value=root/'checkpoint'),\
                 patch('transformers.AutoConfig.from_pretrained',return_value=config),\
                 patch('transformers.AutoTokenizer.from_pretrained',return_value=Tokenizer()),\
                 patch.object(scan,'read_weight',side_effect=weight):
                scan.main()
            selected=json.loads((root/'out/selected.json').read_text())
            self.assertTrue(selected['pilot_eligible'])
            self.assertEqual(selected['id'],'x')
            self.assertEqual(selected['final_margin'],-4.)
            self.assertEqual(len((root/'out/trajectories.csv').read_text().splitlines()),4)
            self.assertTrue((root/'out/candidate_trajectories.png').is_file())


if __name__=='__main__': unittest.main()
