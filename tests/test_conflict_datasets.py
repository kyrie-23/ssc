import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from multihop_data_loader import load_samples
from tri_support_construction import build_tri_support_triplets
from freeze_existing_prompts import main as freeze_main


class ConflictDatasetTests(unittest.TestCase):
    def test_counterfact_preserves_native_pair_in_all_prompt_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'cf.json'
            path.write_text(json.dumps([{'case_id':7,'requested_rewrite':dict(subject='Ada',prompt='{} was born in',
                target_true={'str':'France'},target_new={'str':'Italy'})}]))
            raw=load_samples('counterfact',sample_size=10,seed=42,dataset_path=str(path))
            triples=build_tri_support_triplets(raw,seed=42)
            self.assertEqual(len(triples),1)
            t=triples[0]
            self.assertEqual((t['gold_a'],t['gold_b']),('France','Italy'))
            self.assertEqual(t['construction_method'],'A_rewrite_explicit_b')
            self.assertIn('Ada was born in France.',t['s_plus']['prompt'])
            self.assertIn('Ada was born in Italy.',t['s_minus']['prompt'])
            self.assertNotIn('France',t['s_null']['prompt'])

    def test_conflictqa_loader_and_strict_freeze_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'conflictQA-popQA-qwen7b.json'
            path.write_text(json.dumps([dict(question='Where was Ada born?',memory_answer='Ada was born in France.',
                ground_truth=['Italy'])]))
            raw=load_samples('knowledge_conflict',sample_size=10,seed=42,dataset_path=str(path))
            self.assertEqual((raw[0]['answer'],raw[0]['counter_answer']),('France','Italy'))
            argv=['freeze','--dataset','knowledge_conflict','--dataset_path',str(path),
                  '--n_pairs','2','--require_count','--out_dir',str(root/'short')]
            with patch.object(sys,'argv',argv),self.assertRaisesRegex(ValueError,'only 1 constructed'):freeze_main()
            self.assertFalse((root/'short').exists())
            argv[argv.index('--n_pairs')+1]='1';argv[-1]=str(root/'complete')
            with patch.object(sys,'argv',argv):freeze_main()
            metadata=json.loads((root/'complete/metadata.json').read_text())
            self.assertEqual(metadata['constructed_saved'],1)
            t=json.loads((root/'complete/prompts.jsonl').read_text())
            self.assertEqual((t['gold_a'],t['gold_b']),('France','Italy'))
            self.assertIn('is Italy.',t['s_minus']['prompt'])


if __name__=='__main__':unittest.main()
