import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from capture_generation_states import generate_and_capture,main as capture_main


class TinyTokenizer:
    chat_template = 'test template'

    def apply_chat_template(self, messages, **kwargs):
        return 'USER ' + messages[0]['content'] + ' ASSISTANT'

    def __call__(self, text, **kwargs):
        ids = [1, 4, 5, 6] if text.startswith('USER ') else [4, 5]
        return dict(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1,len(ids),dtype=torch.long))

    def decode(self, ids, **kwargs):
        return ' '.join(map(str, ids))


class GenerationCaptureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=2, max_position_embeddings=64,
            bos_token_id=1, eos_token_id=None, pad_token_id=0)).eval()
        self.tokenizer = TinyTokenizer()

    def test_resume_preserves_completed_contexts_and_rejects_changed_prompts(self):
        import shutil
        self.tokenizer.pad_token_id=0
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);prompts=root/'prompts.jsonl';out=root/'run'
            record=dict(id='sample',gold_a='Alpha',gold_b='Beta',
                **{c:{'prompt':'test'} for c in ('s_minus','s_plus','s_null')})
            prompts.write_text(json.dumps(record)+'\n')
            argv=['capture','--prompts',str(prompts),'--out_dir',str(out),'--model_name','tiny',
                  '--device','cpu','--torch_dtype','float32','--max_new_tokens','3','--max_input_tokens','4']
            def invoke(extra):
                with patch.object(sys,'argv',argv+extra),\
                    patch('transformers.AutoTokenizer.from_pretrained',return_value=self.tokenizer),\
                    patch('transformers.AutoModelForCausalLM.from_pretrained',return_value=self.model):capture_main()
            with patch.object(sys,'argv',argv+['--max_input_tokens','3']),\
                    patch('transformers.AutoTokenizer.from_pretrained',return_value=self.tokenizer),\
                    patch('transformers.AutoModelForCausalLM.from_pretrained') as loader:
                with self.assertRaisesRegex(ValueError,'Preflight'):capture_main()
                loader.assert_not_called()
                self.assertFalse(out.exists())
            invoke([])
            original=(out/'example_000000/s_minus/prompt_readout.npz').read_bytes()
            shutil.rmtree(out/'example_000000/s_null')
            status=json.loads((out/'run.json').read_text());status.update(status='FAILED',completed_contexts=2)
            # Emulate the pre-resume script's metadata, which lacks the resume argument.
            status['args'].pop('resume');(out/'run.json').write_text(json.dumps(status))
            with patch('capture_generation_states.generate_and_capture',wraps=generate_and_capture) as generate:
                invoke(['--resume','--max_input_tokens','8'])
                self.assertEqual(generate.call_count,1)
            self.assertEqual(original,(out/'example_000000/s_minus/prompt_readout.npz').read_bytes())
            final=json.loads((out/'run.json').read_text())
            self.assertEqual(final['status'],'COMPLETE');self.assertEqual(final['completed_contexts'],3)
            self.assertEqual(len((out/'responses.jsonl').read_text().splitlines()),1)
            prompts.write_text(json.dumps(dict(record,gold_b='Changed'))+'\n')
            with self.assertRaisesRegex(ValueError,'Frozen prompts changed'):invoke(['--resume','--max_input_tokens','8'])

    def test_real_cached_generation_and_every_token_state(self):
        inputs = self.tokenizer('USER test ASSISTANT')
        with torch.inference_mode():
            baseline = self.model.generate(**inputs, max_new_tokens=3, do_sample=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'capture'
            result = generate_and_capture(self.model, self.tokenizer, 'test', root,
                                          max_new_tokens=3, example_id='sample', capture_mode='all_tokens')
            self.assertEqual(result['generated_token_ids'], baseline[0,4:].tolist())
            self.assertEqual([p['n_tokens'] for p in result['passes']], [4,1,1])
            sequence = baseline[0].tolist()
            for item in result['passes']:
                end = item['sequence_start'] + item['n_tokens']
                with torch.inference_mode():
                    reference = self.model(torch.tensor([sequence[:end]]), output_hidden_states=True)
                with np.load(root/item['file']) as saved:
                    self.assertEqual(saved['input_ids'][0].tolist(), sequence[item['sequence_start']:end])
                    for layer, h in enumerate(reference.hidden_states):
                        expected = h[:,item['sequence_start']:end].numpy()
                        np.testing.assert_allclose(saved[f'layer_{layer:03d}'], expected, atol=1e-6, rtol=1e-5)
            with np.load(root/'prompt_readout.npz') as saved, np.load(root/'forward_00000.npz') as prefill:
                np.testing.assert_array_equal(saved['H_s_minus'][0,-1], prefill['layer_002'][0,-1])
            self.assertEqual(json.loads((root/'manifest.json').read_text())['status'], 'COMPLETE')
            self.assertFalse(self.model._forward_hooks)
            self.assertFalse(self.model._forward_pre_hooks)

    def test_default_two_pass_saves_only_prompt_readout(self):
        inputs = self.tokenizer('USER test ASSISTANT')
        observed = []
        def observe(_module, _args, kwargs):
            observed.append((kwargs['input_ids'].clone(), kwargs['attention_mask'].clone(),
                             kwargs.get('output_hidden_states', False)))
        handle = self.model.register_forward_pre_hook(observe, with_kwargs=True)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)/'capture'
                result = generate_and_capture(self.model, self.tokenizer, 'test', root, max_new_tokens=3)
                self.assertEqual(len(observed), 4)  # three generation steps + one extraction
                self.assertFalse(observed[0][2])
                self.assertTrue(observed[-1][2])
                torch.testing.assert_close(observed[0][0], observed[-1][0])
                torch.testing.assert_close(observed[0][1], observed[-1][1])
                self.assertEqual(list(root.glob('forward_*.npz')), [])
                self.assertEqual(result['capture_mode'], 'readout')
                self.assertEqual(result['status'], 'COMPLETE')
                with torch.inference_mode():
                    expected = self.model(**inputs, output_hidden_states=True)
                with np.load(root/'prompt_readout.npz') as saved:
                    self.assertEqual(saved['H_s_minus'].shape, (1,3,16))
                    for layer, h in enumerate(expected.hidden_states):
                        np.testing.assert_allclose(saved['H_s_minus'][0,layer], h[0,-1].numpy())
        finally:
            handle.remove()

    def test_no_silent_truncation_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'capture'
            with self.assertRaises(ValueError):
                generate_and_capture(self.model, self.tokenizer, 'test', root, max_input_tokens=2)
            self.assertFalse(root.exists())
            root.mkdir()
            with self.assertRaises(ValueError):
                generate_and_capture(self.model, self.tokenizer, 'test', root)

    def test_failure_records_status_and_removes_hooks(self):
        self.model.train()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'capture'
            with patch('capture_generation_states.np.savez_compressed', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    generate_and_capture(self.model, self.tokenizer, 'test', root, max_new_tokens=2)
            self.assertEqual(json.loads((root/'manifest.json').read_text())['status'], 'FAILED')
            self.assertTrue(self.model.training)
            self.assertFalse(self.model._forward_hooks)
            self.assertFalse(self.model._forward_pre_hooks)


if __name__ == '__main__':
    unittest.main()
