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
from capture_generation_states import generate_and_capture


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
