import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import audit_cleaning as module


class CleaningTests(unittest.TestCase):
    def record(self, response='Paris', sid='x'):
        return dict(id=sid, gold_a='Paris', gold_b='Rome', m_response=response)

    def test_flags_do_not_change_labels_or_drop_default_cohort(self):
        rec = self.record('Not Paris.\nRome is also mentioned.')
        result = module.audit_record(rec)
        self.assertEqual(result['labels']['group_soft'], 'O')
        self.assertIn('legacy_first_line_changes_match', result['review_flags'])
        self.assertIn('possible_negated_answer_mention', result['review_flags'])
        rec = self.record('The answer is Paris.')
        self.assertTrue(module.audit_record(rec)['eligible']['soft'])
        self.assertFalse(module.audit_record(rec, exclude_review=True)['eligible']['soft'])
        self.assertEqual(rec['m_response'], 'The answer is Paris.')

    def test_inside_word_match_is_visible_but_not_silently_reclassified(self):
        rec = dict(id='x', gold_a='York', gold_b='Rome', m_response='Yorkshire')
        result = module.audit_record(rec)
        self.assertEqual(result['labels']['group_soft'], 'C')
        self.assertIn('a_inside_word_match', result['review_flags'])

    def test_no_automatic_null_or_splus_gate(self):
        rec = dict(self.record('Rome'), p_response='unknown', s0_response='Paris')
        result = module.audit_record(rec)
        self.assertTrue(result['eligible']['soft'])
        self.assertFalse(result['legacy_gate_pass']['soft'])
        self.assertFalse(module.audit_record(rec, require_splus=True)['eligible']['soft'])

    def test_missing_metadata_unknown_and_construction_flags_optional(self):
        rec = self.record()
        self.assertEqual(module.audit_record(rec)['construction_validation'], 'unknown')
        prompt = dict(id='x', gold_a='Paris', gold_b='Rome', construction_method='B_swap', validation={'all_pass':0})
        result = module.audit_record(rec, prompts={'x':prompt})
        self.assertTrue(result['eligible']['soft'])
        self.assertIn('legacy_chain_swap', result['review_flags'])
        self.assertFalse(module.audit_record(rec, prompts={'x':prompt}, require_validation=True)['eligible']['soft'])
        prompt['gold_b'] = 'Berlin'
        self.assertIn('prompt_answer_identity_mismatch', module.audit_record(rec, prompts={'x':prompt})['technical_reasons'])

    def test_malformed_records_retained_and_explained(self):
        rec = dict(id='broken', gold_a='Paris')
        result = module.audit_record(rec)
        self.assertFalse(result['eligible']['soft'])
        self.assertIn('missing_or_nonstring_answer_fields', result['technical_reasons'])

    def test_optional_state_validity_by_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'states.npz'
            h = np.ones((3,2,2)); h[2,0,0] = np.nan
            np.savez(path, ids=np.array(['x','y','z']), H_s_minus=h, ok_s_minus=np.array([True,False,True]))
            states = module.state_index(path,'s_minus')
            self.assertEqual(states, {'x':'valid','y':'capture_failed','z':'nonfinite_state'})
            self.assertFalse(module.audit_record(self.record(sid='absent'),states=states)['eligible']['soft'])

    def test_cli_preserves_all_records_and_funnel_reconciles(self):
        records = [self.record(), self.record('Rome','y'), self.record('Paris or Rome','z'), self.record('','empty')]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'answers.jsonl'
            text = '\n'.join(map(json.dumps, records))
            source.write_text(text)
            cmd = [sys.executable,str(ROOT/'scripts'/'audit_cleaning.py'),'--answers',str(source),'--out_dir',str(root/'out')]
            subprocess.run(cmd,check=True,capture_output=True)
            self.assertEqual(source.read_text(),text)
            audited = [json.loads(line) for line in (root/'out'/'audited.jsonl').read_text().splitlines()]
            self.assertEqual(len(audited),4)
            for before, after in zip(records,audited):
                self.assertEqual(before,{k:v for k,v in after.items() if k != 'cleaning'})
            report = json.loads((root/'out'/'summary.json').read_text())['per_rule']['soft']
            self.assertEqual(report['funnel'],dict(input=4,technically_valid=3,after_optional_filters=3,clean_behavior=2))
            self.assertEqual(sum(report['first_exclusion_reason'].values())+report['funnel']['clean_behavior'],4)
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)


if __name__ == '__main__':
    unittest.main()
