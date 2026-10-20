import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from answer_tokenization import answer_tokens, divergent_pair, require_current_convention
from audit_answer_tokenization import audit_record, boundary_check


class Tokenizer:
    def encode(self,text,**kwargs):
        return {'Alpha':[1,3],'Beta':[2,4],' Alpha':[5,3],' Beta':[6,4],
                'P':[9],'PAlpha':[9,1,3],'PBeta':[9,2,4]}[text]
    def decode(self,tokens,**kwargs):return 'P'


class TokenizationTests(unittest.TestCase):
    def test_no_invented_space_and_actual_token_audit(self):
        tok=Tokenizer()
        self.assertEqual(answer_tokens(tok,' Alpha '),[1,3])
        row=audit_record(tok,dict(id='x',gold_a='Alpha',gold_b='Beta',
                         m_response='Alpha',m_token_ids=[1,3,99],p_response='Alpha',p_token_ids=[1,3,99]))
        self.assertEqual(row['old_divergence'],(0,5,6))
        self.assertEqual(row['divergence'],(0,1,2))
        self.assertTrue(all(c['new_first_matches'] and not c['old_first_matches'] for c in row['exact_answer_checks']))
        self.assertEqual(boundary_check(tok,[9],'Beta'),'verified')

    def test_do_not_infer_answer_tokens_from_substring_match(self):
        row=audit_record(Tokenizer(),dict(id='x',gold_a='Alpha',gold_b='Beta',
                         m_response='Not Alpha',m_token_ids=[7,1,3]))
        self.assertEqual(row['exact_answer_checks'],[])

    def test_legacy_artifacts_rejected_and_prefixes_not_given_eos(self):
        with self.assertRaises(ValueError):require_current_convention({'token_convention':'Leading space'})
        self.assertEqual(divergent_pair([1],[1,2]),(-1,-1,-1))

    def test_boundary_retokenization_reported(self):
        class Merged(Tokenizer):
            def encode(self,text,**kwargs):
                return [8] if text=='PAlpha' else super().encode(text,**kwargs)
        self.assertEqual(boundary_check(Merged(),[9],'Alpha'),'prompt_boundary_retokenized')


if __name__=='__main__':unittest.main()
