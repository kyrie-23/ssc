import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from combine_prompt_readouts import combine


class CombineTests(unittest.TestCase):
    def test_combines_aligned_contexts_without_class_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'run.json').write_text(json.dumps(dict(status='COMPLETE',args={'contexts':['s_minus','s_plus']})))
            for i,sid in enumerate(('z','a')):
                for context in ('s_minus','s_plus'):
                    folder=root/f'example_{i:06d}'/context
                    folder.mkdir(parents=True)
                    (folder/'manifest.json').write_text(json.dumps(dict(status='COMPLETE',id=sid,context=context)))
                    np.savez(folder/'prompt_readout.npz',ids=np.array([sid]),**{'H_'+context:np.full((1,3,4),i,dtype=float)})
            report=combine(root,root/'readouts')
            self.assertEqual(report['s_minus']['n'],2)
            with np.load(root/'readouts/s_minus.npz') as cache:
                self.assertEqual(cache['ids'].tolist(),['z','a'])
                self.assertEqual(cache['H_s_minus'].shape,(2,3,4))

    def test_incomplete_run_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'run.json').write_text(json.dumps(dict(status='FAILED')))
            with self.assertRaises(ValueError):
                combine(root,root/'readouts')


if __name__=='__main__':
    unittest.main()
