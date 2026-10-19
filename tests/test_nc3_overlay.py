import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from plot_nc3_target_overlay import render


class OverlayTests(unittest.TestCase):
    def test_overlay_preserves_distinct_counts_and_rejects_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for target,n,k in (('a',12,3),('b',8,2)):
                rows=[dict(group=g,context=c,condition=condition,layer=layer,n_samples=n,
                           n_classes=k,simcos_mean=.1*layer,nc3_dual_error=1-.1*layer)
                      for g in ('F_N','C') for c in ('s_minus','s_plus','s_null')
                      for condition in ('real','shuffled') for layer in (1,2,3)]
                with (root/f'nc_{target}.csv').open('w') as stream:
                    writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
            report=render(root,root/'plots')
            self.assertEqual(report['coverage']['a']['F_N'],dict(n=12,k=3))
            self.assertEqual(report['coverage']['b']['F_N'],dict(n=8,k=2))
            self.assertTrue((root/'plots/nc3_targets.png').stat().st_size>1000)
            self.assertTrue((root/'plots/nc3_target_changes.png').stat().st_size>1000)
            with self.assertRaises(ValueError): render(root,root/'plots')
