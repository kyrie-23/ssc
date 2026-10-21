import sys
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_suppression_geometry import nearest_metrics,geometry_values,bootstrap_cosine_changes


class GeometryTests(unittest.TestCase):
    def test_complete_diagnostics_from_cached_artifacts(self):
        from test_suppression_prototypes import PrototypeTests
        from plot_suppression_prototypes import analyze
        from diagnose_suppression_geometry import main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);PrototypeTests().make_run(root)
            analyze(root,root/'suppression',root/'means',root/'prototypes',2,np.array([1,0,0,0,0]))
            argv=['diagnostics','--run_dir',str(root),'--suppression_dir',str(root/'suppression'),
                  '--means_dir',str(root/'means'),'--prototype_dir',str(root/'prototypes'),
                  '--out_dir',str(root/'diagnostics'),'--bootstrap','20']
            with patch.object(sys,'argv',argv):main()
            self.assertTrue((root/'diagnostics/geometry_diagnostics.png').exists())
            self.assertTrue((root/'diagnostics/prototype_uncertainty.png').exists())
            self.assertTrue((root/'diagnostics/prototype_bootstrap.csv').exists())

    def test_cosine_can_hide_radial_displacement(self):
        base=np.array([[1.,2.,3.]])
        refs=np.array([[[0.,1.,2.]],[[2.,3.,4.]]])
        values=geometry_values(3*base,base,np.zeros_like(base),base,refs,np.array([1.,0.,0.]))
        self.assertAlmostEqual(values['cosine_to_baseline'][0],1)
        self.assertGreater(values['displacement_over_class_rms'][0],1)
        self.assertGreater(values['distance_over_class_rms'][0],1)

    def test_nearest_class_rank_and_decision(self):
        pred,rank=nearest_metrics(np.array([[0.,0.],[9.,0.]]),np.array([[0.,0.],[10.,0.],[5.,0.]]),0)
        np.testing.assert_array_equal(pred,[0,1]);np.testing.assert_array_equal(rank,[1,3])

    def test_paired_bootstrap_zero_identity_and_D_perpendicular_invariance(self):
        rng=np.random.default_rng(2);base=rng.normal(size=(4,3));edit=base.copy();edit[:,0]+=2
        refs=rng.normal(size=(6,4,3));center=np.zeros_like(base)
        labels,draws=bootstrap_cosine_changes(dict(baseline=base,identity=base.copy(),edited=edit),center,
                                            refs,np.array([1.,0.,0.]),20,42)
        self.assertEqual(draws['full'].shape,(3,20,4))
        np.testing.assert_array_equal(draws['full'][1],0)
        np.testing.assert_allclose(draws['perp'][2],0,atol=1e-12)
        _,repeat=bootstrap_cosine_changes(dict(baseline=base,identity=base.copy(),edited=edit),center,
                                          refs,np.array([1.,0.,0.]),20,42)
        np.testing.assert_array_equal(draws['full'],repeat['full'])


if __name__=='__main__':unittest.main()
