from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from plot_layer_diagnostics import context_contrasts, layer_changes


class LayerDiagnosticsTests(unittest.TestCase):
    def test_change_is_assigned_to_destination_layer(self):
        values=np.array([[0.,.1,.2,.7,.8]])
        delta=layer_changes(values)
        self.assertTrue(np.isnan(delta[0,:2]).all())
        np.testing.assert_allclose(delta[0,2:],[.1,.5,.1])
        self.assertEqual(np.nanargmax(delta[0]),3)

    def test_shared_cross_context_trend_cancels(self):
        scores=np.zeros((2,3,3,5))
        for context in range(3):
            scores[:,context,2]=[0.,-.1,-.2,-.6,-.7]
        contrasts=context_contrasts(scores)
        np.testing.assert_array_equal(contrasts,0)
        scores[:,0,2,3:]-=.2
        contrasts=context_contrasts(scores)
        np.testing.assert_allclose(contrasts[:,:,3:],-.2)
        np.testing.assert_allclose(layer_changes(contrasts)[:,:,3],-.2)
        np.testing.assert_allclose(layer_changes(contrasts)[:,:,4],0,atol=1e-12)


if __name__=='__main__': unittest.main()
