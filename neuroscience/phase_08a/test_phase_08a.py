"""Independent reference, artifact and replay tests."""
from pathlib import Path
import hashlib
import json
import os
import unittest

import numpy as np

from analyze import metrics
from network import asset, controls

HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results"


class Verification(unittest.TestCase):
    def test_pinned_asset_and_region_order(self):
        w,l,labels,xyz = asset()
        self.assertEqual(w.shape,l.shape)
        self.assertEqual(xyz.shape,(76,3))
        self.assertEqual(labels[0],"rA1")
        self.assertEqual(len(set(labels)),76)
        self.assertAlmostEqual(l[0,1],20.330072)
        self.assertEqual(w[0,0],2)

    def test_phase07b_isolated_and_two_node(self):
        result=controls()
        self.assertTrue(result["disabled_agreement"])
        self.assertEqual(result["first_receiver_sample_ms"],6)
        self.assertEqual(result["actual_delay_steps"],5)
        self.assertEqual(result["sender_delta_on_receiver_perturbation"],0)

    def test_synthetic_spectra_fc_and_phase_order(self):
        t=np.arange(4,24001,4)
        wave=3*np.sin(2*np.pi*10*t/1000)
        d=metrics(t,np.stack([wave,wave,-wave,-wave],axis=1))
        np.testing.assert_array_equal(d["peaks"],[10,10,10,10])
        self.assertAlmostEqual(np.trapezoid(d["psd"][:,0],d["f"]),4.5)
        self.assertAlmostEqual(d["fc"][0,1],1)
        self.assertAlmostEqual(d["fc"][0,2],-1)
        self.assertLess(d["synchrony_mean"],1e-12)

    def test_output_grid_and_observable(self):
        summary=json.loads((RESULTS/"summary.json").read_text())
        with np.load(RESULTS/"regional_summary.npz",allow_pickle=False) as f:
            np.testing.assert_array_equal(f["labels"],asset()[2])
            for case in summary["cases"]:
                for row in summary["cases"][case]["runs"].values():
                    self.assertEqual(row["state_shape"],[6000,6,76])
                    self.assertEqual(row["actual_sample_interval_ms"],4)
                    self.assertEqual(row["first_sample_ms"],4)
                    self.assertEqual(row["last_sample_ms"],24000)
                y=f[f"{case}_states"]
                self.assertEqual(y.shape,(20,6,76))
                np.testing.assert_array_equal(f[f"{case}_output_mV"],y[:,1]-y[:,2])
                np.testing.assert_array_equal(f[f"{case}_time_ms"],np.arange(20000,20080,4))

    @unittest.skipUnless(os.environ.get("PHASE08A_REPLAY"),"requires separate replay")
    def test_complete_replay(self):
        replay=Path(os.environ["PHASE08A_REPLAY"])
        full=Path(os.environ["PHASE08A_REPLAY_FULL"])
        for name in ("summary.json","regional_summary.npz","input_matrices.png",
                     "regional_dynamics.png","step_sensitivity.png"):
            self.assertEqual((RESULTS/name).read_bytes(),(replay/name).read_bytes(),name)
        summary=json.loads((RESULTS/"summary.json").read_text())
        for case,item in summary["cases"].items():
            for dt,row in item["runs"].items():
                with (full/f"{case}_dt{float(dt):g}.npz").open("rb") as stream:
                    self.assertEqual(hashlib.file_digest(stream,"sha256").hexdigest(),
                                     row["full_output_sha256"])


if __name__ == "__main__":
    unittest.main()
