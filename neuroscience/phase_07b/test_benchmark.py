from dataclasses import replace
from pathlib import Path
import os
import unittest

import numpy as np

from benchmark import (STANDARD, TVB_DEFAULT, ZERO, adaptive, compare_tvb,
                       fixed_grid, rhs, spectral_summary)


class ReferenceTests(unittest.TestCase):
    def test_analytic_synaptic_step(self):
        # With the sigmoid disabled, the excitatory filter has a known
        # critically damped response and the other two states stay at zero.
        p = replace(STANDARD, e0=0.)
        time = np.arange(101)/1000
        scale = p.A*p.drive/p.a
        expected_psp = scale*(1-(1+p.a*time)*np.exp(-p.a*time))
        expected_velocity = scale*p.a**2*time*np.exp(-p.a*time)
        states = adaptive(p, ZERO, time, 1e-11, 1e-12)
        np.testing.assert_allclose(states[:,1], expected_psp, atol=1e-10)
        np.testing.assert_allclose(states[:,4], expected_velocity, atol=1e-8)
        np.testing.assert_array_equal(states[:,[0,2,3,5]], 0)

    def test_nonzero_initial_condition(self):
        p = replace(STANDARD, e0=0., drive=0.)
        initial = np.array([0.,0.,1.,0.,0.,-20.])
        original = initial.copy()
        result = fixed_grid(lambda y: rhs(y,p), initial, .0005, 200, "rk4")
        t = np.arange(201)*.0005
        expected = (1+(p.b-20)*t)*np.exp(-p.b*t)
        np.testing.assert_allclose(result[:,2], expected, atol=1e-8)
        np.testing.assert_array_equal(result[0], original)
        np.testing.assert_array_equal(initial, original)

    def test_welch_known_peak_and_density(self):
        from benchmark import psd

        time = np.arange(5000)/250
        test_wave = 3*np.sin(2*np.pi*11.25*time)
        self.assertEqual(spectral_summary(test_wave, .004)["peak_hz"], 11.25)
        f, spectrum = psd(test_wave, .004)
        self.assertAlmostEqual(np.trapezoid(spectrum,f), 4.5, places=10)
        self.assertIsNone(spectral_summary(np.ones_like(time), .004)["peak_hz"])

    def test_pinned_tvb_derivatives_and_trajectory(self):
        for params in (STANDARD, TVB_DEFAULT):
            result = compare_tvb(params)
            self.assertLess(result["derivative_max_by_component_units"], 1e-9)
            self.assertLess(result["projected_max_mV"], 1e-9)

    def test_rk4_convergence_on_analytic_filter(self):
        p = replace(STANDARD, e0=0.)
        t = .028
        expected = p.A*p.drive/p.a*(1-(1+p.a*t)*np.exp(-p.a*t))
        errors = []
        for h in (.004, .002, .001):
            y = fixed_grid(lambda y: rhs(y,p), ZERO, h, round(t/h), "rk4")
            errors.append(abs(y[-1,1]-expected))
        self.assertGreater(errors[0]/errors[1], 12)
        self.assertGreater(errors[1]/errors[2], 12)

    @unittest.skipUnless(os.environ.get("PHASE07B_REPLAY"),"requires full separate replay")
    def test_replay(self):
        root = Path(__file__).parent/"results"
        replay = Path(os.environ["PHASE07B_REPLAY"])
        for name in ("summary.json","reference_timeseries.csv.gz","spectra.png"):
            self.assertEqual((root/name).read_bytes(), (replay/name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
