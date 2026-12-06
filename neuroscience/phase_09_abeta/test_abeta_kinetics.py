"""Fast tests for the Aβ kinetic component; these do not require TVB."""
import unittest

import numpy as np

from abeta_kinetics import rate_terms, rhs, simulate_region


class AbetaKineticsTests(unittest.TestCase):
    def test_literature_reference_primary_nucleation_constant(self):
        from abeta_kinetics import AB
        self.assertAlmostEqual(AB['k_n_M_minus_1_s_minus_1'], 3e-4)
    def test_mass_balance_is_source_minus_monomer_clearance(self):
        state = np.array([3.0e-6, 1.0e-7, 2.0e-10, 3.0e-10])
        rates = rate_terms(state, 0.4, 10.0)
        derivative = rhs(0.0, state, 0.4, 10.0)
        self.assertAlmostEqual(
            derivative[0] + derivative[1],
            rates["monomer_source"] - rates["monomer_clearance"],
            places=20,
        )

    def test_secondary_nucleation_off_means_no_secondary_born_fibrils(self):
        _, y = simulate_region(0.5, 0.0, duration_hours=1.0, sample_interval_hours=0.05)
        self.assertTrue(np.all(y[:, 3] == 0.0))
        self.assertGreater(y[-1, 1], y[0, 1])
        self.assertTrue(np.all(y >= 0.0))

    def test_secondary_nucleation_increases_secondary_born_fibrils(self):
        _, off = simulate_region(0.5, 0.0, duration_hours=2.0, sample_interval_hours=0.1)
        _, on = simulate_region(0.5, 10.0, duration_hours=2.0, sample_interval_hours=0.1)
        self.assertGreater(on[-1, 3], off[-1, 3])
        self.assertGreater(on[-1, 1], off[-1, 1])
        self.assertTrue(np.all(np.isfinite(on)))

    def test_activity_increases_monomer_supply(self):
        state = np.array([4.0e-6, 0.0, 0.0, 0.0])
        low = rate_terms(state, 0.0, 1.0)["monomer_source"]
        high = rate_terms(state, 1.0, 1.0)["monomer_source"]
        self.assertGreater(high, low)
        self.assertAlmostEqual(high / low, 1.5)

    def test_invalid_activity_rejected(self):
        with self.assertRaises(ValueError):
            simulate_region(1.5, 1.0, duration_hours=1.0)


if __name__ == "__main__":
    unittest.main()
