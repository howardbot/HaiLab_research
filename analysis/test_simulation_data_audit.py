import unittest

import numpy as np

from simulation_data_audit import first_spike_summary


class SimulationAuditChecks(unittest.TestCase):
    def test_latency_keeps_no_spike_trials_and_excludes_uncovered_windows(self):
        session = {
            "ev": {111: np.zeros(4), 118: np.full(4, .5),
                   112: np.array([1., 1., 1., .6])},
            "spikes": [[np.array([.54, -.1, .51])], [np.array([])],
                       [np.array([.7])], [np.array([.55])]],
        }
        row = first_spike_summary(session, 0, .2)
        self.assertEqual(row["first_spike_0_200ms_n_covered_trials"], 3)
        self.assertEqual(row["first_spike_0_200ms_n_spike_trials"], 1)
        self.assertEqual(row["first_spike_0_200ms_n_no_spike_trials"], 2)
        self.assertAlmostEqual(row["prob_no_spike_0_200ms"], 2 / 3)
        self.assertAlmostEqual(row["first_spike_0_200ms_conditional_latency_ms_median"], 10.)


if __name__ == "__main__":
    unittest.main()
