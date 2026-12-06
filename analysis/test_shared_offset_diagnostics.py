import unittest
import numpy as np
from shared_offset_diagnostics import (bin_counts, cv_energy, exact_corr_p, gain_share, marginals,
                                       matched_partitions, permute_blocks, remove_block_means)


def synthetic_cells(rng, offset=0., gain=0., noise=0.):
    """conditions x blocks x units x bins: condition responses scaled by a block gain,
    plus a flat block offset and cell noise. With gain=0 every block has identical
    condition responses."""
    n_cond, n_block, n_unit, n_bin = 96, 8, 6, 20
    shape = np.sin(np.linspace(0, np.pi, n_bin))[None, None, None, :] * rng.normal(size=(1, 1, n_unit, 1))
    response = shape + rng.normal(size=(n_cond, 1, n_unit, n_bin))
    scale = 1 + gain * rng.normal(size=(1, n_block, n_unit, 1))
    cells = scale * response + offset * rng.normal(size=(1, n_block, n_unit, 1))
    return cells + noise * rng.normal(size=cells.shape)


class SharedOffsetChecks(unittest.TestCase):
    def test_half_open_bins_around_event(self):
        counts = bin_counts([-.5, -.0001, 0., .4999, .5])
        self.assertEqual(counts.sum(), 4)
        self.assertEqual(counts[0], 1)
        self.assertEqual(counts[9], 1)
        self.assertEqual(counts[10], 1)
        self.assertEqual(counts[19], 1)

    def test_matched_halves_split_conditions_equally(self):
        masks = matched_partitions(np.random.default_rng(1), 96, 50)
        np.testing.assert_array_equal(masks.sum(1), 48)
        self.assertGreater(len({tuple(m) for m in masks}), 45)

    def test_condition_effects_cancel_and_pure_offset_has_no_shape(self):
        rng = np.random.default_rng(2)
        cells = synthetic_cells(rng, offset=1.)
        masks = matched_partitions(rng, 96, 20)
        block, inter = cv_energy(cells, masks)
        raw_block, raw_inter = [np.sum(m ** 2) for m in marginals(cells.mean(0))]
        self.assertAlmostEqual(block, raw_block, places=10)
        self.assertAlmostEqual(inter, 0., places=10)
        self.assertAlmostEqual(raw_inter, 0., places=10)

    def test_gain_change_is_shape_and_fitted_by_gain(self):
        rng = np.random.default_rng(3)
        cells = synthetic_cells(rng, gain=1.)
        block, inter = cv_energy(cells, matched_partitions(rng, 96, 20))
        self.assertGreater(inter, 0.)
        self.assertAlmostEqual(gain_share(cells), 1., places=10)

    def test_cross_validated_energy_removes_noise_bias(self):
        # Pure noise: raw energies are positive, cross-validated energies average to ~0.
        rng = np.random.default_rng(4)
        cv, raw = [], []
        for _ in range(200):
            cells = synthetic_cells(rng, noise=1.)
            cv.append(cv_energy(cells, matched_partitions(rng, 96, 10)))
            raw.append([np.sum(m ** 2) for m in marginals(cells.mean(0))])
        cv, raw = np.mean(cv, 0), np.mean(raw, 0)
        self.assertTrue(np.all(raw > 0))
        self.assertTrue(np.all(np.abs(cv) < .05 * raw))

    def test_block_permutation_keeps_condition_cells(self):
        rng = np.random.default_rng(5)
        cells = synthetic_cells(rng, offset=1.)
        shuffled = permute_blocks(cells, rng)
        for c in range(len(cells)):
            np.testing.assert_array_equal(np.sort(cells[c].ravel()), np.sort(shuffled[c].ravel()))

    def test_rank1_removal_equals_recenter_for_rank1_offsets(self):
        rng = np.random.default_rng(6)
        blocks = np.repeat(np.arange(8), 30)
        u = rng.normal(size=5)
        u /= np.linalg.norm(u)
        noise = rng.normal(size=(240, 5))
        noise -= np.array([noise[blocks == b].mean(0) for b in range(8)])[blocks]
        X = np.outer(rng.normal(size=8)[blocks], u) + noise
        np.testing.assert_allclose(remove_block_means(X, blocks, u), remove_block_means(X, blocks), atol=1e-12)
        v = rng.normal(size=5)
        v -= (v @ u) * u
        v /= np.linalg.norm(v)
        np.testing.assert_allclose(remove_block_means(X, blocks, v), X, atol=1e-12)

    def test_exact_permutation_p_for_perfect_order(self):
        x = np.arange(8.)
        r, p = exact_corr_p(x, 2 * x + 1)
        self.assertAlmostEqual(r, 1.)
        self.assertAlmostEqual(p, 2 / 40320)


if __name__ == '__main__':
    unittest.main()
