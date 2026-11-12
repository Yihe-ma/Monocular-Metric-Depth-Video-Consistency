"""Checks for geometry, PFM byte order, masks and the real signed stereo convention."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stereo.core import (MatcherConfig, compute_stereo, disparity_to_depth,
                         left_right_consistency, read_pfm, write_pfm)
from stereo.metrics import boundary_metrics, evaluate


class StereoTests(unittest.TestCase):
    def setUp(self):
        self.cal = {"cam0": np.array([[100., 0, 30], [0, 100., 20], [0, 0, 1]]),
                    "baseline": 200., "doffs": 2., "ndisp": 32}

    def test_depth_units_offset_and_invalid(self):
        d = np.array([[8., 0., -2., np.inf, np.nan]], np.float32)
        z = disparity_to_depth(d, self.cal)
        np.testing.assert_allclose(z[0, :2], [2., 10.])
        self.assertTrue(np.isnan(z[0, 2:]).all())
        masked = disparity_to_depth(d, self.cal, np.zeros(d.shape, bool))
        self.assertTrue(np.isnan(masked).all())

    def test_pfm_orientation_and_big_endian(self):
        d = np.array([[1.25, 2.5], [3.75, np.inf]], np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.pfm"
            write_pfm(path, d)
            np.testing.assert_equal(read_pfm(path), d)
            path.write_bytes(b"Pf\n# comment\n2 2\n1.0\n" + np.flipud(d).astype(">f4").tobytes())
            np.testing.assert_equal(read_pfm(path), d)
            # Middlebury Q GT uses e.g. -0.003922; stored raster is already pixel disparity.
            path.write_bytes(b"Pf\n2 2\n-0.003922\n" + np.flipud(d).astype("<f4").tobytes())
            np.testing.assert_equal(read_pfm(path), d)

    def test_signed_lr_and_out_of_bounds(self):
        dl = np.full((2, 8), 2., np.float32)
        dr = np.full((2, 8), -2., np.float32)
        valid = np.ones(dl.shape, bool)
        keep, error, comparable = left_right_consistency(dl, dr, valid, valid, .1)
        self.assertFalse(keep[:, :2].any())
        self.assertTrue(keep[:, 2:].all())
        dr[:, 1] = 0
        keep, _, _ = left_right_consistency(dl, dr, valid, valid, .1)
        self.assertFalse(keep[:, 3].any())

    def test_invalid_predictions_count_as_failures(self):
        gt = np.array([[5., 10.]], np.float32)
        z = disparity_to_depth(gt, self.cal)
        valid = np.array([[True, False]])
        row = evaluate(gt, z, gt, z, np.ones(gt.shape, bool), valid)
        self.assertEqual(row["coverage"], .5)
        self.assertEqual(row["bad2_valid"], 0.)
        self.assertEqual(row["bad2_including_invalid"], .5)
        self.assertEqual(row["delta1"], 1.)

    def test_missing_boundaries_hurt_recall(self):
        z = np.ones((20, 20), np.float32)
        z[:, 10:] = 2
        valid = np.ones(z.shape, bool)
        good = boundary_metrics(z, z, valid, valid)
        self.assertEqual(good["edge_f1"], 1.)
        valid[:, 8:12] = False
        missing = boundary_metrics(z, z, np.ones(z.shape, bool), valid)
        self.assertEqual(missing["edge_recall"], 0.)

    def test_real_matchers_recover_known_shift(self):
        rng = np.random.default_rng(1)
        left = rng.integers(0, 256, (100, 240), dtype=np.uint8)
        right = rng.integers(0, 256, left.shape, dtype=np.uint8)
        right[:, :-8] = left[:, 8:]
        config = MatcherConfig(speckle_window=0)
        for method in ("bm", "sgbm"):
            with self.subTest(method=method):
                result = compute_stereo(left, right, self.cal, method, config)
                crop = np.zeros(left.shape, bool)
                crop[15:-15, 45:-45] = True
                self.assertGreater(np.mean(result["lr_valid"][crop]), .9)
                np.testing.assert_allclose(np.median(result["disparity"][crop]), 8, atol=.2)
                np.testing.assert_allclose(np.median(result["right_disparity"][crop]), -8, atol=.2)


if __name__ == "__main__":
    unittest.main()
