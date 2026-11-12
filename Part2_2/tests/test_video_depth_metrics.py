import unittest

import numpy as np

from video_depth.run import flow_error, normalized, positive_frame_medians


class VideoDepthMetricsTest(unittest.TestCase):
    def test_positive_median_excludes_zero_background(self):
        maps = np.array([[[0, 0, 2, 4]], [[0, 0, 4, 8]]], dtype=np.float32)
        norm, scale = normalized(maps)
        self.assertEqual(scale, 4.0)
        np.testing.assert_allclose(positive_frame_medians(norm), [0.75, 1.5])

    def test_static_identical_maps_have_zero_flow_error(self):
        frames = np.full((2, 32, 32, 3), 128, dtype=np.uint8)
        vda = np.ones((2, 32, 32), dtype=np.float32)
        da2 = np.ones((2, 32, 32), dtype=np.float32) * 2
        ve, de, coverage = flow_error(frames, vda, da2)
        self.assertAlmostEqual(ve[0], 0.0)
        self.assertAlmostEqual(de[0], 0.0)
        self.assertGreater(coverage[0], 0.8)


if __name__ == "__main__":
    unittest.main()
