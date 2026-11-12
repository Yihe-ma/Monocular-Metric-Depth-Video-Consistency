"""Verify all 15 scenes and saved geometry/masks after a full baseline run."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from stereo.core import disparity_to_depth, read_calibration, read_pfm


def main():
    root = Path("outputs/baseline")
    scenes = sorted(Path("data/MiddEval3/trainingQ").glob("*/calib.txt"))
    assert len(scenes) == 15
    checked = 0
    for calibration in scenes:
        cal = read_calibration(calibration)
        gt = read_pfm(calibration.parent / "disp0GT.pfm")
        assert np.isfinite(gt).any()
        for method in ("bm", "sgbm"):
            folder = root / calibration.parent.name / method
            with np.load(folder / "arrays.npz") as result:
                assert result["disparity"].shape == gt.shape
                assert result["raw_valid"].dtype == bool
                assert not np.any(result["lr_valid"] & ~result["raw_valid"])
                assert not np.any(result["lr_valid"] & ~result["lr_comparable"])
                assert np.all(result["lr_error"][result["lr_valid"]] <= 1.)
                for stage in ("raw", "lr"):
                    expected = disparity_to_depth(result["disparity"], cal, result[f"{stage}_valid"])
                    np.testing.assert_allclose(result[f"depth_{stage}_m"], expected, equal_nan=True)
                    pfm = read_pfm(folder / f"disparity_{stage}.pfm")
                    valid = result[f"{stage}_valid"]
                    np.testing.assert_equal(pfm[valid], result["disparity"][valid])
                    assert np.isposinf(pfm[~valid]).all()
            for name in ("comparison.png", "cloud_m.ply", "invalid_raw.png", "lr_rejected.png"):
                assert (folder / name).stat().st_size > 0
            checked += 1
    for name, count in (("metrics_per_scene.csv", 120), ("metrics_common_support.csv", 120), ("timings.csv", 30)):
        with (root / name).open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == count, (name, len(rows))
        if name != "timings.csv":
            for row in rows:
                assert 0 <= float(row["coverage"]) <= 1
                assert float(row["bad2_including_invalid"]) >= 1 - float(row["coverage"]) - 1e-8
                assert int(row["predicted_pixels"]) <= int(row["gt_pixels"])
    # Independent data sanity: real GT and estimated disparity should agree on a textured scene.
    scene = Path("data/MiddEval3/trainingQ/Adirondack")
    with np.load(root / "Adirondack/sgbm/arrays.npz") as result:
        gt = read_pfm(scene / "disp0GT.pfm")
        valid = np.isfinite(gt) & result["lr_valid"]
        assert np.median(np.abs(result["disparity"][valid] - gt[valid])) < 1.
    print(f"Verified {checked} scene/method outputs, metric row counts, PFM data, masks and metric geometry.")


if __name__ == "__main__":
    main()
