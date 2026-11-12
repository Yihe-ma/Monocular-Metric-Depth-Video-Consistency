"""Geometry, file IO, and signed left/right OpenCV stereo matching."""
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def read_image(path, gray=False):
    # imdecode supports Windows paths containing non-ASCII characters.
    data = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if data is None:
        raise ValueError(f"Cannot read image: {path}")
    return data if gray else cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def save_image(path, data):
    ok, encoded = cv2.imencode(".png", np.asarray(data, dtype=np.uint8))
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    encoded.tofile(path)


def read_pfm(path):
    """Read Middlebury PFM: raster is already in pixels; magnitude of scale is not applied."""
    with Path(path).open("rb") as stream:
        def line():
            value = stream.readline()
            while value.startswith(b"#") or not value.strip():
                if not value:
                    raise ValueError("Unexpected end of PFM header")
                value = stream.readline()
            return value.strip()
        header = line()
        if header not in (b"Pf", b"PF"):
            raise ValueError(f"Not a PFM: {path}")
        width, height = map(int, line().split())
        scale = float(line())
        if scale == 0:
            raise ValueError("PFM scale must be nonzero")
        channels = 3 if header == b"PF" else 1
        data = np.frombuffer(stream.read(), dtype="<f4" if scale < 0 else ">f4")
        shape = (height, width, channels) if channels == 3 else (height, width)
        return np.flipud(data.reshape(shape)).astype(np.float32)


def write_pfm(path, data):
    data = np.asarray(data, dtype="<f4")
    if data.ndim != 2:
        raise ValueError("Disparity PFM must be two-dimensional")
    with Path(path).open("wb") as stream:
        stream.write(f"Pf\n{data.shape[1]} {data.shape[0]}\n-1.0\n".encode("ascii"))
        stream.write(np.flipud(data).tobytes())


def read_calibration(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if value.startswith("["):
            result[key] = np.array([[float(x) for x in row.split()] for row in value.strip("[]").split(";")])
        else:
            result[key] = float(value)
    for key in ("cam0", "cam1", "baseline", "doffs", "width", "height", "ndisp"):
        if key not in result:
            raise ValueError(f"Missing calibration field: {key}")
    if result["baseline"] <= 0 or result["cam0"][0, 0] <= 0:
        raise ValueError("Focal length and baseline must be positive")
    if not np.isclose(result["cam1"][0, 2] - result["cam0"][0, 2], result["doffs"], atol=.01):
        raise ValueError("doffs disagrees with the rectified camera matrices")
    return result


def disparity_to_depth(disparity, calibration, valid=None):
    disparity = np.asarray(disparity, dtype=np.float32)
    denominator = disparity + calibration["doffs"]
    mask = np.isfinite(disparity) & (denominator > 0)
    if valid is not None:
        mask &= valid
    depth = np.full(disparity.shape, np.nan, dtype=np.float32)
    depth[mask] = (calibration["cam0"][0, 0] * calibration["baseline"] / 1000) / denominator[mask]
    return depth


@dataclass
class MatcherConfig:
    bm_block_size: int = 15
    sgbm_block_size: int = 5
    uniqueness: int = 10
    speckle_window: int = 100
    speckle_range: int = 2
    lr_threshold: float = 1.0

    def __post_init__(self):
        if self.bm_block_size < 5 or self.bm_block_size % 2 != 1:
            raise ValueError("BM block size must be odd and >=5")
        if self.sgbm_block_size < 1 or self.sgbm_block_size % 2 != 1:
            raise ValueError("SGBM block size must be odd and positive")
        if self.lr_threshold < 0 or self.uniqueness < 0 or self.speckle_window < 0 or self.speckle_range < 0:
            raise ValueError("Thresholds and filter settings must be nonnegative")


def make_matcher(method, minimum, count, config):
    if method == "bm":
        matcher = cv2.StereoBM_create(count, config.bm_block_size)
        matcher.setMinDisparity(minimum)
        matcher.setTextureThreshold(10)
        matcher.setPreFilterCap(31)
    elif method == "sgbm":
        block = config.sgbm_block_size
        matcher = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=count,
                                      blockSize=block, P1=8 * block**2, P2=32 * block**2,
                                      preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM)
    else:
        raise ValueError(f"Unknown method: {method}")
    matcher.setUniquenessRatio(config.uniqueness)
    matcher.setSpeckleWindowSize(config.speckle_window)
    matcher.setSpeckleRange(config.speckle_range)
    # Explicit LR check below; OpenCV can still perform internal checks depending on its implementation.
    matcher.setDisp12MaxDiff(-1)
    return matcher


def left_right_consistency(left, right, left_valid, right_valid, threshold):
    """dL=xL-xR; dR=xR-xL. Nearest-neighbor sampling at xR=round(xL-dL)."""
    height, width = left.shape
    yy, xx = np.indices(left.shape)
    correspondence = xx - np.where(np.isfinite(left), left, 0)
    xr = np.rint(correspondence).astype(np.int32)
    inside = (correspondence >= 0) & (correspondence <= width - 1)
    clipped = np.clip(xr, 0, width - 1)
    comparable = left_valid & inside & right_valid[yy, clipped]
    error = np.full((height, width), np.nan, dtype=np.float32)
    error[comparable] = np.abs(left[comparable] + right[yy, clipped][comparable])
    return comparable & (error <= threshold), error, comparable


def compute_stereo(left, right, calibration, method, config):
    count = int(np.ceil(calibration["ndisp"] / 16)) * 16
    if count >= left.shape[1]:
        raise ValueError("Disparity search range is wider than the image")
    # Left [0,N-1], right [-(N-1),0]; never take abs() of invalid sentinels.
    right_min = 1 - count
    ml = make_matcher(method, 0, count, config)
    mr = make_matcher(method, right_min, count, config)
    start = perf_counter()
    dl = ml.compute(left, right).astype(np.float32) / 16.0
    dr = mr.compute(right, left).astype(np.float32) / 16.0
    matching_ms = (perf_counter() - start) * 1000
    vl = np.isfinite(dl) & (dl > -1) & (dl >= 0) & (dl < count)
    vr = np.isfinite(dr) & (dr > right_min - 1) & (dr >= right_min) & (dr <= 0)
    consistent, error, comparable = left_right_consistency(dl, dr, vl, vr, config.lr_threshold)
    depth_raw = disparity_to_depth(dl, calibration, vl)
    depth_lr = disparity_to_depth(dl, calibration, consistent)
    total_ms = (perf_counter() - start) * 1000
    return dict(disparity=dl, right_disparity=dr, raw_valid=vl, right_valid=vr,
                lr_valid=consistent, lr_error=error, lr_comparable=comparable,
                depth_raw_m=depth_raw, depth_lr_m=depth_lr,
                matching_ms=matching_ms, pipeline_ms=total_ms, num_disparities=count,
                config=asdict(config))
