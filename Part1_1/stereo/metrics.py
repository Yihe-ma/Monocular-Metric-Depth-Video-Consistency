"""Explicit mask-aware local Q-resolution metrics (not official leaderboard scores)."""
import cv2
import numpy as np


def depth_metrics(prediction, target, mask):
    n = int(mask.sum())
    keys = ("abs_rel", "sq_rel_m", "rmse_m", "rmse_log", "delta1", "delta2", "delta3")
    if not n:
        return {key: None for key in keys}
    p, g = prediction[mask].astype(np.float64), target[mask].astype(np.float64)
    error = p - g
    ratio = np.maximum(p / g, g / p)
    return dict(zip(keys, (float(np.mean(np.abs(error) / g)), float(np.mean(error**2 / g)),
                           float(np.sqrt(np.mean(error**2))),
                           float(np.sqrt(np.mean((np.log(p) - np.log(g))**2))),
                           *[float(np.mean(ratio < 1.25**power)) for power in (1, 2, 3)])))


def evaluate(disparity, depth, gt_disparity, gt_depth, region, prediction_valid):
    support = region & np.isfinite(gt_disparity) & np.isfinite(gt_depth) & (gt_depth > 0)
    valid = support & prediction_valid & np.isfinite(depth) & (depth > 0) & np.isfinite(disparity)
    total, count = int(support.sum()), int(valid.sum())
    error = np.abs(disparity[valid] - gt_disparity[valid]).astype(np.float64)
    row = {"gt_pixels": total, "predicted_pixels": count,
           "coverage": count / total if total else None,
           "epe_px_valid": float(error.mean()) if count else None,
           "disp_rmse_px_valid": float(np.sqrt(np.mean(error**2))) if count else None}
    for threshold in (1, 2, 4):
        bad = int(np.sum(error > threshold))
        row[f"bad{threshold}_valid"] = bad / count if count else None
        # Missing/invalid predictions count as failures over the entire GT support.
        row[f"bad{threshold}_including_invalid"] = (bad + total - count) / total if total else None
    row.update(depth_metrics(depth, gt_depth, valid))
    return row


def depth_edges(depth, valid, threshold=.05):
    """Depth jumps > threshold in natural log depth; mark both sides of each jump."""
    log = np.zeros_like(depth)
    good = valid & np.isfinite(depth) & (depth > 0)
    log[good] = np.log(depth[good])
    edge = np.zeros(depth.shape, dtype=bool)
    dx = good[:, 1:] & good[:, :-1] & (np.abs(log[:, 1:] - log[:, :-1]) > threshold)
    dy = good[1:, :] & good[:-1, :] & (np.abs(log[1:, :] - log[:-1, :]) > threshold)
    edge[:, 1:] |= dx
    edge[:, :-1] |= dx
    edge[1:, :] |= dy
    edge[:-1, :] |= dy
    return edge


def boundary_metrics(prediction, target, gt_valid, pred_valid, threshold=.05, tolerance=2):
    # GT edges are defined independently of prediction coverage, so missing edges hurt recall.
    reference = depth_edges(target, gt_valid, threshold)
    estimated = depth_edges(prediction, gt_valid & pred_valid, threshold)
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    near_gt = cv2.dilate(reference.astype(np.uint8), kernel).astype(bool)
    near_pred = cv2.dilate(estimated.astype(np.uint8), kernel).astype(bool)
    npred, ngt = int(estimated.sum()), int(reference.sum())
    precision = float((estimated & near_gt).sum() / npred) if npred else 0.0
    recall = float((reference & near_pred).sum() / ngt) if ngt else None
    f1 = 2 * precision * recall / (precision + recall) if recall is not None and precision + recall else 0.0
    return {"edge_precision": precision, "edge_recall": recall, "edge_f1": f1,
            "pred_edge_pixels": npred, "gt_edge_pixels": ngt}
