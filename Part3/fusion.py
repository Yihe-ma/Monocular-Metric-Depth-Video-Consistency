"""Causal relative-depth fusion. Optical flow runs on CPU; warping runs on CUDA."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def flow(source, target):
    return cv2.calcOpticalFlowFarneback(source, target, None, .5, 3, 15, 3, 5, 1.2, 0)


def grid(height, width, device):
    y, x = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                          torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack((x, y), dim=-1)


def sample(channels, xy, width, height):
    coords = xy * xy.new_tensor([2 / (width - 1), 2 / (height - 1)]) - 1
    return F.grid_sample(channels[None], coords[None], mode="bilinear",
                         padding_mode="zeros", align_corners=True)[0]


@torch.inference_mode()
def fuse(frames, depths, variant, args, diagnostics=False):
    height, width = depths.shape[1:]
    device = "cuda"
    previous = torch.as_tensor(depths[0], device=device)
    result = np.empty_like(depths)
    result[0] = depths[0]
    previous_gray = None
    if variant >= 2:
        base = grid(height, width, device)
        previous_gray = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY)
    for i in range(1, len(frames)):
        current = torch.as_tensor(depths[i], device=device)
        history = previous
        weight = args.alpha
        if variant >= 2:
            gray = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
            backward = torch.as_tensor(flow(gray, previous_gray), device=device)
            xy = base + backward
            inside = ((xy[..., 0] >= 0) & (xy[..., 0] < width - 1)
                      & (xy[..., 1] >= 0) & (xy[..., 1] < height - 1))
            history, support = sample(torch.stack((previous, (previous > 0).float())),
                                      xy, width, height)
            valid = inside & (support > .99999)
            if variant >= 3:
                forward = torch.as_tensor(flow(previous_gray, gray), device=device)
                returned = sample(forward.permute(2, 0, 1), xy, width, height)
                residual = torch.linalg.vector_norm(backward + returned.permute(1, 2, 0), dim=-1)
                valid &= residual < args.fb_px
            if variant == 4:
                previous_luma = torch.as_tensor(previous_gray, device=device).float()
                warped_luma = sample(previous_luma[None], xy, width, height)[0]
                photo = (torch.as_tensor(gray, device=device) - warped_luma).abs() / 255
                weight = args.alpha * torch.exp(-photo / args.photo_sigma)
            weight = valid * weight
            previous_gray = gray
        weight = weight * ((history > 0) & (current > 0))
        previous = current + weight * (history - current)
        result[i] = previous.cpu().numpy()
        if diagnostics and i in diagnostics:
            diagnostics[i] = weight.cpu().numpy()
    return result
