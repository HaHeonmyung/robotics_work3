"""Temporally smooth flow-matching noise for SmolVLA (experiment; LeRobot source unchanged).

SmolVLA draws the starting noise of a 50-step action chunk independently per time step, both in
training (VLAFlowMatching.forward) and at inference (sample_actions); both call
VLAFlowMatching.sample_noise. Whatever noise the 10 denoising steps fail to remove stays in the
executed chunk, and independent per-step noise leaves a step-to-step zigzag (measured: ~20 % of
arm-joint steps reverse direction, vs 0.1 % in the oracle demonstrations).

install(sigma) replaces sample_noise with Gaussian-smoothed noise along the chunk's time axis:
white N(0,1) noise convolved with a Gaussian kernel (std `sigma` steps) and rescaled so every
element is still N(0,1). Only the correlation over time changes. The SAME sigma must be used for
training and evaluation of a model (flow matching learns a map from this noise distribution).
"""
import math

import torch

_installed = None


def smooth_noise(shape, device, sigma):
    bsize, steps, dims = shape
    half = int(math.ceil(3 * sigma))
    t = torch.arange(-half, half + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-0.5 * (t / sigma) ** 2)
    kernel = kernel / kernel.square().sum().sqrt()          # unit output variance
    white = torch.randn(bsize * dims, 1, steps + 2 * half, dtype=torch.float32, device=device)
    smooth = torch.nn.functional.conv1d(white, kernel.view(1, 1, -1))  # 'valid' -> exactly `steps`
    return smooth.view(bsize, dims, steps).transpose(1, 2).contiguous()


def install(sigma):
    global _installed
    if sigma <= 0:
        raise ValueError("sigma must be > 0 (use the normal scripts for white noise)")
    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

    used = [False]

    def sample_noise(self, shape, device):
        if not used[0]:  # proof in the log that this code path really draws the smooth noise
            used[0] = True
            print(f"SMOOTH_NOISE_USED first call shape={tuple(shape)}", flush=True)
        return smooth_noise(tuple(shape), device, sigma)

    VLAFlowMatching.sample_noise = sample_noise
    _installed = sigma
    print(f"SMOOTH_NOISE sigma={sigma} steps (Gaussian along the 50-step chunk; training and inference)", flush=True)
