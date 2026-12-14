"""CPU self-test of smooth_noise (no simulator, no GPU needed):
  python vla_lab/scripts/smooth_noise_selftest.py
Checks that the noise keeps unit variance and becomes smooth along the 50-step chunk."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smooth_noise import smooth_noise

def stats(x):
    d = x[:, 1:] - x[:, :-1]
    rev = ((d[:, 1:] * d[:, :-1]) < 0).float().mean().item()
    lag1 = torch.corrcoef(torch.stack([x[:, 1:].flatten(), x[:, :-1].flatten()]))[0, 1].item()
    return x.std().item(), lag1, rev

torch.manual_seed(0)
w = stats(torch.randn(256, 50, 32))
s = stats(smooth_noise((256, 50, 32), "cpu", 4.0))
print(f"white : std {w[0]:.3f}  lag-1 corr {w[1]:.3f}  direction reversals {100*w[2]:.1f}%")
print(f"smooth: std {s[0]:.3f}  lag-1 corr {s[1]:.3f}  direction reversals {100*s[2]:.1f}%")
ok = abs(s[0] - 1) < 0.05 and s[1] > 0.95 and s[2] < 0.2
print("SELFTEST", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
