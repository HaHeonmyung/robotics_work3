"""Arm-command jitter of finished evaluations (no simulator, no GPU).

  python vla_lab/scripts/jitter_metric.py <EVAL_DIR> [<EVAL_DIR> ...] [--tasks T2 T3] [--threshold 0.002]

For every <EVAL_DIR>/<task>/episode_seed*.npz written by eval_smolvla.py, takes the executed action
sequence 'actions' (T x 16; the first 14 columns are the absolute arm-joint targets) and counts, per
joint, how often the step-to-step change reverses direction. Changes smaller than --threshold rad
(default 2 mrad) are ignored so that standing still does not count. Reported value: mean over episodes
of the fraction of (step, joint) pairs that reverse, in percent. Oracle demonstrations: 0.0-0.1 %.
"""
import argparse
import glob
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("eval_dirs", nargs="+")
p.add_argument("--tasks", nargs="+", default=[f"T{i}" for i in range(1, 11)])
p.add_argument("--threshold", type=float, default=0.002)
a = p.parse_args()


def reversal_rate(path, th):
    acts = np.load(path, allow_pickle=True)["actions"][:, :14]
    d = np.diff(acts, axis=0)
    s = np.sign(d) * (np.abs(d) > th)
    return float(((s[:-1] * s[1:]) < 0).mean())


print(f"{'eval dir':40s} {'task':5s} {'episodes':>8s} {'jitter %':>9s} {'success':>8s}")
for d in a.eval_dirs:
    for t in a.tasks:
        files = sorted(glob.glob(os.path.join(d, t, "episode_seed*.npz")))
        if not files:
            continue
        rates = [reversal_rate(f, a.threshold) for f in files]
        succ = sum(bool(np.load(f, allow_pickle=True)["success"]) for f in files)
        print(f"{os.path.basename(os.path.normpath(d)):40s} {t:5s} {len(files):8d} {100 * np.mean(rates):9.1f} {succ:8d}")
