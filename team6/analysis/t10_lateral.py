"""T10: lateral (y) error between the left hand and alphabet_soup when the hand first closes, against whether the can gets lifted.
Usage: python team6/analysis/t10_lateral.py <eval run name> [<eval run name> ...]   (runs are pooled)"""
import glob
import json
import sys

import numpy as np

R = []
for run in sys.argv[1:]:
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T10/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]; a = d["actions"]
        tcp = np.array([r["tcp_left"] for r in tr]); ob = np.array([r["alphabet_soup"] for r in tr])[:, :3]
        cc = np.where(a[:, 15] < 0.5)[0]
        if not len(cc):
            continue
        c = int(cc[0])
        R.append((ob[0, 1], tcp[c, 1] - ob[c, 1], tcp[c, 1] - tcp[0, 1], ob[0, 1] - tcp[0, 1], ob[:, 2].max() - ob[0, 2] >= 0.03, bool(d["success"]), c))
R = np.array(R, float); lift = R[:, 4] > 0
ey = R[:, 1] - np.median(R[lift, 1])
print(f"episodes with a left close {len(R)}, lifted {int(lift.sum())}, success {int(R[:, 5].sum())}, close step median {np.median(R[:, 6]):.0f}")
print(f"travel_y = {np.polyfit(R[:, 3], R[:, 2], 1)[0]:.2f} * (object_y - start_y)")
for lo, hi in ((0, .01), (.01, .02), (.02, .03), (.03, 1)):
    m = (abs(ey) >= lo) & (abs(ey) < hi)
    print(f"|lateral error| {lo * 100:.0f}-{hi * 100:.0f} cm: {int(m.sum())} episodes, lifted {int(lift[m].sum())}")
