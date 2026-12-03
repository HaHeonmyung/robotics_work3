"""Team 6 diagnosis: is the robot drawn in the recorded demo images? Frame 0 of the head camera shows the dark mobile base at the bottom
centre when the robot is rendered; the region is light floor when it is not. Prints, per raw demo root, how many episodes show the base.

  python team6/analysis/robot_visible.py <raw_root> [<raw_root> ...]
"""
import glob
import json
import sys

import numpy as np
from PIL import Image

for root in sys.argv[1:]:
    rows = []
    for e in sorted(glob.glob(root + "/episode-*/first_person/000000.png")):
        im = np.asarray(Image.open(e).convert("RGB")).astype(float)
        base = im[420:480, 250:390].mean()
        seed = json.load(open(e.replace("first_person/000000.png", "initial_state.json")))["layout"]["seed"]
        rows.append((seed, base))
    b = np.array([r[1] for r in rows])
    vis = b < 110
    print(f"{root}: {len(rows)} episodes | base region mean min {b.min():.0f} median {np.median(b):.0f} max {b.max():.0f} | robot drawn in {int(vis.sum())}, not drawn in {int((~vis).sum())}"
          + (f" (seeds without robot: {sorted(r[0] for r, v in zip(rows, vis) if not v)[:12]}...)" if (~vis).any() and vis.any() else ""))
