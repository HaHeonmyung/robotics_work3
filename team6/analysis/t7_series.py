"""T7: gripper opening, drawer joint and hand x over the pull, a few evaluation episodes; and the gripper command in the actions."""
import glob
import json
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "eval_smolvla_t1_t10"
J = "StorageFurniture136_Drawer001_joint"
files = sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T7/episode_seed*.npz"))
d = np.load(files[0], allow_pickle=True)
print("npz keys:", list(d.keys()), "actions shape", d["actions"].shape, "trace keys:", list(json.loads(d["trace"][0]).keys()))
for f in files[:8]:
    d = np.load(f, allow_pickle=True)
    tr = [json.loads(s) for s in d["trace"]]
    j = np.array([r[J] for r in tr]); op = np.array([r["open_left"] for r in tr]); x = np.array([r["tcp_left"][0] for r in tr]); z = np.array([r["tcp_left"][2] for r in tr])
    a = d["actions"]
    print(f.split("/")[-1], "success", bool(d["success"]), "peak %.1f" % (j.max() * 100))
    idx = range(70, min(230, len(j)), 6)
    print("  step  ", " ".join("%5d" % i for i in idx))
    print("  open  ", " ".join("%5.2f" % op[i] for i in idx))
    print("  drawer", " ".join("%5.1f" % (j[i] * 100) for i in idx))
    print("  hand x", " ".join("%5.1f" % (x[i] * 100) for i in idx))
    print("  hand z", " ".join("%5.1f" % (z[i] * 100) for i in idx))
    for col in range(a.shape[1]):
        v = a[70:230, col]
        if np.ptp(a[:, col]) > 0 and len(np.unique(np.round(a[:, col], 2))) <= 12:
            print("  action col", col, "values", np.unique(np.round(a[:, col], 2)).tolist()[:12])
