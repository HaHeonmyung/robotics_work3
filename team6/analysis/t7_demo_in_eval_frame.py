"""T7: where is the demonstrations' grasp in the evaluation trace's hand frame? Fit hand position = linear(left-arm joint targets) on the
evaluation episodes at the close command (hand at rest there), apply it to the demonstrations' joint targets at their close command."""
import glob
import json
import sys

import numpy as np

RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]
DEMO = sys.argv[1] if len(sys.argv) > 1 else "/home/cai/datasets/vla_lab/T7/oracle_raw"
J = "StorageFurniture136_Drawer001_joint"
Q = []; P = []; PK = []
for run in RUNS:
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T7/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]; a = d["actions"]
        j = np.array([r[J] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr])
        h = np.array(json.loads(str(d["landmarks"]))["handle"])
        c = np.where(a[:, 15] < 0.5)[0]
        if not len(c):
            continue
        t0 = int(c[0]); later = np.where(a[t0:, 15] >= 0.5)[0]; t1 = min(t0 + int(later[0]) if len(later) else len(j) - 1, len(j) - 1)
        if abs(tcp[t0, 2] - h[2]) > 0.08:
            continue
        for t in range(max(t0 - 6, 0), t0 + 1, 2):          # a few rest samples per episode
            Q.append(a[t, 7:14]); P.append(tcp[t])
        PK.append(j[t0:t1 + 1].max())
Q = np.array(Q); P = np.array(P)
A = np.c_[Q, np.ones(len(Q))]
W, res, *_ = np.linalg.lstsq(A, P, rcond=None)
err = P - A @ W
print("fit samples", len(Q), "| residual rms (mm) x y z:", np.round(np.sqrt((err ** 2).mean(0)) * 1000, 2).tolist(), "| joint target spread (rad):", np.round(Q.std(0), 4).tolist())
D = []
for ep in sorted(glob.glob(DEMO + "/episode-*")):
    t = np.load(ep + "/trajectory.npz", allow_pickle=True)
    act = t["action"]; g = act[:, 15]
    c = np.where(g < 0.5 * g.max())[0]
    q = act[int(c[0]), 0:14:2]
    D.append(np.r_[q, 1.0] @ W)
D = np.array(D)
print("demo joint targets at close (first demo):", np.round(q, 4).tolist(), "| eval mean:", np.round(Q.mean(0), 4).tolist())
print("demos' grasp in the evaluation frame, rel. handle (cm): dx %+.2f dy %+.2f dz %+.2f (spread %s)" % (*((D.mean(0) - h) * 100), np.round(D.std(0) * 100, 3).tolist()))
