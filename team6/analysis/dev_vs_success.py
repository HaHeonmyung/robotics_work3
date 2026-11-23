"""Grasp outcome vs how far the hand ends up from where it should be at closure (relative to the lifted-episode offset)."""
import glob
import json

import numpy as np

RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2"]
SPEC = [("T1", "bowl"), ("T2", "bowl"), ("T8", "middle_bowl"), ("T9", "bowl"), ("T3", "ketchup"), ("T10", "alphabet_soup")]
print("task | lifted rate by tercile of hand placement error at closure (error = |tcp-obj offset - median offset of lifted episodes|, xy)")
for T, obj in SPEC:
    E, L, D = [], [], []
    for run in RUNS:
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True)
            tr = [json.loads(s) for s in d["trace"]]
            op = np.array([r["open_left"] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr]); p = np.array([r[obj] for r in tr])
            closed = np.where(op < 0.5)[0]
            if not len(closed):
                continue
            t0 = closed[0]
            E.append(tcp[t0, :2] - p[t0, :2]); L.append(p[:, 2].max() - p[0, 2] >= 0.03); D.append(p[0, :2])
    E, L, D = np.array(E), np.array(L), np.array(D)
    ref = np.median(E[L], 0) if L.sum() >= 5 else np.median(E, 0)
    err = np.linalg.norm(E - ref, axis=1)
    dev = np.linalg.norm(D - D.mean(0), axis=1)
    order = np.argsort(err); thirds = np.array_split(order, 3)
    s = " | ".join(f"err {err[t].min() * 100:.1f}-{err[t].max() * 100:.1f}cm: {L[t].mean() * 100:.0f}% ({L[t].sum()}/{len(t)})" for t in thirds)
    r = np.corrcoef(dev, err)[0, 1]
    print(f"{T:4s} {s} || err med lifted {np.median(err[L]) * 100:.1f}cm, not lifted {np.median(err[~L]) * 100:.1f}cm; corr(placement deviation from mean, err) {r:+.2f}")
