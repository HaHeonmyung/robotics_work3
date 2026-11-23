"""Does the hand go where the object is? Regress the TCP xy at first gripper closure on the object's initial xy across episodes.
slope 1 = the hand follows the object placement, slope 0 = the hand goes to the same place regardless."""
import glob
import json

import numpy as np

RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2"]
SPEC = [("T1", "left", "bowl"), ("T2", "left", "bowl"), ("T8", "left", "middle_bowl"), ("T3", "left", "ketchup"),
        ("T10", "left", "alphabet_soup"), ("T9", "left", "bowl"), ("T7", "left", "bowl")]
for T, side, obj in SPEC:
    X, Y, OK, LIFT = [], [], [], []
    keys = None
    for run in RUNS:
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True)
            tr = [json.loads(s) for s in d["trace"]]
            keys = [k for k, v in tr[0].items() if isinstance(v, list)]
            if obj not in tr[0]:
                continue
            op = np.array([r[f"open_{side}"] for r in tr]); tcp = np.array([r[f"tcp_{side}"] for r in tr]); p = np.array([r[obj] for r in tr])
            closed = np.where(op < 0.5)[0]
            if T in ("T7",):  # first closure is the drawer handle; take the closure nearest to the bowl
                cand = [c for c in closed if c == closed[0] or op[c - 1] >= 0.5]
                if not cand:
                    continue
                t0 = min(cand, key=lambda c: np.linalg.norm(tcp[c] - p[c]))
            else:
                if not len(closed):
                    continue
                t0 = closed[0]
            X.append(p[0, :2]); Y.append(tcp[t0, :2]); OK.append(bool(d["success"])); LIFT.append(p[:, 2].max() - p[0, 2] >= 0.03)
    if not X:
        print(T, "object key not found; keys:", keys); continue
    X, Y, OK, LIFT = np.array(X), np.array(Y), np.array(OK), np.array(LIFT)
    out = [f"{T:4s} {obj:14s} n={len(X)} lifted={LIFT.sum()}"]
    for ax, name in ((0, "x"), (1, "y")):
        sx = X[:, ax].std()
        slope, icpt = np.polyfit(X[:, ax], Y[:, ax], 1)
        r = np.corrcoef(X[:, ax], Y[:, ax])[0, 1]
        resid = Y[:, ax] - (slope * X[:, ax] + icpt)
        out.append(f"{name}: obj std {sx * 100:.1f}cm range {np.ptp(X[:, ax]) * 100:.1f}cm slope {slope:+.2f} r {r:+.2f} resid std {resid.std() * 100:.1f}cm")
    err = Y - X
    out.append(f"offset(tcp-obj) lifted med ({np.median(err[LIFT, 0]) * 100:+.1f},{np.median(err[LIFT, 1]) * 100:+.1f})cm" if LIFT.any() else "no lifted")
    out.append(f"not lifted med ({np.median(err[~LIFT, 0]) * 100:+.1f},{np.median(err[~LIFT, 1]) * 100:+.1f})cm" if (~LIFT).any() else "")
    print(" | ".join(out))
