"""Hand placement at the first gripper closure: oracle demos vs policy rollouts (two baseline evals).
For each task: hand xy minus object initial xy at closure, closure step, and the slope of hand xy on object xy across episodes
(1 = the hand follows the placement, 0 = it goes to the same spot)."""
import glob
import json

import numpy as np

RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2"]


def stats(X, Y):
    """X object xy (n,2), Y hand xy (n,2)."""
    out = []
    for ax, name in ((0, "x"), (1, "y")):
        slope, icpt = np.polyfit(X[:, ax], Y[:, ax], 1)
        resid = Y[:, ax] - (slope * X[:, ax] + icpt)
        out.append(f"{name}: slope {slope:+.2f}, scatter {resid.std() * 100:.1f}cm")
    off = Y - X
    return f"offset med ({np.median(off[:, 0]) * 100:+.1f},{np.median(off[:, 1]) * 100:+.1f})cm sd ({off[:, 0].std() * 100:.1f},{off[:, 1].std() * 100:.1f})cm | " + " | ".join(out)


for T, obj, side in [("T1", "bowl", "left"), ("T2", "bowl", "left"), ("T8", "middle_bowl", "left"), ("T9", "bowl", "left"),
                     ("T3", "ketchup", "left"), ("T10", "alphabet_soup", "left")]:
    X, Y, tc = [], [], []
    for ep in sorted(glob.glob(f"/home/cai/datasets/vla_lab/{T}/oracle_raw/episode-*")):
        z = np.load(ep + "/trajectory.npz", allow_pickle=True)
        lay = json.load(open(ep + "/initial_state.json"))["layout"]["objects_robot_frame"]
        key = obj if obj in lay else [k for k in lay if obj in k][0]
        ee = z["observation.ee_pose"][:, :3] if side == "left" else z["observation.ee_pose"][:, 7:10]
        g = np.abs(z["action"][:, 14 if side == "left" else 16])
        cl = np.where(g < 0.5 * g[0])[0]
        if not len(cl):
            continue
        X.append([lay[key]["x"], lay[key]["y"]]); Y.append(ee[cl[0], :2]); tc.append(cl[0])
    Xd, Yd = np.array(X), np.array(Y)
    print(f"\n{T} ({obj})")
    print(f"  demos   n={len(Xd)} close step med {np.median(tc):.0f} | {stats(Xd, Yd)}")
    demo_off = np.median(Yd - Xd, 0)
    X, Y, tc, L = [], [], [], []
    for run in RUNS:
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True)
            tr = [json.loads(s) for s in d["trace"]]
            op = np.array([r[f"open_{side}"] for r in tr]); tcp = np.array([r[f"tcp_{side}"] for r in tr]); p = np.array([r[obj] for r in tr])
            cl = np.where(op < 0.5)[0]
            if not len(cl):
                continue
            X.append(p[0, :2]); Y.append(tcp[cl[0], :2]); tc.append(cl[0]); L.append(p[:, 2].max() - p[0, 2] >= 0.03)
    Xp, Yp, L = np.array(X), np.array(Y), np.array(L)
    print(f"  policy  n={len(Xp)} close step med {np.median(tc):.0f} | {stats(Xp, Yp)}")
    err = np.linalg.norm((Yp - Xp) - demo_off, axis=1)
    order = np.argsort(err); thirds = np.array_split(order, 3)
    print("  placement error vs demo offset -> lifted rate: " + " | ".join(
        f"{err[t].min() * 100:.1f}-{err[t].max() * 100:.1f}cm: {L[t].mean() * 100:.0f}% ({L[t].sum()}/{len(t)})" for t in thirds)
          + f" | median error {np.median(err) * 100:.1f}cm (lifted {np.median(err[L]) * 100:.1f}, not lifted {np.median(err[~L]) * 100:.1f})")
