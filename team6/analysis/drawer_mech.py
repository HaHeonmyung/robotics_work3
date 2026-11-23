"""Why do drawer/door episodes end short? Split "hand pulled less" from "hand pulled but joint moved less"."""
import glob
import json
import sys

import numpy as np

RUNS = sys.argv[1:] or ["eval_smolvla_t1_t10", "eval_baseline_rep2"]


def load(run, T):
    out = []
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True)
        out.append((bool(d["success"]), [json.loads(s) for s in d["trace"]]))
    return out


def q(a):
    a = np.array(a, float)
    if not len(a):
        return "n=0"
    return f"n={len(a)} med={np.median(a):.3f} q25={np.percentile(a, 25):.3f} q75={np.percentile(a, 75):.3f} min={a.min():.3f} max={a.max():.3f}"


print("runs:", RUNS)
for T, side, joint, need in [("T4", "left", "StorageFurniture136_Drawer001_joint", 0.5 * 0.2296),
                             ("T7", "left", "StorageFurniture136_Drawer001_joint", 0.3 * 0.2296)]:
    rows = {True: [], False: []}
    for run in RUNS:
        for ok, tr in load(run, T):
            op = np.array([r[f"open_{side}"] for r in tr])
            x = np.array([r[f"tcp_{side}"][0] for r in tr])
            j = np.array([r[joint] for r in tr])
            closed = np.where(op < 0.5)[0]
            if len(closed) == 0:
                rows[ok].append(dict(nograsp=1, jmax=j.max()))
                continue
            t0 = closed[0]
            later = np.where(op[t0:] > 0.5)[0]
            t1 = t0 + later[0] if len(later) else len(op) - 1
            rows[ok].append(dict(nograsp=0, t0=t0, t1=t1, hand=x[t0] - x[t0:t1 + 1].min(), j_rel=j[t1], jmax=j.max(),
                                 jend=j[-1], hold=(t1 - t0),
                                 reclose=int((np.diff((op[t1:] < 0.5).astype(int)) == 1).sum())))
    print(f"\n===== {T} need {need:.3f} m")
    for ok in (True, False):
        r = [a for a in rows[ok] if not a["nograsp"]]
        label = "success" if ok else "FAIL"
        print(f"-- {label}: {len(rows[ok])} episodes, never closed gripper: {len(rows[ok]) - len(r)}")
        for k in ["hand", "j_rel", "jmax", "jend", "hold", "t0", "reclose"]:
            print(f"   {k:8s} {q([a[k] for a in r])}")
        if not ok and r:
            slip = np.array([a["hand"] - a["j_rel"] for a in r])
            print(f"   hand - joint at release: {q(slip)}")
            n_hand = sum(a["hand"] >= need for a in r)
            n_back = sum(a["j_rel"] >= need and a["jend"] < need for a in r)
            print(f"   fails with hand pull >= need: {n_hand}/{len(r)};  joint at release >= need but ended below: {n_back}")

T, joint, need = "T5", "microjoint", 0.6 * np.pi / 2
rows = {True: [], False: []}
for run in RUNS:
    for ok, tr in load(run, T):
        j = np.array([r[joint] for r in tr])
        op = np.array([r["open_right"] for r in tr])
        moving = np.where(np.abs(np.diff(j)) > 1e-4)[0]
        rows[ok].append(dict(jmax=j.max(), jend=j[-1], tlast=(moving[-1] if len(moving) else 0), n=len(j),
                             ncl=int((np.diff((op < 0.5).astype(int)) == 1).sum())))
print(f"\n===== T5 need {need:.3f} rad")
for ok in (True, False):
    r = rows[ok]
    label = "success" if ok else "FAIL"
    print(f"-- {label}: {len(r)}")
    for k in ["jmax", "jend", "tlast", "n", "ncl"]:
        print(f"   {k:6s} {q([a[k] for a in r])}")
    if not ok:
        h = np.histogram([a["jend"] for a in r], bins=[0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.942])[0].tolist()
        print("   jend histogram:", h, "bins [0,.05,.2,.4,.6,.8,.942]")
