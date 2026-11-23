"""Is the T10 policy reaching for the T3 target? Compare where the left hand first closes in T10 with object positions of T10 and T3."""
import glob
import json

import numpy as np


def load(run, T):
    out = []
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True)
        out.append((bool(d["success"]), [json.loads(s) for s in d["trace"]], d["actions"]))
    return out


def fmt(v):
    return "(" + ", ".join(f"{x:+.3f}" for x in v) + ")"


for T in ("T3", "T10"):
    eps = load("eval_smolvla_t1_t10", T) + load("eval_baseline_rep2", T)
    tr0 = eps[0][1][0]
    objs = [k for k, v in tr0.items() if isinstance(v, list) and len(v) == 3 and not k.startswith("tcp")]
    print(f"\n== {T}: objects {objs}")
    for k in objs:
        P = np.array([e[1][0][k] for e in eps])
        print(f"   {k:14s} initial mean {fmt(P.mean(0))} std {fmt(P.std(0))}")
    C, tt, OB = [], [], {k: [] for k in objs}
    for ok, tr, a in eps:
        op = np.array([r["open_left"] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr])
        cl = np.where(op < 0.5)[0]
        if not len(cl):
            continue
        t0 = cl[0]; C.append(tcp[t0]); tt.append(t0)
        for k in objs:
            OB[k].append(np.array(tr[t0][k]) - tcp[t0])
    C = np.array(C)
    print(f"   left hand at first closure: mean {fmt(C.mean(0))} std {fmt(C.std(0))}, step median {np.median(tt):.0f}, n={len(C)}")
    for k in objs:
        d = np.linalg.norm(np.array(OB[k])[:, :2], axis=1)
        print(f"   xy distance hand->{k:14s} at closure: median {np.median(d) * 100:.1f} cm")
    # right hand use
    nr = sum(1 for ok, tr, a in eps if min(r["open_right"] for r in tr) < 0.5)
    print(f"   episodes where the right gripper ever closes: {nr}/{len(eps)}")
