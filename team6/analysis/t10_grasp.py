"""T10 / T3 / T2: where is the gripper relative to the object at the moment it closes, and what happens to the object."""
import glob
import json
import sys

import numpy as np

RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2"]


def q(a):
    a = np.array(a, float)
    return f"n={len(a)} med={np.median(a):+.3f} q25={np.percentile(a, 25):+.3f} q75={np.percentile(a, 75):+.3f}" if len(a) else "n=0"


first = True
for T, side, obj in [("T10", "left", None), ("T3", "left", None), ("T2", "left", None), ("T1", "left", None)]:
    rows = []
    for run in RUNS:
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True)
            tr = [json.loads(s) for s in d["trace"]]
            if first:
                print(T, "trace keys:", list(tr[0].keys())); print("landmarks:", str(d["landmarks"])[:300]); first = False
            objs = [k for k, v in tr[0].items() if isinstance(v, list) and len(v) == 3 and not k.startswith("tcp")]
            op = np.array([r[f"open_{side}"] for r in tr]); tcp = np.array([r[f"tcp_{side}"] for r in tr])
            closed = np.where(op < 0.5)[0]
            if not len(closed):
                rows.append(dict(ok=bool(d["success"]), noclose=1)); continue
            t0 = closed[0]
            # the object nearest to the hand when it first closes
            dists = {k: np.linalg.norm(np.array(tr[t0][k]) - tcp[t0]) for k in objs}
            k = min(dists, key=dists.get)
            p = np.array([r[k] for r in tr])
            off = tcp[t0] - p[t0]
            rows.append(dict(ok=bool(d["success"]), noclose=0, obj=k, t0=t0, dx=off[0], dy=off[1], dz=off[2], dxy=np.hypot(off[0], off[1]),
                             moved_before=np.linalg.norm(p[t0, :2] - p[0, :2]), lift=p[:, 2].max() - p[0, 2],
                             slide=np.linalg.norm(p[-1, :2] - p[0, :2]), tilt_drop=p[0, 2] - p[:, 2].min()))
    print(f"\n===== {T}: {len(rows)} episodes, success {sum(r['ok'] for r in rows)}, never closed {sum(r['noclose'] for r in rows)}")
    R = [r for r in rows if not r["noclose"]]
    from collections import Counter
    print("  first-closed-on object:", Counter(r["obj"] for r in R).most_common(4))
    for name, sel in (("lifted>=3cm", [r for r in R if r["lift"] >= 0.03]), ("not lifted", [r for r in R if r["lift"] < 0.03])):
        print(f"  -- {name}: {len(sel)} (success among them {sum(r['ok'] for r in sel)})")
        for key in ["t0", "dx", "dy", "dz", "dxy", "moved_before", "slide"]:
            print(f"     {key:13s} {q([r[key] for r in sel])}")
