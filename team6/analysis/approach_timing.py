"""Does the hand ever reach the demonstrated grasp point, and when does the gripper close relative to that?
Per episode: the closest the left TCP gets (xy) to object+demo offset before closure, its step, the error at closure, TCP height at
closure vs the demo's. Demo reference values come from the saved oracle demos of the same task."""
import glob
import json

import numpy as np

RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2"]


def med(a):
    return float(np.median(a))


for T, obj in [("T1", "bowl"), ("T8", "middle_bowl"), ("T9", "bowl"), ("T3", "ketchup"), ("T10", "alphabet_soup")]:
    off, zc, tc, dwell = [], [], [], []
    for ep in sorted(glob.glob(f"/home/cai/datasets/vla_lab/{T}/oracle_raw/episode-*")):
        z = np.load(ep + "/trajectory.npz", allow_pickle=True)
        lay = json.load(open(ep + "/initial_state.json"))["layout"]["objects_robot_frame"]
        ee = z["observation.ee_pose"][:, :3]; g = np.abs(z["action"][:, 14])
        cl = np.where(g < 0.5 * g[0])[0]
        if not len(cl):
            continue
        c = cl[0]; o = np.array([lay[obj]["x"], lay[obj]["y"]])
        off.append(ee[c, :2] - o); zc.append(ee[c, 2]); tc.append(c)
        near = np.where(np.linalg.norm(ee[:, :2] - ee[c, :2], axis=1) < 0.01)[0]
        dwell.append(int((near <= c).sum()))  # steps the hand already sits within 1 cm of the grasp xy before closing
    doff = np.median(off, 0)
    print(f"\n{T} ({obj})  demo: close step {med(tc):.0f}, TCP z at close {med(zc):.3f}, steps within 1cm of grasp xy before closing {med(dwell):.0f}")
    R = []
    for run in RUNS:
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True)
            tr = [json.loads(s) for s in d["trace"]]
            op = np.array([r["open_left"] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr]); p = np.array([r[obj] for r in tr])
            cl = np.where(op < 0.5)[0]
            if not len(cl):
                continue
            c = cl[0]
            e = np.linalg.norm(tcp[:c + 1, :2] - (p[0, :2] + doff), axis=1)
            k = int(np.argmin(e))
            moved = float(np.linalg.norm(p[c, :2] - p[0, :2]))
            R.append(dict(c=c, emin=e[k], kmin=k, eclose=e[c], zclose=tcp[c, 2], zmin=tcp[:c + 1, 2].min(), moved=moved,
                          lift=bool(p[:, 2].max() - p[0, 2] >= 0.03), near=int((e < 0.01).sum())))
    for name, S in (("lifted", [r for r in R if r["lift"]]), ("not lifted", [r for r in R if not r["lift"]])):
        if not S:
            continue
        print(f"  policy {name:10s} n={len(S):3d}: close step {med([r['c'] for r in S]):.0f} | closest approach before closing {med([r['emin'] for r in S]) * 100:.1f}cm at step {med([r['kmin'] for r in S]):.0f}"
              f" | error at closing {med([r['eclose'] for r in S]) * 100:.1f}cm | TCP z at close {med([r['zclose'] for r in S]):.3f} (lowest before {med([r['zmin'] for r in S]):.3f})"
              f" | steps within 1cm {med([r['near'] for r in S]):.0f} | object pushed before closing {med([r['moved'] for r in S]) * 100:.1f}cm")
