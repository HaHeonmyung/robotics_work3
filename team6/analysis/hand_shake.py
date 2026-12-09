"""Hand shake in evaluation vs demonstrations: second difference of the TCP path and action jumps at chunk boundaries."""
import glob, json, sys
import numpy as np
runs = sys.argv[1:] or ["eval_vis_t9panel_rep1", "eval_vis_t9panel_rep2"]
DEMO = {"T2": "T2_vis", "T5": "T5_vis", "T9": "T9_panel", "T10": "T10_vis"}
def acc(p):  # mean |second difference| in mm per step^2
    return float(np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=1).mean() * 1000)
def spd(p):
    return float(np.linalg.norm(p[1:] - p[:-1], axis=1).mean() * 1000)
first = True
print("task | eval: accel mm, speed mm, accel/speed | demo: accel, speed, ratio | action step: at chunk boundary / elsewhere (rad, arm joints) | success vs fail accel")
for t in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10"]:
    ea, es, jb, je, sa, fa = [], [], [], [], [], []
    for run in runs:
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{t}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]; a = np.asarray(d["actions"], dtype=float)
            if first:
                print("keys", list(d.keys()), "actions", a.shape, "trace keys", list(tr[0].keys())[:12]); first = False
            L = np.array([r["tcp_left"] for r in tr])[:, :3]; R = np.array([r["tcp_right"] for r in tr])[:, :3]
            n = min(len(L), 250)
            v = acc(L[:n]) + acc(R[:n]); ea.append(v); es.append(spd(L[:n]) + spd(R[:n]))
            ok = bool(d["success"]) if "success" in d else None
            (sa if ok else fa).append(v)
            arm = a[:, :14]; da = np.abs(arm[1:] - arm[:-1]).max(axis=1)
            idx = np.arange(1, len(arm)); b = idx % 50 == 0
            if b.any(): jb.append(da[b[: len(da)]].mean()); je.append(da[~b[: len(da)]].mean())
    da_, ds_ = [], []
    for ep in sorted(glob.glob(f"/home/cai/datasets/vla_lab/{DEMO.get(t, t)}/oracle_raw/episode-*"))[:50]:
        tj = np.load(ep + "/trajectory.npz", allow_pickle=True); ee = tj["observation.ee_pose"]
        n = min(len(ee), 250)
        da_.append(acc(ee[:n, 0:3]) + acc(ee[:n, 7:10])); ds_.append(spd(ee[:n, 0:3]) + spd(ee[:n, 7:10]))
    m = np.median
    print(f"{t:4s} | {m(ea):5.2f} {m(es):5.2f} {m(ea)/m(es):5.2f} | {m(da_):5.2f} {m(ds_):5.2f} {m(da_)/m(ds_):5.2f} | {m(jb):.4f} / {m(je):.4f} | ok {m(sa) if sa else float('nan'):5.2f} (n={len(sa)}) fail {m(fa) if fa else float('nan'):5.2f} (n={len(fa)})")
