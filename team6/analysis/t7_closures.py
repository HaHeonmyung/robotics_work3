"""T7: every gripper closure before the drawer reaches its peak: where is the hand relative to the handle (which moves with the drawer),
how far does the hand go back and how far does the drawer follow?"""
import glob
import json
import sys

import numpy as np

RUNS = sys.argv[1:] or ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]
J = "StorageFurniture136_Drawer001_joint"


def m(a, s=100):
    a = np.array(a, float)
    return f"{np.median(a) * s:+.1f} [{np.percentile(a, 25) * s:+.1f}, {np.percentile(a, 75) * s:+.1f}]" if len(a) else "-"


C = []; E = []; shown = 0
for run in RUNS:
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T7/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True)
        tr = [json.loads(s) for s in d["trace"]]
        j = np.array([r[J] for r in tr]); op = np.array([r["open_left"] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr])
        b = np.array([r["bowl"] for r in tr])
        h0 = np.array(json.loads(str(d["landmarks"]))["handle"])
        closed = op < 0.5
        starts = np.where(closed[1:] & ~closed[:-1])[0] + 1
        if closed[0]:
            starts = np.r_[0, starts]
        seq = []
        for t0 in starts:
            later = np.where(~closed[t0:])[0]; t1 = t0 + int(later[0]) if len(later) else len(op) - 1
            near = abs(tcp[t0, 2] - h0[2]) < 0.06 and tcp[t0, 0] < h0[0] + 0.05      # a closure at handle height (not the bowl grasp)
            if not near:
                continue
            rel = tcp[t0] - (h0 - np.array([j[t0], 0, 0]))                           # hand relative to where the handle is now
            hand = tcp[t0, 0] - tcp[t0:t1 + 1, 0].min(); dj = j[t1] - j[t0]
            c = dict(t0=int(t0), dur=int(t1 - t0), j0=j[t0], j1=j[t1], hand=hand, dj=dj, rx=rel[0], ry=rel[1], rz=rel[2], ok=bool(d["success"]), k=len(seq))
            seq.append(c); C.append(c)
        E.append(dict(ok=bool(d["success"]), n=len(seq), peak=j.max(), end=j[-1], jl=seq[-1]["j1"] if seq else 0.0, total=sum(c["dj"] for c in seq),
                      lifted=bool(b[:, 2].max() - b[0, 2] >= 0.03)))
        if shown < 12 and not d["success"] and seq and j.max() < 0.17:
            shown += 1
            print(f.split("/")[-1], "peak %.1f end %.1f |" % (j.max() * 100, j[-1] * 100),
                  " ; ".join("t%d+%d j %.1f->%.1f hand %.1f rel(%.1f,%.1f,%.1f)" % (c["t0"], c["dur"], c["j0"] * 100, c["j1"] * 100, c["hand"] * 100, c["rx"] * 100, c["ry"] * 100, c["rz"] * 100) for c in seq))
print("\nepisodes", len(E), "success", sum(e["ok"] for e in E))
print("handle-height closures per episode:", np.bincount([e["n"] for e in E]).tolist())
print("drawer opening after the last handle closure, bins [<1,1-4,4-7,7-11,11-15,15-19,19+] cm:", np.histogram([e["jl"] * 100 for e in E], bins=[-1, 1, 4, 7, 11, 15, 19, 24])[0].tolist())
for k in range(4):
    G = [c for c in C if c["k"] == k]
    if not G:
        continue
    hold = [c for c in G if c["dj"] >= 0.02]; empty = [c for c in G if c["dj"] < 0.02]
    print(f"closure #{k + 1}: n {len(G)} | drawer moved >= 2 cm: {len(hold)}  did not: {len(empty)}")
    for name, H in (("moved", hold), ("not", empty)):
        if H:
            print(f"   {name}: start step {m([c['t0'] for c in H], 1)} steps {m([c['dur'] for c in H], 1)} drawer {m([c['j0'] for c in H])} -> {m([c['j1'] for c in H])} hand back {m([c['hand'] for c in H])} "
                  f"| hand rel. handle at closure dx {m([c['rx'] for c in H])} dy {m([c['ry'] for c in H])} dz {m([c['rz'] for c in H])}")
# where does a holding closure end?
hold = [c for c in C if c["dj"] >= 0.02]
print("closures that moved the drawer: travel per closure (cm) bins [2-6,6-10,10-14,14-18,18-23]:", np.histogram([c["dj"] * 100 for c in hold], bins=[2, 6, 10, 14, 18, 23])[0].tolist(),
      "| steps", m([c["dur"] for c in hold], 1), "| hand back minus drawer travel", m([c["hand"] - c["dj"] for c in hold]))
for lo, hi in ((0, 0.069), (0.069, 0.15), (0.15, 0.3)):
    G = [e for e in E if lo <= e["peak"] < hi]
    print(f"peak {lo * 100:.0f}-{hi * 100:.0f} cm: {len(G)} episodes, success {sum(e['ok'] for e in G)}, bowl lifted {sum(e['lifted'] for e in G)}, final opening {m([e['end'] for e in G])}")
