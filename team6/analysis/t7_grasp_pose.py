"""T7: hand pose relative to the handle at the first close command, against how far that pull opens the drawer. Demonstrations for reference."""
import glob
import json
import sys

import numpy as np

RUNS = sys.argv[1:] or ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]
J = "StorageFurniture136_Drawer001_joint"


def m(a, s=100):
    a = np.array(a, float)
    return f"{np.median(a) * s:+.2f} [{np.percentile(a, 25) * s:+.2f}, {np.percentile(a, 75) * s:+.2f}]" if len(a) else "-"


rows = []
for run in RUNS:
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T7/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]; a = d["actions"]
        j = np.array([r[J] for r in tr]); op = np.array([r["open_left"] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr])
        h = np.array(json.loads(str(d["landmarks"]))["handle"])
        c = np.where(a[:, 15] < 0.5)[0]
        if not len(c):
            continue
        t0 = int(c[0]); later = np.where(a[t0:, 15] >= 0.5)[0]; t1 = min(t0 + int(later[0]) if len(later) else len(j) - 1, len(j) - 1)
        if abs(tcp[t0, 2] - h[2]) > 0.08:
            continue
        ts = min(t0 + 12, t1)                                  # fingers have had time to close
        rows.append(dict(ok=bool(d["success"]), dx=tcp[t0, 0] - h[0], dy=tcp[t0, 1] - h[1], dz=tcp[t0, 2] - h[2], t0=t0, dur=t1 - t0, opn=float(op[ts]),
                         peak=j[t0:t1 + 1].max(), final=j.max(), tcpn=len(tcp[t0]), q=tcp[t0][3:].tolist() if len(tcp[t0]) > 3 else None,
                         hand=tcp[t0, 0] - tcp[t0:t1 + 1, 0].min(), moved_before=j[t0]))
print("episodes with a first close command at handle height:", len(rows), "| tcp entries:", rows[0]["tcpn"], "| handle landmark", np.round(h, 4).tolist())
bins = [("lost < 7", 0, 0.07), ("7-15", 0.07, 0.15), ("15-19", 0.15, 0.19), (">= 19", 0.19, 0.3)]
for name, lo, hi in bins:
    G = [r for r in rows if lo <= r["peak"] < hi]
    print(f" drawer at end of first command-closure {name} cm: n {len(G)} success {sum(r['ok'] for r in G)} | hand rel. handle at close command dx {m([r['dx'] for r in G])} dy {m([r['dy'] for r in G])} dz {m([r['dz'] for r in G])} "
          f"| opening 12 steps later {m([r['opn'] for r in G], 1)} | close step {m([r['t0'] for r in G], 1)} closed for {m([r['dur'] for r in G], 1)} steps | hand back {m([r['hand'] for r in G])}")
X = np.array([[r["dx"], r["dy"], r["dz"], r["opn"]] for r in rows]); y = np.array([r["peak"] for r in rows])
for i, n in enumerate(("dx", "dy", "dz", "opening")):
    print(f" corr({n}, drawer travel of first closure) = {np.corrcoef(X[:, i], y)[0, 1]:+.3f}")
# 2-D table on dz and dx
for n, i, edges in (("dz", 2, [-9, -0.005, 0.0, 0.005, 0.01, 9]), ("dx", 0, [-9, -0.025, -0.02, -0.015, -0.01, 9]), ("dy", 1, [-9, -0.02, -0.015, -0.01, -0.005, 9]), ("opening", 3, [-9, 0.45, 0.55, 0.65, 0.75, 9])):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        G = [r for r, v in zip(rows, X[:, i]) if lo <= v < hi]
        out.append(f"[{lo if lo > -9 else '-inf'},{hi if hi < 9 else 'inf'}): n {len(G)} full {sum(r['peak'] >= 0.19 for r in G)} success {sum(r['ok'] for r in G)}")
    print(f" by {n}: " + " | ".join(out))

# demonstrations: same quantities from the raw demos
D = []
for ep in sorted(glob.glob("/home/cai/datasets/vla_lab/T7/oracle_raw/episode-*")):
    t = np.load(ep + "/trajectory.npz", allow_pickle=True)
    ee = t["observation.ee_pose"]; act = t["action"]
    g = act[:, 15]                       # left gripper command
    c = np.where(g < 0.5 * g.max())[0]
    D.append(dict(t0=int(c[0]), p=ee[int(c[0]), :3] if abs(ee[int(c[0]), 2] - h[2]) < 0.1 else ee[int(c[0]), 7:10], n=len(g)))
print("demos:", len(D), "close step", m([r["t0"] for r in D], 1), "| hand at close command (m): x", m([r["p"][0] for r in D], 1), "y", m([r["p"][1] for r in D], 1), "z", m([r["p"][2] for r in D], 1),
      "| rel. handle landmark of the eval (cm): dx", m([r["p"][0] - h[0] for r in D]), "dy", m([r["p"][1] - h[1] for r in D]), "dz", m([r["p"][2] - h[2] for r in D]))
