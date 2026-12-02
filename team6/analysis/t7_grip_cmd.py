"""T7: left gripper command (action col 15) against the measured opening during the pull; evaluation vs demonstrations."""
import glob
import json
import sys

import numpy as np

RUNS = sys.argv[1:] or ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]
J = "StorageFurniture136_Drawer001_joint"


def m(a, s=1):
    a = np.array(a, float)
    return f"{np.median(a) * s:.2f} [{np.percentile(a, 25) * s:.2f}, {np.percentile(a, 75) * s:.2f}]" if len(a) else "-"


f = sorted(glob.glob(f"/home/cai/vla_lab_runs/{RUNS[0]}/T7/episode_seed*.npz"))[1]
d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]; a = d["actions"]
idx = range(70, 200, 5)
print(f.split("/")[-1])
print(" step", " ".join("%5d" % i for i in idx))
print(" open", " ".join("%5.2f" % tr[i]["open_left"] for i in idx))
for c in (14, 15):
    print(" a%d " % c, " ".join("%5.2f" % a[i, c] for i in idx))

# demonstrations
demo = sorted(glob.glob("/home/cai/datasets/vla_lab/T7/oracle_raw/episode-*/trajectory.npz"))
dd = np.load(demo[0], allow_pickle=True)
print("demo keys", {k: dd[k].shape for k in dd.keys()})
act = dd["action"]
print("demo action col ranges:", [(c, round(float(act[:, c].min()), 2), round(float(act[:, c].max()), 2)) for c in range(act.shape[1]) if c >= 14])
gcol = [c for c in range(act.shape[1]) if len(np.unique(np.round(act[:, c], 3))) <= 3]
print("demo binary-like columns:", gcol, [np.unique(np.round(act[:, c], 3)).tolist() for c in gcol])

# evaluation: mean left-gripper command and opening while the drawer moves from 1 cm to its peak (the pull)
rows = []
for run in RUNS:
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T7/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]; a = d["actions"]
        j = np.array([r[J] for r in tr]); op = np.array([r["open_left"] for r in tr])
        if j.max() < 0.02:
            rows.append(dict(peak=j.max(), ok=bool(d["success"]), cmd=np.nan, op=np.nan, frac=np.nan)); continue
        k0 = int(np.where(j >= 0.01)[0][0]); k1 = int(np.where(j >= j[:300].max() - 0.005)[0][0]) if j[:300].max() > 0.015 else k0 + 1
        k1 = max(k1, k0 + 1)
        n = min(len(a), len(op))
        cmd = a[k0:min(k1, n), 15]
        rows.append(dict(peak=j[:300].max(), ok=bool(d["success"]), cmd=float(np.mean(cmd)) if len(cmd) else np.nan, op=float(np.mean(op[k0:k1])),
                         frac=float(np.mean((cmd > cmd.min() + 0.1 * np.ptp(a[:, 15])) & (cmd < cmd.max() - 0.0)) if len(cmd) else np.nan),
                         lo=float(a[:, 15].min()), hi=float(a[:, 15].max())))
R = [r for r in rows if not np.isnan(r["op"])]
print("\neval: left gripper command range over episodes: min", m([r["lo"] for r in R]), "max", m([r["hi"] for r in R]))
for lo, hi in ((0.0, 0.07), (0.07, 0.15), (0.15, 0.19), (0.19, 0.3)):
    G = [r for r in R if lo <= r["peak"] < hi]
    print(f" pull peak {lo * 100:.0f}-{hi * 100:.0f} cm: n {len(G)} success {sum(r['ok'] for r in G)} | measured opening during pull {m([r['op'] for r in G])} | command during pull {m([r['cmd'] for r in G])}")
op_all = np.array([r["op"] for r in R]); pk = np.array([r["peak"] for r in R])
print(" corr(opening during pull, pull peak) =", round(float(np.corrcoef(op_all, pk)[0, 1]), 3), "| episodes with opening < 0.5:", int((op_all < 0.5).sum()), "of which peak >= 19 cm:", int(((op_all < 0.5) & (pk >= 0.19)).sum()),
      "| opening >= 0.5:", int((op_all >= 0.5).sum()), "of which peak >= 19 cm:", int(((op_all >= 0.5) & (pk >= 0.19)).sum()))
