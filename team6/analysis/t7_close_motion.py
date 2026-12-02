"""T7 and T4 (same drawer, same handle): hand relative to the handle at the first close command, hand motion around it, and how far the
closed hand then takes the drawer. Oracle target for both: (-0.8, -1.0, 0.0) cm from the handle point, tolerance 0.5 cm."""
import glob
import json
import sys

import numpy as np

RUNS = sys.argv[1:] or ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]
J = "StorageFurniture136_Drawer001_joint"


def m(a, s=100):
    a = np.array(a, float)
    return f"{np.median(a) * s:+.2f} [{np.percentile(a, 25) * s:+.2f}, {np.percentile(a, 75) * s:+.2f}]" if len(a) else "-"


for T, full in (("T7", 0.19), ("T4", 0.115)):
    rows = []
    for run in RUNS:
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]; a = d["actions"]
            j = np.array([r[J] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr]); op = np.array([r["open_left"] for r in tr])
            h = np.array(json.loads(str(d["landmarks"]))["handle"])
            c = np.where(a[:, 15] < 0.5)[0]
            if not len(c):
                continue
            t0 = int(c[0]); later = np.where(a[t0:, 15] >= 0.5)[0]; t1 = min(t0 + int(later[0]) if len(later) else len(j) - 1, len(j) - 1)
            if abs(tcp[t0, 2] - h[2]) > 0.08 or t0 < 12:
                continue
            ts = int(np.where(j[t0:t1 + 1] > 0.003)[0][0]) + t0 if (j[t0:t1 + 1] > 0.003).any() else t1     # drawer starts to move
            rows.append(dict(ok=bool(d["success"]), rel=tcp[t0] - h, before=tcp[t0] - tcp[t0 - 10], after=tcp[min(t0 + 10, ts)] - tcp[t0], relpull=tcp[ts] - h, wait=ts - t0,
                             peak=j[t0:t1 + 1].max(), op_pull=float(op[min(ts + 10, t1)]), t0=t0))
    print(f"\n{T}: episodes {len(rows)} success {sum(r['ok'] for r in rows)} | first closure takes the drawer >= {full * 100:.1f} cm: {sum(r['peak'] >= full for r in rows)}")
    for name, G in (("full pull", [r for r in rows if r["peak"] >= full]), ("short pull", [r for r in rows if r["peak"] < full])):
        if not G:
            continue
        rel = np.array([r["rel"] for r in G]); bf = np.array([r["before"] for r in G]); af = np.array([r["after"] for r in G]); rp = np.array([r["relpull"] for r in G])
        print(f" {name} (n {len(G)}): close step {m([r['t0'] for r in G], 1)}, drawer starts {m([r['wait'] for r in G], 1)} steps later, opening 10 steps into the pull {m([r['op_pull'] for r in G], 1)}")
        print(f"   hand rel. handle at close command: dx {m(rel[:, 0])} dy {m(rel[:, 1])} dz {m(rel[:, 2])}")
        print(f"   hand motion in the 10 steps before: dx {m(bf[:, 0])} dy {m(bf[:, 1])} dz {m(bf[:, 2])} | in the 10 steps after: dx {m(af[:, 0])} dz {m(af[:, 2])}")
        print(f"   hand rel. handle when the drawer starts to move: dx {m(rp[:, 0])} dz {m(rp[:, 2])}")
    z = np.array([r["rel"][2] for r in rows]); x = np.array([r["rel"][0] for r in rows]); pk = np.array([r["peak"] for r in rows])
    for lo, hi in ((-9, 0.0), (0.0, 0.005), (0.005, 0.01), (0.01, 9)):
        s = (z >= lo) & (z < hi)
        print(f"   dz in [{lo * 100 if lo > -9 else '-inf'}, {hi * 100 if hi < 9 else 'inf'}) cm: n {int(s.sum())}, full pull {int((pk[s] >= full).sum())}")
