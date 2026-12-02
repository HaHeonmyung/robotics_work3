"""T7: how does the first pull end? Slip (hand keeps moving back with closed gripper, drawer stays) or early release (gripper opens short)?"""
import glob
import json
import sys

import numpy as np

RUNS = sys.argv[1:] or ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]
J = "StorageFurniture136_Drawer001_joint"


def m(a, s=100):
    a = np.array(a, float)
    return f"{np.median(a) * s:+.1f} [{np.percentile(a, 25) * s:+.1f}, {np.percentile(a, 75) * s:+.1f}]" if len(a) else "-"


rows = []
for run in RUNS:
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T7/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True)
        tr = [json.loads(s) for s in d["trace"]]
        j = np.array([r[J] for r in tr]); op = np.array([r["open_left"] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr])
        lm = json.loads(str(d["landmarks"]))
        cl = np.where(op < 0.5)[0]
        if not len(cl):
            rows.append(dict(ok=bool(d["success"]), kind="never closed", peak=j.max())); continue
        t0 = int(cl[0]); later = np.where(op[t0:] > 0.5)[0]; t1 = t0 + int(later[0]) if len(later) else len(op) - 1
        hand = tcp[t0, 0] - tcp[t0:t1 + 1, 0].min()         # hand travel back during the first closure
        dj = j[t1] - j[t0]                                    # drawer travel during the first closure
        # slip: step from which the drawer no longer follows (drawer within 5 mm of its value at release) while the hand goes on
        stop = t0 + int(np.where(j[t0:t1 + 1] >= j[t1] - 0.005)[0][0])
        after = tcp[stop, 0] - tcp[stop:t1 + 1, 0].min()     # hand travel after the drawer stopped
        nclose = int(np.sum((op[1:] < 0.5) & (op[:-1] >= 0.5)))
        rows.append(dict(ok=bool(d["success"]), kind="", peak=j.max(), hand=hand, dj=dj, after=after, t0=t0, t1=t1, dur=t1 - t0, nclose=nclose,
                         dz0=tcp[t0, 2] - lm.get("handle", [0, 0, tcp[t0, 2]])[2] if "handle" in lm else np.nan,
                         dx0=tcp[t0, 0] - lm["handle"][0] if "handle" in lm else np.nan, dy0=tcp[t0, 1] - lm["handle"][1] if "handle" in lm else np.nan,
                         zrise=tcp[t0:t1 + 1, 2].max() - tcp[t0, 2], jend=j[-1], j1=j[t1]))
print("episodes", len(rows), "success", sum(r["ok"] for r in rows), "| landmarks keys:", list(lm))
R = [r for r in rows if r["kind"] == ""]
full = [r for r in R if r["j1"] >= 0.17]; short = [r for r in R if r["j1"] < 0.17]
print(f"first closure: drawer at release >= 17 cm: {len(full)} (success {sum(r['ok'] for r in full)}) | < 17 cm: {len(short)} (success {sum(r['ok'] for r in short)})")
for name, G in (("full", full), ("short", short)):
    print(f" {name}: hand travel {m([r['hand'] for r in G])} drawer travel {m([r['dj'] for r in G])} hand travel after drawer stopped {m([r['after'] for r in G])} "
          f"closure steps {m([r['dur'] for r in G], 1)} closures/episode {m([r['nclose'] for r in G], 1)}")
    print(f"   hand at closure rel. handle (cm): dx {m([r['dx0'] for r in G])} dy {m([r['dy0'] for r in G])} dz {m([r['dz0'] for r in G])} | hand z rise during pull {m([r['zrise'] for r in G])}")
# split the short ones
slip = [r for r in short if r["after"] >= 0.03]; early = [r for r in short if r["after"] < 0.03]
print(f"short: slip (hand goes on >= 3 cm after the drawer stopped) {len(slip)} | early release (hand stops with the drawer) {len(early)}")
for name, G in (("slip", slip), ("early", early)):
    if G:
        print(f" {name}: drawer at release {m([r['j1'] for r in G])} hand travel {m([r['hand'] for r in G])} after-stop {m([r['after'] for r in G])} dz at closure {m([r['dz0'] for r in G])} dx {m([r['dx0'] for r in G])} "
              f"final drawer {m([r['jend'] for r in G])} peak {m([r['peak'] for r in G])} success {sum(r['ok'] for r in G)}")
h = np.histogram([r["j1"] * 100 for r in R], bins=[-1, 1, 4, 7, 11, 15, 19, 24])[0].tolist()
print("drawer opening at first release, bins [<1,1-4,4-7,7-11,11-15,15-19,19+] cm:", h)
print("success by peak >= 6.9 cm:", sum(r["ok"] for r in rows if r["peak"] >= 0.069), "/", sum(1 for r in rows if r["peak"] >= 0.069))
