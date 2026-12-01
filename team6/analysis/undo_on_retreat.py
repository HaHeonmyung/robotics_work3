"""T9 and T7: the goal state is reached and then undone. What is the hand doing when the drawer starts to move back?"""
import glob
import json

import numpy as np

RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]


def eps(T):
    for run in RUNS:
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True)
            yield bool(d["success"]), [json.loads(s) for s in d["trace"]], f


def m(a, s=100):
    a = np.array(a, float)
    return f"{np.median(a) * s:+.1f} [{np.percentile(a, 25) * s:+.1f}, {np.percentile(a, 75) * s:+.1f}]"


# T9: joint 0 = closed. Episodes where the drawer got within 2 mm of closed and ended more than 1.15 mm open.
J = "StorageFurniture136_Drawer003_joint"; need = 0.005 * 0.2296
R = []; S = []; landm = None
for ok, tr, f in eps("T9"):
    j = np.array([r[J] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr]); op = np.array([r["open_left"] for r in tr])
    if landm is None:
        landm = json.loads(str(np.load(f, allow_pickle=True)["landmarks"]))
    if j.min() > 0.002:
        continue
    k0 = int(np.where(j <= 0.002)[0][0])            # first time (almost) closed
    if ok:
        S.append(dict(k0=k0, n=len(j), reopen=j[k0:].max()))
        continue
    if j[-1] <= need:
        continue
    grow = np.where(j[k0:] > 0.003)[0]
    if not len(grow):
        continue
    k1 = k0 + int(grow[0])                           # reopening starts
    a, b = max(k1 - 8, 0), min(k1 + 8, len(j) - 1)
    R.append(dict(k0=k0, k1=k1, dx=tcp[b, 0] - tcp[a, 0], dy=tcp[b, 1] - tcp[a, 1], dz=tcp[b, 2] - tcp[a, 2], z=tcp[k1, 2], x=tcp[k1, 0], y=tcp[k1, 1],
                  hold=k1 - k0, end=j[-1], op=op[k1], xmax=tcp[k0:k1 + 1, 0].max()))
print("T9 landmarks:", landm)
print(f"T9: closed then reopened and failed: {len(R)} | closed and succeeded: {len(S)} (max reopening in successes {m([s['reopen'] for s in S])} cm)")
if R:
    print("  step closed", m([r["k0"] for r in R], 1), "| reopening starts", m([r["k1"] for r in R], 1), "| steps in between", m([r["hold"] for r in R], 1), "| success episodes close at step", m([s["k0"] for s in S], 1))
    print("  hand motion over the 16 steps around the start of reopening (cm): dx", m([r["dx"] for r in R]), "dy", m([r["dy"] for r in R]), "dz", m([r["dz"] for r in R]))
    print("  hand at that moment: x", m([r["x"] for r in R]), "y", m([r["y"] for r in R]), "z", m([r["z"] for r in R]), "| gripper open frac", m([r["op"] for r in R], 1), "| final gap", m([r["end"] for r in R]))

# T7: joint grows when opening. Peak >= need and later falls below need.
J = "StorageFurniture136_Drawer001_joint"; need = 0.3 * 0.2296
R = []; S = []
for ok, tr, f in eps("T7"):
    j = np.array([r[J] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr]); op = np.array([r["open_left"] for r in tr]); b = np.array([r["bowl"] for r in tr])
    kpk = int(j.argmax())
    if ok:
        S.append(dict(peak=j.max(), end=j[-1], drop=j.max() - j[kpk:].min())); continue
    if j.max() < need or j[-1] >= need:
        continue
    fall = np.where(j[kpk:] < j.max() - 0.01)[0]
    if not len(fall):
        continue
    k1 = kpk + int(fall[0])                          # drawer has moved back by 1 cm
    a, c = max(k1 - 8, 0), min(k1 + 8, len(j) - 1)
    R.append(dict(k1=k1, n=len(j), dx=tcp[c, 0] - tcp[a, 0], dy=tcp[c, 1] - tcp[a, 1], dz=tcp[c, 2] - tcp[a, 2], x=tcp[k1, 0], y=tcp[k1, 1], z=tcp[k1, 2], op=op[k1],
                  peak=j.max(), end=j[-1], lifted=bool(b[:, 2].max() - b[0, 2] >= 0.03), bowl_held=bool(b[k1, 2] - b[0, 2] >= 0.03)))
print(f"\nT7: opened then pushed back and failed: {len(R)} (bowl had been lifted in {sum(r['lifted'] for r in R)}, bowl in the air at that moment in {sum(r['bowl_held'] for r in R)})")
print("  successes: peak", m([s["peak"] for s in S]), "end", m([s["end"] for s in S]), "moved back", m([s["drop"] for s in S]))
if R:
    print("  step when the drawer has moved back 1 cm", m([r["k1"] for r in R], 1), "of", m([r["n"] for r in R], 1), "| peak", m([r["peak"] for r in R]), "end", m([r["end"] for r in R]))
    print("  hand motion over 16 steps around it (cm): dx", m([r["dx"] for r in R]), "dy", m([r["dy"] for r in R]), "dz", m([r["dz"] for r in R]))
    print("  hand at that moment: x", m([r["x"] for r in R]), "y", m([r["y"] for r in R]), "z", m([r["z"] for r in R]), "| gripper open frac", m([r["op"] for r in R], 1))
    early = [r for r in R if r["k1"] < 300]; late = [r for r in R if r["k1"] >= 300]
    print(f"  moved back early (<step 300): {len(early)}, late: {len(late)}")
    for name, G in (("early", early), ("late", late)):
        if G:
            print(f"   {name}: step {m([r['k1'] for r in G], 1)} hand x {m([r['x'] for r in G])} z {m([r['z'] for r in G])} dx {m([r['dx'] for r in G])} dz {m([r['dz'] for r in G])} bowl in air {sum(r['bowl_held'] for r in G)}/{len(G)}")
