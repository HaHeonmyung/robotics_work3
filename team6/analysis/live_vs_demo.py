"""Compare the live first-chunk predictions (live_first_chunk.py) with the layout: predicted left-hand position at step 45 against the
soup can, for training seeds (< 100000) and evaluation seeds; for training seeds also against the demo's own action."""
import glob, json, sys
import numpy as np
f = sys.argv[1]; T = sys.argv[2] if len(sys.argv) > 2 else "T10"; obj = sys.argv[3] if len(sys.argv) > 3 else "alphabet_soup"
d = np.load(f, allow_pickle=True); seeds = d["seeds"]; ch = d["chunks"]; objs = json.loads(str(d["objects"]))
Q = []; P = []; demo = {}
for e in sorted(glob.glob(f"/home/cai/datasets/vla_lab/{T}/oracle_raw/episode-*")):
    t = np.load(e + "/trajectory.npz", allow_pickle=True)
    g = np.abs(t["action"][:, 15]); c = int(np.where(g < 0.5 * g.max())[0][0])
    sl = slice(max(c - 12, 0), c + 1)
    Q.append(t["observation.state"][sl, 0:14:2]); P.append(t["observation.ee_pose"][sl, 0:3])
    s = json.load(open(e + "/initial_state.json"))["layout"]["seed"]
    demo[int(s)] = dict(c=c, q=t["action"][c, 0:14:2], state0=t["observation.state"][0])
Q = np.concatenate(Q); P = np.concatenate(P); W = np.linalg.lstsq(np.c_[Q, np.ones(len(Q))], P, rcond=None)[0]
def m(a):
    a = np.array(a, float)
    if not len(a): return "-"
    return f"{np.median(a):+.2f} [{np.percentile(a, 25):+.2f}, {np.percentile(a, 75):+.2f}]"
for name, sel in (("training seeds", seeds < 100000), ("evaluation seeds", seeds >= 100000)):
    R = []; Dm = []; cl = []; H = []; C = []
    for i in np.where(sel)[0]:
        out = ch[i]; can = np.array(objs[i][obj])[:2]
        k = 45
        hp = np.r_[out[k, 7:14], 1.0] @ W
        R.append((hp[:2] - can) * 100); H.append(hp[:2]); C.append(can)
        pc = np.where(out[:, 15] < 0.5)[0]; cl.append(int(pc[0]) if len(pc) else -1)
        if int(seeds[i]) in demo:
            dm = demo[int(seeds[i])]; Dm.append((hp - np.r_[dm["q"], 1.0] @ W) * 100)
    R = np.array(R); H = np.array(H); C = np.array(C)
    print(f"{name} (n {len(R)}): predicted hand at step 45 minus can (cm): x {m(R[:, 0])} y {m(R[:, 1])} | predicted close step {m([c for c in cl if c >= 0])} (none {sum(c < 0 for c in cl)})")
    for k, n in ((0, "x"), (1, "y")):
        s, b = np.polyfit(C[:, k], H[:, k], 1); print(f"    hand_{n} = {s:+.2f} * can_{n} ; corr {np.corrcoef(C[:, k], H[:, k])[0, 1]:+.2f}")
    if Dm:
        Dm = np.array(Dm); print(f"    predicted minus the demo's own target at its close step (cm): x {m(Dm[:, 0])} y {m(Dm[:, 1])} z {m(Dm[:, 2])}")
