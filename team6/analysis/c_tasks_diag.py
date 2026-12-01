"""Member C tasks (T7, T9, T10): where do the episodes break? Uses the four baseline-condition evaluations (A and A')."""
import glob
import json
from collections import Counter

import numpy as np

RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]


def eps(T):
    for run in RUNS:
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True)
            yield bool(d["success"]), [json.loads(s) for s in d["trace"]], d["actions"]


def q(a, s=100, u="cm"):
    a = np.array(a, float)
    return f"n={len(a)} med {np.median(a) * s:.1f}{u} [q25 {np.percentile(a, 25) * s:.1f}, q75 {np.percentile(a, 75) * s:.1f}]" if len(a) else "n=0"


# ---------------- T7: drawer001 need 0.0689; bowl into drawer
J = "StorageFurniture136_Drawer001_joint"; need = 0.3 * 0.2296
cat = Counter(); drop_when = []; rows = []
for ok, tr, a in eps("T7"):
    j = np.array([r[J] for r in tr]); op = np.array([r["open_left"] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr]); b = np.array([r["bowl"] for r in tr])
    lifted = b[:, 2].max() - b[0, 2] >= 0.03
    peak = j.max(); kpk = int(j.argmax()); end = j[-1]
    if ok: c = "success"
    elif peak < need: c = "drawer never opened enough"
    elif end < need and not lifted: c = "drawer opened, pushed back, bowl not lifted"
    elif end < need and lifted: c = "drawer opened, bowl lifted, drawer pushed back"
    elif not lifted: c = "drawer stays open, bowl not lifted"
    else: c = "drawer open + bowl lifted, bowl not inside / not released"
    cat[c] += 1
    if not ok and peak >= need and end < need:
        dj = np.diff(j); k = int(np.argmin(dj[kpk:]) + kpk) if kpk < len(dj) else kpk
        # the step where the drawer first falls below need after the peak
        below = np.where(j[kpk:] < need)[0]; kb = kpk + (below[0] if len(below) else 0)
        drop_when.append(dict(kpk=kpk, kb=kb, tcp=tcp[kb], open=op[kb], bowl_lift=b[kb, 2] - b[0, 2], dist_handle=None, peak=peak, end=end))
    rows.append(dict(ok=ok, peak=peak, end=end, lifted=lifted))
print("===== T7 (200 episodes)"); [print(f"  {v:3d}  {k}") for k, v in cat.most_common()]
print("  peak opening, all:", q([r["peak"] for r in rows]), "| success:", q([r["peak"] for r in rows if r["ok"]]), "| demo final 19.3cm, need 6.9cm")
if drop_when:
    print(f"  drawer pushed back below need in {len(drop_when)} failures: step of crossing {q([d['kb'] for d in drop_when], 1, '')}, peak step {q([d['kpk'] for d in drop_when], 1, '')}")
    print("    left TCP at that moment x", q([d["tcp"][0] for d in drop_when]), "z", q([d["tcp"][2] for d in drop_when]), "| gripper open frac", q([d["open"] for d in drop_when], 1, ""), "| bowl lifted by", q([d["bowl_lift"] for d in drop_when]))

# ---------------- T9: bowl into bottom drawer then close; need joint <= 0.00115
J = "StorageFurniture136_Drawer003_joint"; need = 0.005 * 0.2296
cat = Counter(); gaps = []; start = []; minj = []
for ok, tr, a in eps("T9"):
    j = np.array([r[J] for r in tr]); b = np.array([r["bowl"] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr])
    lifted = b[:, 2].max() - b[0, 2] >= 0.03
    start.append(j[0]); moved = j[0] - j.min()
    if ok: c = "success"
    elif not lifted: c = "bowl not lifted"
    elif j[-1] > need and moved < 0.02: c = "bowl lifted, drawer never pushed"
    elif j[-1] > need: c = "bowl lifted, drawer pushed but not closed"; gaps.append(j[-1]); minj.append(j.min())
    else: c = "drawer closed, bowl not inside / other"
    cat[c] += 1
print("\n===== T9 (200 episodes)"); [print(f"  {v:3d}  {k}") for k, v in cat.most_common()]
print("  drawer initial opening:", q(start), "| remaining gap when pushed but not closed:", q(gaps), "| smallest gap reached in those:", q(minj))

# ---------------- T10: two cans, left then right
cat = Counter(); L, R_ = [], []
for ok, tr, a in eps("T10"):
    s = np.array([r["alphabet_soup"] for r in tr]); t = np.array([r["tomato_sauce"] for r in tr])
    opl = np.array([r["open_left"] for r in tr]); opr = np.array([r["open_right"] for r in tr]); tl = np.array([r["tcp_left"] for r in tr]); trr = np.array([r["tcp_right"] for r in tr])
    sl = s[:, 2].max() - s[0, 2] >= 0.03; tlift = t[:, 2].max() - t[0, 2] >= 0.03
    cat[f"soup lifted={sl}, tomato lifted={tlift}, success={ok}"] += 1
    cl = np.where(opl < 0.5)[0]; cr = np.where(opr < 0.5)[0]
    if len(cl): L.append(np.r_[tl[cl[0]] - s[cl[0]], cl[0]])
    if len(cr): R_.append(np.r_[trr[cr[0]] - t[cr[0]], cr[0]])
print("\n===== T10 (200 episodes)"); [print(f"  {v:3d}  {k}") for k, v in cat.most_common()]
L, R_ = np.array(L), np.array(R_)
for name, M in (("left hand - soup at first left closure", L), ("right hand - tomato at first right closure", R_)):
    print(f"  {name}: n={len(M)} dx med {np.median(M[:, 0]) * 100:+.1f} sd {M[:, 0].std() * 100:.1f} | dy med {np.median(M[:, 1]) * 100:+.1f} sd {M[:, 1].std() * 100:.1f} | dz med {np.median(M[:, 2]) * 100:+.1f} | step med {np.median(M[:, 3]):.0f}")
