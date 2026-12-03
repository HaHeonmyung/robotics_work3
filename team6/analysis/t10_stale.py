"""Does the first chunk aim at the current layout or at something else (previous episode's layout, a fixed point)?
Left hand xy at step 45 regressed on the object's initial xy of the same episode and of the previous episode (episodes run in seed order)."""
import glob, json, sys
import numpy as np
RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]
for T, obj in (("T10", "alphabet_soup"), ("T3", "ketchup"), ("T1", "bowl"), ("T9", "bowl"), ("T2", "bowl")):
    H = []; C = []; Pv = []; Pe = []
    for run in RUNS:
        prev = None; prev_end = None
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]
            if obj not in tr[0] or len(tr) < 46:
                prev = None; continue
            c0 = np.array(tr[0][obj])[:2]; h = np.array(tr[45]["tcp_left"])[:2]; ce = np.array(tr[-1][obj])[:2]
            if prev is not None:
                H.append(h); C.append(c0); Pv.append(prev); Pe.append(prev_end)
            prev = c0; prev_end = ce
    if not H:
        print(T, "no data (keys:", list(tr[0])[:6], ")"); continue
    H = np.array(H); C = np.array(C); Pv = np.array(Pv); Pe = np.array(Pe)
    out = [f"{T} n {len(H)}: hand at step 45 mean {np.round(H.mean(0), 3).tolist()} std(cm) {np.round(H.std(0) * 100, 2).tolist()} | object mean {np.round(C.mean(0), 3).tolist()} std(cm) {np.round(C.std(0) * 100, 2).tolist()}"]
    for k, n in ((0, "x"), (1, "y")):
        X = np.c_[C[:, k], Pv[:, k], np.ones(len(H))]
        w = np.linalg.lstsq(X, H[:, k], rcond=None)[0]
        out.append(f"hand_{n} = {w[0]:+.2f}*current {w[1]:+.2f}*previous | corr current {np.corrcoef(H[:, k], C[:, k])[0, 1]:+.2f} previous {np.corrcoef(H[:, k], Pv[:, k])[0, 1]:+.2f} prev-final {np.corrcoef(H[:, k], Pe[:, k])[0, 1]:+.2f}")
    print("\n   ".join(out))
