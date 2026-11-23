"""Final joint values of the saved oracle demos vs the success threshold, and policy peak/end values."""
import glob
import json

import numpy as np


def q(a):
    a = np.array(a, float)
    return f"n={len(a)} med={np.median(a):.3f} min={a.min():.3f} max={a.max():.3f}"


def find(d, key):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == key:
                return v
            r = find(v, key)
            if r is not None:
                return r
    return None


SPEC = [("T4", "StorageFurniture136_Drawer001_joint", 0.5 * 0.2296), ("T7", "StorageFurniture136_Drawer001_joint", 0.3 * 0.2296),
        ("T5", "microjoint", 0.6 * np.pi / 2), ("T9", "StorageFurniture136_Drawer003_joint", 0.005 * 0.2296)]
for T, joint, need in SPEC:
    vals = []
    for line in open(f"/home/cai/datasets/vla_lab/{T}/oracle_raw/oracle_attempts.jsonl"):
        a = json.loads(line)
        if a.get("saved"):
            v = find(a.get("final_state", {}), joint)
            if v is not None:
                vals.append(v)
    print(f"\n{T} {joint} need {need:.4f}")
    print("  oracle demo final:", q(vals), " margin over need (median):", f"{np.median(vals) - need:+.4f}")
    for run in ["eval_smolvla_t1_t10", "eval_baseline_rep2"]:
        peak, end, ok = [], [], []
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True)
            j = np.array([json.loads(s).get(joint, 0.0) for s in d["trace"]])
            peak.append(j.max()); end.append(j[-1]); ok.append(bool(d["success"]))
        peak, end, ok = np.array(peak), np.array(end), np.array(ok)
        if T == "T9":
            print(f"  {run}: success {ok.sum()}/50; fail end (remaining gap): {q(end[~ok]) if (~ok).any() else '-'}")
            continue
        f = ~ok
        print(f"  {run}: success {ok.sum()}/50 | all episodes peak {q(peak)} | end {q(end)}")
        print(f"     fails: peak>=need {int((peak[f] >= need).sum())}/{int(f.sum())}, end within 10% below need {int(((end[f] < need) & (end[f] >= 0.9 * need)).sum())}, "
              f"peak-end drop median {np.median(peak[f] - end[f]):.4f} (success episodes: {np.median(peak[ok] - end[ok]) if ok.any() else float('nan'):.4f})")
