"""T10: which arm moves in the first 45 steps? Demonstrations move only the left arm (soup first); the right arm waits at READY."""
import glob, json, sys
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=220)
RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2", "eval_t9panel_rep1", "eval_t9panel_rep2", "eval_t7dz6_rep1", "eval_t7dz6_rep2"]
def m(a):
    a = np.array(a, float); return f"{np.median(a):.1f} [{np.percentile(a, 25):.1f}, {np.percentile(a, 75):.1f}]"
D = []
for e in sorted(glob.glob("/home/cai/datasets/vla_lab/T10/oracle_raw/episode-*")):
    ee = np.load(e + "/trajectory.npz", allow_pickle=True)["observation.ee_pose"]
    D.append([np.linalg.norm(ee[45, 0:3] - ee[0, 0:3]) * 100, np.linalg.norm(ee[45, 7:10] - ee[0, 7:10]) * 100, np.abs(ee[:120, 7:10] - ee[0, 7:10]).max() * 100])
D = np.array(D); print("demos: hand travel by step 45 (cm) left", m(D[:, 0]), "right", m(D[:, 1]), "| right max move in the first 120 steps", m(D[:, 2]))
for run in RUNS:
    L = []; Rr = []; ok = []; lifted = []; first = []
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T10/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]
        if len(tr) < 46: continue
        tl = np.array([r["tcp_left"] for r in tr]); trr = np.array([r["tcp_right"] for r in tr])
        L.append(np.linalg.norm(tl[45] - tl[0]) * 100); Rr.append(np.linalg.norm(trr[45] - trr[0]) * 100); ok.append(bool(d["success"]))
        s = np.array([r["alphabet_soup"] for r in tr])[:, 2]; lifted.append(s.max() - s[0] >= 0.03)
    L = np.array(L); Rr = np.array(Rr); lifted = np.array(lifted)
    both = (Rr > 3) & (L > 3); ronly = (Rr > 3) & (L <= 3); lonly = (Rr <= 3) & (L > 3)
    print(f"{run:22s} n {len(L)} | by step 45 left travel {m(L)} right travel {m(Rr)} | left only {lonly.sum()} (soup lifted {lifted[lonly].sum()}), both arms {both.sum()} (lifted {lifted[both].sum()}), right only {ronly.sum()}, neither {(~(both | ronly | lonly)).sum()}")
