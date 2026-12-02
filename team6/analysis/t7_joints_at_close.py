"""T7: left-arm joint targets at the close command and 12 steps into the closure: evaluation (full / short first pull) against demonstrations."""
import glob, json
import numpy as np
RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]
J = "StorageFurniture136_Drawer001_joint"
G = {"full": [], "short": []}; G2 = {"full": [], "short": []}
for run in RUNS:
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T7/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]; a = d["actions"]
        j = np.array([r[J] for r in tr])
        c = np.where(a[:, 15] < 0.5)[0]
        if not len(c): continue
        t0 = int(c[0]); later = np.where(a[t0:, 15] >= 0.5)[0]; t1 = min(t0 + int(later[0]) if len(later) else len(j) - 1, len(j) - 1)
        k = "full" if j[t0:t1 + 1].max() >= 0.19 else "short"
        G[k].append(a[t0, 7:14]); G2[k].append(a[min(t0 + 18, len(a) - 1), 7:14])
D = []; D2 = []
for ep in sorted(glob.glob("/home/cai/datasets/vla_lab/T7/oracle_raw/episode-*")):
    t = np.load(ep + "/trajectory.npz", allow_pickle=True); act = t["action"]; g = act[:, 15]
    c = int(np.where(g < 0.5 * g.max())[0][0]); D.append(act[c, 0:14:2]); D2.append(act[c + 18, 0:14:2])
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.array(D); print("demo  at close:", D.mean(0), "std", D.std(0).max().round(4))
for k in G:
    Q = np.array(G[k]); print(f"{k:5s} n {len(Q)} at close:", Q.mean(0), "| minus demo:", Q.mean(0) - D.mean(0), "| std", Q.std(0))
print("demo  +18 steps:", np.array(D2).mean(0))
for k in G2:
    Q = np.array(G2[k]); print(f"{k:5s} +18 steps  :", Q.mean(0), "| minus demo:", Q.mean(0) - np.array(D2).mean(0))
