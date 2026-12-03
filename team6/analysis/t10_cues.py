"""T10: which object positions does the left hand's reach (xy at step 45) follow? Evaluation episodes; and the layout statistics of
evaluation seeds against training demos (are positions correlated between objects?)."""
import glob, json
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
RUNS = ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]
names = ["alphabet_soup", "tomato_sauce", "basket"]
H = []; X = []
for run in RUNS:
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T10/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]
        if len(tr) < 46: continue
        H.append(np.array(tr[45]["tcp_left"])[:2]); X.append(np.concatenate([np.array(tr[0][n])[:2] for n in names]))
H = np.array(H); X = np.array(X)
cols = [f"{n[:6]}_{a}" for n in names for a in "xy"]
A = np.c_[X - X.mean(0), np.ones(len(X))]
for k, n in ((0, "hand_x"), (1, "hand_y")):
    w = np.linalg.lstsq(A, H[:, k], rcond=None)[0]
    r2 = 1 - ((A @ w - H[:, k]) ** 2).sum() / ((H[:, k] - H[:, k].mean()) ** 2).sum()
    print(n, "=", " ".join(f"{c}:{v:+.2f}" for c, v in zip(cols, w[:-1])), f"| R2 {r2:.2f} | corr with each:", np.round([np.corrcoef(H[:, k], X[:, i])[0, 1] for i in range(6)], 2).tolist())
print("eval layout: mean", X.mean(0), "std(cm)", X.std(0) * 100)
print("eval layout correlation matrix (soup_x, soup_y, tom_x, tom_y, bas_x, bas_y):\n", np.corrcoef(X.T))
D = []
for ep in sorted(glob.glob("/home/cai/datasets/vla_lab/T10/oracle_raw/episode-*")):
    o = json.load(open(ep + "/initial_state.json"))["layout"]["objects_robot_frame"]
    D.append([o[n][a] for n in names for a in "xy"])
D = np.array(D)
print("demo layout: mean", D.mean(0), "std(cm)", D.std(0) * 100)
print("demo layout correlation matrix:\n", np.corrcoef(D.T))
print("eval seeds per run are the same 50 layouts:", np.allclose(X[:50], X[50:100]) if len(X) >= 100 else "n/a")
