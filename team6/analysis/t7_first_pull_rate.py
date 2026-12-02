"""T7 per evaluation run: successes, and how many first command-closures at the handle take the drawer to >= 15 cm."""
import glob, json, sys
import numpy as np
RUNS = sys.argv[1:] or ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2", "eval_t4pull19_rep1", "eval_t4pull19_rep2",
                        "eval_vlm_train_rep1", "eval_vlm_train_rep2", "eval_t9panel_rep1", "eval_t9panel_rep2"]
J = "StorageFurniture136_Drawer001_joint"
for run in RUNS:
    n = ok = full = 0; dz = []
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T7/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]; a = d["actions"]
        j = np.array([r[J] for r in tr]); tcp = np.array([r["tcp_left"] for r in tr]); h = np.array(json.loads(str(d["landmarks"]))["handle"])
        n += 1; ok += bool(d["success"])
        c = np.where(a[:, 15] < 0.5)[0]
        if not len(c): continue
        t0 = int(c[0]); later = np.where(a[t0:, 15] >= 0.5)[0]; t1 = min(t0 + int(later[0]) if len(later) else len(j) - 1, len(j) - 1)
        full += j[t0:t1 + 1].max() >= 0.15; dz.append(tcp[t0, 2] - h[2])
    print(f"{run:24s} T7 success {ok}/{n} | first pull >= 15 cm: {full}/{n} | hand height above handle at close command, median {np.median(dz) * 100:+.2f} cm")
