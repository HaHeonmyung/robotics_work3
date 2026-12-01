"""T7 drawer peak opening and hand pull per model, next to the T4 numbers of the same model (is T7 pulling like T4?)."""
import glob
import json

import numpy as np

MODELS = {"A baseline": ["eval_smolvla_t1_t10", "eval_baseline_rep2"], "A' retrain": ["eval_base_rerun_rep1", "eval_base_rerun_rep2"],
          "B T4 pull 0.19": ["eval_t4pull19_rep1", "eval_t4pull19_rep2"], "C VLM trained": ["eval_vlm_train_rep1", "eval_vlm_train_rep2"]}
J = "StorageFurniture136_Drawer001_joint"
print("demo: T4 hand pull 14.0cm (B: 19.0cm) -> drawer final 12.9cm (B: 17.9cm); T7 hand pull 22.5cm -> drawer final 19.3cm; T7 needs 6.9cm, T4 11.5cm")
for name, runs in MODELS.items():
    out = [f"{name:16s}"]
    for T in ("T4", "T7"):
        pk, hp, ok, hist = [], [], [], []
        for run in runs:
            for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
                d = np.load(f, allow_pickle=True)
                tr = [json.loads(s) for s in d["trace"]]
                j = np.array([r[J] for r in tr]); op = np.array([r["open_left"] for r in tr]); x = np.array([r["tcp_left"][0] for r in tr])
                pk.append(j.max()); ok.append(bool(d["success"]))
                cl = np.where(op < 0.5)[0]
                if len(cl):
                    t0 = cl[0]; later = np.where(op[t0:] > 0.5)[0]; t1 = t0 + later[0] if len(later) else len(op) - 1
                    hp.append(x[t0] - x[t0:t1 + 1].min())
        pk = np.array(pk) * 100
        h = np.histogram(pk, bins=[0, 7, 11, 15, 19, 24])[0].tolist()
        out.append(f"{T}: success {sum(ok)}/{len(ok)} | drawer peak med {np.median(pk):.1f}cm, bins[0-7,7-11,11-15,15-19,19+] {h} | first-grip hand pull med {np.median(hp) * 100:.1f}cm")
    print("  ||  ".join(out))
