"""T5: how far does the hand travel during the push, policy vs oracle demo, and when does the door move."""
import glob
import json

import numpy as np

d0 = sorted(glob.glob("/home/cai/datasets/vla_lab/T5/oracle_raw/episode-*/trajectory.npz"))[0]
z = np.load(d0, allow_pickle=True)
print("demo trajectory.npz keys:", {k: z[k].shape for k in z.files})
ep = json.load(open(d0.replace("trajectory.npz", "episode.json")))
print("episode.json keys:", list(ep.keys())[:30])

# demo actions (right arm = first 7?) from the first 5 demos: joint target range per joint
acts = []
for f in sorted(glob.glob("/home/cai/datasets/vla_lab/T5/oracle_raw/episode-*/trajectory.npz"))[:50]:
    zz = np.load(f, allow_pickle=True)
    key = "action" if "action" in zz.files else [k for k in zz.files if "action" in k][0]
    acts.append(zz[key])
print("demo action shape:", acts[0].shape)
demo_min = np.array([a.min(0) for a in acts]); demo_max = np.array([a.max(0) for a in acts])
print("demo  per-dim min (median over demos):", np.round(np.median(demo_min, 0), 2))
print("demo  per-dim max (median over demos):", np.round(np.median(demo_max, 0), 2))

for run in ["eval_smolvla_t1_t10", "eval_baseline_rep2"]:
    S, F = [], []
    for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T5/episode_seed*.npz")):
        d = np.load(f, allow_pickle=True)
        tr = [json.loads(s) for s in d["trace"]]
        j = np.array([r["microjoint"] for r in tr]); a = d["actions"]
        tcp = np.array([r["tcp_right"] for r in tr])
        row = dict(jend=j[-1], amin=a[:420].min(0), amax=a[:420].max(0), j150=j[min(150, len(j) - 1)], j250=j[min(250, len(j) - 1)],
                   ymax=tcp[:, 1].max(), ymin=tcp[:, 1].min(), xmax=tcp[:, 0].max(), xmin=tcp[:, 0].min())
        (S if bool(d["success"]) else F).append(row)
    for name, R in (("success", S), ("fail", F)):
        print(f"{run} {name} n={len(R)}: jend med {np.median([r['jend'] for r in R]):.2f}, j@150 {np.median([r['j150'] for r in R]):.2f}, j@250 {np.median([r['j250'] for r in R]):.2f}")
        print("   action min med:", np.round(np.median([r["amin"] for r in R], 0), 2))
        print("   action max med:", np.round(np.median([r["amax"] for r in R], 0), 2))
        print(f"   tcp_right x[{np.median([r['xmin'] for r in R]):.3f},{np.median([r['xmax'] for r in R]):.3f}] y[{np.median([r['ymin'] for r in R]):.3f},{np.median([r['ymax'] for r in R]):.3f}]")
