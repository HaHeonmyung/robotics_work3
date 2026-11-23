"""Hand-to-object xy error against the demonstrated approach, as a function of the step, for n_action_steps 50 and 10.
Reference: the mean over oracle demos of (left TCP xy - object initial xy) at each step. Error = |policy (TCP - object) - reference| at the
same step. Also the across-episode slope of hand y on object y at each step (1 = follows the placement)."""
import glob
import json

import numpy as np

STEPS = [10, 20, 30, 40, 45, 50, 55, 60, 70]
for T, obj in [("T1", "bowl"), ("T9", "bowl"), ("T3", "ketchup"), ("T10", "alphabet_soup")]:
    ref = []
    for ep in sorted(glob.glob(f"/home/cai/datasets/vla_lab/{T}/oracle_raw/episode-*")):
        z = np.load(ep + "/trajectory.npz", allow_pickle=True)
        lay = json.load(open(ep + "/initial_state.json"))["layout"]["objects_robot_frame"]
        ee = z["observation.ee_pose"][:90, :2]
        ref.append(ee - np.array([lay[obj]["x"], lay[obj]["y"]]))
    ref = np.mean(ref, 0); spread = np.std([r for r in ref], 0)
    print(f"\n{T} ({obj}) step:            " + "  ".join(f"{s:5d}" for s in STEPS))
    for label, runs in (("n_action_steps 50", ["eval_smolvla_t1_t10", "eval_baseline_rep2"]), ("n_action_steps 10", ["eval_nas10"])):
        E, X, Y = [], [], []
        for run in runs:
            for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
                d = np.load(f, allow_pickle=True)
                tr = [json.loads(s) for s in d["trace"][:90]]
                if len(tr) < 90:
                    continue
                tcp = np.array([r["tcp_left"][:2] for r in tr]); p0 = np.array(tr[0][obj][:2])
                E.append(np.linalg.norm((tcp - p0) - ref, axis=1)); X.append(p0); Y.append(tcp)
        E, X, Y = np.array(E), np.array(X), np.array(Y)
        print(f"  {label}  err med cm : " + "  ".join(f"{np.median(E[:, s]) * 100:5.1f}" for s in STEPS))
        sl = [np.polyfit(X[:, 1], Y[:, s, 1], 1)[0] for s in STEPS]; sx = [np.polyfit(X[:, 0], Y[:, s, 0], 1)[0] for s in STEPS]
        print(f"  {label}  slope y    : " + "  ".join(f"{v:5.2f}" for v in sl))
        print(f"  {label}  slope x    : " + "  ".join(f"{v:5.2f}" for v in sx))
