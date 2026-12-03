"""T10 evaluation: left hand relative to the soup can, gripper command and opening, steps 30-75; next to a demonstration."""
import glob, json, sys
import numpy as np
run = sys.argv[1] if len(sys.argv) > 1 else "eval_smolvla_t1_t10"
for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/T10/episode_seed*.npz"))[:5]:
    d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]; a = d["actions"]
    tcp = np.array([r["tcp_left"] for r in tr]); can = np.array([r["alphabet_soup"] for r in tr])[:, :3]; op = [r["open_left"] for r in tr]
    idx = list(range(30, 78, 3))
    print(f.split("/")[-1], "can0", np.round(can[0], 3).tolist())
    print("  step ", " ".join("%5d" % i for i in idx))
    for k, n in ((0, "dx"), (1, "dy")):
        print("  %s   " % n, " ".join("%5.1f" % ((tcp[i, k] - can[0, k]) * 100) for i in idx))
    print("  z    ", " ".join("%5.1f" % (tcp[i, 2] * 100) for i in idx))
    print("  cmd  ", " ".join("%5.2f" % a[i, 15] for i in idx))
    print("  open ", " ".join("%5.2f" % op[i] for i in idx))
    print("  canmv", " ".join("%5.1f" % (np.linalg.norm(can[i, :2] - can[0, :2]) * 100) for i in idx))
import os
ep = sorted(glob.glob("/home/cai/datasets/vla_lab/T10/oracle_raw/episode-*"))[0]
t = np.load(ep + "/trajectory.npz", allow_pickle=True); ee = t["observation.ee_pose"][:, :3]; g = t["action"][:, 15]
st = json.load(open(ep + "/initial_state.json"))["layout"]["objects_robot_frame"]["alphabet_soup"]
idx = list(range(30, 78, 3))
print("DEMO", os.path.basename(ep))
print("  step ", " ".join("%5d" % i for i in idx))
print("  dx   ", " ".join("%5.1f" % ((ee[i, 0] - st["x"]) * 100) for i in idx))
print("  dy   ", " ".join("%5.1f" % ((ee[i, 1] - st["y"]) * 100) for i in idx))
print("  z    ", " ".join("%5.1f" % (ee[i, 2] * 100) for i in idx))
print("  cmd  ", " ".join("%5.2f" % (g[i] / g.max()) for i in idx))
