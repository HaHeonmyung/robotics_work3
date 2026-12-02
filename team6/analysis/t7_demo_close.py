import glob, numpy as np
h = np.array([0.5804, 0.18, 0.9874])
for ep in sorted(glob.glob("/home/cai/datasets/vla_lab/T7/oracle_raw/episode-*"))[:2]:
    t = np.load(ep + "/trajectory.npz", allow_pickle=True); ee = t["observation.ee_pose"][:, :3]; g = t["action"][:, 15]; st = t["observation.state"]
    c = int(np.where(g < 0.5 * g.max())[0][0])
    print("close step", c, "state dims", st.shape)
    for k in range(c - 30, c + 60, 6):
        print(k, np.round((ee[k] - h) * 100, 2).tolist(), "grip cmd %.3f" % g[k], "grip state", np.round(st[k, 14:], 3).tolist())
