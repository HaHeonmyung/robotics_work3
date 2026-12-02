"""Demonstrations of every task: where each hand is at its first close command (robot frame) and at step 50 (end of the first action chunk)."""
import glob
import numpy as np
np.set_printoptions(precision=3, suppress=True)
for T in range(1, 11):
    L = []; R = []; L50 = []; R50 = []; cl = []; cr = []
    for ep in sorted(glob.glob(f"/home/cai/datasets/vla_lab/T{T}/oracle_raw/episode-*")):
        t = np.load(ep + "/trajectory.npz", allow_pickle=True); ee = t["observation.ee_pose"]; a = t["action"]
        gl = np.abs(a[:, 15]); gr = np.abs(a[:, 14])
        L50.append(ee[50, 0:3]); R50.append(ee[50, 7:10])
        c = np.where(gl < 0.5 * gl.max())[0]
        if len(c) and gl.max() > 0.01: L.append(ee[c[0], 0:3]); cl.append(c[0])
        c = np.where(gr < 0.5 * gr.max())[0]
        if len(c) and gr.max() > 0.01: R.append(ee[c[0], 7:10]); cr.append(c[0])
    s = f"T{T}: "
    if L: s += f"left closes n {len(L)} step {int(np.median(cl))} at {np.mean(L, 0)} std {np.std(L, 0)} | "
    if R: s += f"right closes n {len(R)} step {int(np.median(cr))} at {np.mean(R, 0)} std {np.std(R, 0)} | "
    s += f"at step 50 left {np.mean(L50, 0)} right {np.mean(R50, 0)}"
    print(s)
