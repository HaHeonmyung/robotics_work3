"""T10 (and T3): the left hand's travel from its start pose to where it first closes, demonstrations against evaluation.
Travel (a displacement) is compared, so a constant offset between the demo 'ee_pose' point and the evaluation 'tcp' point drops out."""
import glob
import json
import sys

import numpy as np

RUNS = sys.argv[1:] or ["eval_smolvla_t1_t10", "eval_baseline_rep2", "eval_base_rerun_rep1", "eval_base_rerun_rep2"]


def m(a, s=100):
    a = np.array(a, float)
    return f"{np.median(a) * s:+.1f} [{np.percentile(a, 25) * s:+.1f}, {np.percentile(a, 75) * s:+.1f}]" if len(a) else "-"


for T, obj_demo, obj_eval in (("T10", "alphabet_soup", "alphabet_soup"), ("T3", "ketchup", "ketchup")):
    D = []
    for ep in sorted(glob.glob(f"/home/cai/datasets/vla_lab/{T}/oracle_raw/episode-*")):
        t = np.load(ep + "/trajectory.npz", allow_pickle=True)
        ee = t["observation.ee_pose"]; act = t["action"]; g = act[:, 15]
        st = json.load(open(ep + "/initial_state.json"))
        objs = st["layout"]["objects_robot_frame"]
        if not D:
            print(T, "demo objects:", list(objs)[:8], "| ee_pose[0]:", np.round(ee[0], 3).tolist())
        o = objs[obj_demo]; o = np.array([o["x"], o["y"], 0.0])
        c = int(np.where(g < 0.5 * g.max())[0][0])
        # which 7-block of ee_pose is the left hand: the one that moves before the close
        blk = 0 if np.ptp(ee[:c + 1, 0:3], axis=0).sum() > np.ptp(ee[:c + 1, 7:10], axis=0).sum() else 7
        p = ee[:, blk:blk + 3]
        zmin = int(np.argmin(p[:c + 1, 2]))
        D.append(dict(c=c, disp=p[c] - p[0], obj=o, rel0=o - p[0], n=len(g), speed=np.linalg.norm(p[c] - p[max(c - 10, 0)]),
                      t_down=int(np.where(p[:c + 1, 2] < p[c, 2] + 0.01)[0][0]), xy_at_down=None))
    E = []
    for run in RUNS:
        for f in sorted(glob.glob(f"/home/cai/vla_lab_runs/{run}/{T}/episode_seed*.npz")):
            d = np.load(f, allow_pickle=True); tr = [json.loads(s) for s in d["trace"]]; a = d["actions"]
            tcp = np.array([r["tcp_left"] for r in tr]); o = np.array(tr[0][obj_eval])[:3]
            cc = np.where(a[:, 15] < 0.5)[0]
            if not len(cc):
                continue
            c = int(cc[0])
            ob = np.array([r[obj_eval] for r in tr])[:, :3]
            E.append(dict(c=c, disp=tcp[c] - tcp[0], obj=o, rel0=o - tcp[0], speed=np.linalg.norm(tcp[c] - tcp[max(c - 10, 0)]), ok=bool(d["success"]),
                          lifted=bool(ob[:, 2].max() - ob[0, 2] >= 0.03), start=tcp[0], t_down=int(np.where(tcp[:c + 1, 2] < tcp[c, 2] + 0.01)[0][0])))
    print(f"{T}: demos {len(D)}, eval episodes with a left close {len(E)} (lifted {sum(e['lifted'] for e in E)})")
    for name, G in (("demo", D), ("eval", E)):
        disp = np.array([g["disp"] for g in G]); rel0 = np.array([g["rel0"] for g in G])
        print(f"  {name}: close step {m([g['c'] for g in G], 1)} | reaches grasp height at step {m([g['t_down'] for g in G], 1)} | hand travel start->close (cm) x {m(disp[:, 0])} y {m(disp[:, 1])} z {m(disp[:, 2])} "
              f"| speed over last 10 steps {m([g['speed'] for g in G])} cm")
        print(f"        object minus hand start (cm) x {m(rel0[:, 0])} y {m(rel0[:, 1])} | travel minus that: x {m(disp[:, 0] - rel0[:, 0])} y {m(disp[:, 1] - rel0[:, 1])}")
        for ax, nm in ((0, "x"), (1, "y")):
            s, b = np.polyfit(rel0[:, ax], disp[:, ax], 1)
            print(f"        travel_{nm} = {s:.2f} * (object_{nm} - start_{nm}) {b * 100:+.1f} cm")
    print("  eval hand start (m):", np.round(np.mean([e["start"] for e in E], 0), 3).tolist(), "std (cm)", np.round(np.std([e["start"] for e in E], 0) * 100, 2).tolist())
