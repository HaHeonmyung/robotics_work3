"""Open-loop check on the TRAINING demonstrations: give the policy frame 0 of a demo (images, state, instruction) and compare the first
50-step action chunk it predicts with the demo's own actions. Reported for the left hand at the demo's grasp step, in cm, using a local
linear map joints -> hand position fitted on the raw demos of the same task.

  python team6/analysis/offline_first_chunk.py <policy_dir> <merged_dataset_root> <raw_root_pattern with {T}> T10 [T3 ...] [--text "other instruction"]
"""
import glob
import sys

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

args = sys.argv[1:]
text = None
if "--text" in args:
    i = args.index("--text"); text = args[i + 1]; del args[i:i + 2]
nmax = 50
if "--n" in args:
    i = args.index("--n"); nmax = int(args[i + 1]); del args[i:i + 2]
policy_dir, root, rawpat, tasks = args[0], args[1], args[2], args[3:]
dev = "cuda"
policy = SmolVLAPolicy.from_pretrained(policy_dir); policy.to(dev).eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=policy_dir, preprocessor_overrides={"device_processor": {"device": dev}})
ds = LeRobotDataset("local/merged", root=root)
hf = ds.hf_dataset
ep = np.array(hf["episode_index"]); fr = np.array(hf["frame_index"]); ti = np.array(hf["task_index"])
names = {int(k): v for k, v in zip(ds.meta.tasks["task_index"], ds.meta.tasks.index)} if hasattr(ds.meta.tasks, "index") else None
print("tasks:", names)


def m(a):
    a = np.array(a, float)
    return f"{np.median(a):+.2f} [{np.percentile(a, 25):+.2f}, {np.percentile(a, 75):+.2f}]"


for T in tasks:
    tidx = int(T[1:]) - 1
    # local map: left-arm joints (16-D order: right 0-6, left 7-13) -> left hand xyz, from the raw demos (18-D, left = even columns)
    Q = []; P = []
    for e in sorted(glob.glob(rawpat.format(T=T) + "/episode-*")):
        t = np.load(e + "/trajectory.npz", allow_pickle=True)
        g = np.abs(t["action"][:, 15]); c = int(np.where(g < 0.5 * g.max())[0][0])
        sl = slice(max(c - 12, 0), c + 1)
        Q.append(t["observation.state"][sl, 0:14:2]); P.append(t["observation.ee_pose"][sl, 0:3])
    Q = np.concatenate(Q); P = np.concatenate(P)
    A = np.c_[Q, np.ones(len(Q))]; W = np.linalg.lstsq(A, P, rcond=None)[0]
    import os
    if os.environ.get("HAND_MAP"):  # a map fitted elsewhere (covers joint combinations outside the demos)
        W = np.load(os.environ["HAND_MAP"])
    rms = np.sqrt(((A @ W - P) ** 2).mean(0)) * 1000
    eps = sorted(set(ep[ti == tidx].tolist()))[:nmax]
    rows = []
    for e in eps:
        idx = np.where(ep == e)[0]; idx = idx[np.argsort(fr[idx])]
        item = ds[int(idx[0])]
        demo = np.stack([np.asarray(hf[int(i)]["action"], dtype=np.float32) for i in idx[:60]])
        gl = demo[:, 15]; c = int(np.where(gl < 0.5)[0][0]) if (gl < 0.5).any() else None
        if c is None or c >= 50:
            c = min(49, c if c is not None else 49)
        batch = {k: v[None] for k, v in item.items() if k.startswith("observation.")}
        batch["task"] = [text or item["task"]]
        policy.reset(); torch.manual_seed(0)
        out = []
        with torch.inference_mode():
            for _ in range(50):
                out.append(post(policy.select_action(pre(batch))).float().cpu().numpy().reshape(-1))
        out = np.array(out)
        pp = np.r_[out[c, 7:14], 1.0] @ W; pd = np.r_[demo[c, 7:14], 1.0] @ W
        pc = np.where(out[:, 15] < 0.5)[0]
        rows.append(dict(err=(pp - pd) * 100, jerr=out[c, 7:14] - demo[c, 7:14], c=c, pc=int(pc[0]) if len(pc) else -1, task=item["task"]))
    E = np.array([r["err"] for r in rows])
    print(f"\n{T} ({rows[0]['task']!r}{' -> prompt ' + repr(text) if text else ''}): {len(rows)} training demos, joint->hand map rms (mm) {np.round(rms, 1).tolist()}")
    print(f"  predicted minus demo left-hand position at the demo's close step (cm): x {m(E[:, 0])} y {m(E[:, 1])} z {m(E[:, 2])} | |xy| {m(np.linalg.norm(E[:, :2], axis=1))}")
    print(f"  demo close step {m([r['c'] for r in rows])} | predicted close step in the first chunk {m([r['pc'] for r in rows if r['pc'] >= 0])} (none in {sum(r['pc'] < 0 for r in rows)})")
    print("  joint error (rad) median:", np.round(np.median([r["jerr"] for r in rows], 0), 3).tolist())
