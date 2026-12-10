"""Does the policy follow the object on demonstrations it was trained on?  No simulator.
For every raw demonstration of a task: feed frame 0 (three cameras, state, instruction) to the policy, take the first
50-step chunk, and compare the arm joint targets with the demonstration's own targets at the same steps.
Per joint and step: slope and correlation of (policy - mean) against (demo - mean) across demonstrations.
1 = the policy reproduces how the demonstration changes with the layout, 0 = it outputs the same motion for every layout.
Usage: run_python.sh team6/analysis/train_follow.py <pretrained_model> <task> <oracle_raw folder> [step ...]"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import project_paths as paths
import rby1_format as R
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

model, task, raw = sys.argv[1:4]
steps = [int(s) for s in sys.argv[4:]] or [10, 20, 30, 40, 49]
instruction = paths.scene_metadata(task)["Language Instruction"]
policy = SmolVLAPolicy.from_pretrained(model).to("cuda").eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=model, preprocessor_overrides={"device_processor": {"device": "cuda"}})
P, D, names = [], [], None
for ep in sorted(glob.glob(raw + "/episode-*")):
    t = np.load(ep + "/trajectory.npz", allow_pickle=True)
    names = json.load(open(ep + "/initial_state.json"))["joint_names"]
    batch = {"observation.state": torch.from_numpy(R.state16(t["observation.state"][:1], names)).float(), "task": [instruction]}
    for cam, key in R.CAMERA_KEYS.items():
        img = np.asarray(Image.open(f"{ep}/{cam}/000000.png").convert("RGB"))
        batch[f"observation.images.{key}"] = (torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0)[None]
    policy.reset()
    with torch.no_grad():
        chunk = post(policy.predict_action_chunk(pre(batch)))[0].float().cpu().numpy()
    P.append(chunk); D.append(R.action16(t["action"][:50], names))
P, D = np.array(P), np.array(D)
# implied object position: a linear map from the demonstrations' own left-arm targets at the last listed step to the object's (x, y),
# applied to the policy's targets.  Slope 1 = the policy's hand goes where the object is, 0 = same place for every layout.
obj_key = {"T10": "alphabet_soup", "T3": "ketchup"}.get(task)
if obj_key:
    O = np.array([[json.load(open(ep + "/initial_state.json"))["layout"]["objects_robot_frame"][obj_key][k] for k in "xy"] for ep in sorted(glob.glob(raw + "/episode-*"))])
    s = steps[-1]; left = [j for j in range(14) if "left" in [names[i] for i in R._idx(names)[0]][j]]
    A = np.c_[D[:, s, left], np.ones(len(D))]; W, *_ = np.linalg.lstsq(A, O, rcond=None)
    fit = A @ W; imp = np.c_[P[:, s, left], np.ones(len(P))] @ W
    for k, nm in enumerate("xy"):
        print(f"object_{nm}: map residual on demos {np.abs(fit[:, k] - O[:, k]).mean() * 100:.2f} cm | policy-implied slope {np.polyfit(O[:, k], imp[:, k], 1)[0]:.2f}, "
              f"corr {np.corrcoef(O[:, k], imp[:, k])[0, 1]:.2f}, mean |error| {np.abs(imp[:, k] - O[:, k]).mean() * 100:.2f} cm, >=3 cm in {int((np.abs(imp[:, k] - O[:, k]) >= 0.03).sum())}/{len(O)}")
arm_idx, _ = R._idx(names)
arm_names = [names[i] for i in arm_idx]
print(f"{task}: {len(P)} demonstrations, model {model}")
print("joint".ljust(22) + "".join(f"step {s}: slope corr demo_sd(deg) | ".rjust(36) for s in steps))
for j in range(14):
    row = arm_names[j].ljust(22)
    for s in steps:
        d = D[:, s, j] - D[:, s, j].mean(); p = P[:, s, j] - P[:, s, j].mean()
        sd = np.degrees(d.std())
        row += (f"{np.polyfit(d, p, 1)[0]:+.2f} {np.corrcoef(d, p)[0, 1]:+.2f} {sd:5.2f} | " if sd > 0.05 else "   -     -   <0.05 | ").rjust(36)
    print(row)
for s in steps:
    e = np.degrees(np.abs(P[:, s, :14] - D[:, s, :14]))
    print(f"step {s}: mean |policy - demo| over arm joints {e.mean():.2f} deg, left-arm-only max joint mean {e.mean(0).max():.2f} deg")
