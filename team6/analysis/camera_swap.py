"""Which camera tells the policy where the object is?  No simulator.
For every T10 demonstration i, frame 0: replace ONE camera image with the same camera from another demonstration j (a fixed shuffle),
predict the chunk, and turn the left-arm targets at one step into an implied object (x, y) with the linear map fitted on the demonstrations.
Then regress the implied position on the object position of i (the untouched cameras) and of j (the swapped camera).
Usage: run_python.sh team6/analysis/camera_swap.py <pretrained_model> <task> <oracle_raw folder> [step]"""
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
s = int(sys.argv[4]) if len(sys.argv) > 4 else 44
obj_key = {"T10": "alphabet_soup", "T3": "ketchup"}[task]
instruction = paths.scene_metadata(task)["Language Instruction"]
policy = SmolVLAPolicy.from_pretrained(model).to("cuda").eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=model, preprocessor_overrides={"device_processor": {"device": "cuda"}})
eps = sorted(glob.glob(raw + "/episode-*"))
names = json.load(open(eps[0] + "/initial_state.json"))["joint_names"]
left = [k for k, i in enumerate(R._idx(names)[0]) if "left" in names[i]]
O = np.array([[json.load(open(ep + "/initial_state.json"))["layout"]["objects_robot_frame"][obj_key][k] for k in "xy"] for ep in eps])
T = [np.load(ep + "/trajectory.npz", allow_pickle=True) for ep in eps]
D = np.array([R.action16(t["action"][:50], names)[s, left] for t in T])
W, *_ = np.linalg.lstsq(np.c_[D, np.ones(len(D))], O, rcond=None)
img = lambda ep, cam: (torch.from_numpy(np.array(Image.open(f"{ep}/{cam}/000000.png").convert("RGB"))).permute(2, 0, 1).float() / 255.0)[None]
perm = np.random.default_rng(0).permutation(len(eps))
perm = np.where(perm == np.arange(len(eps)), np.roll(perm, 1), perm)


def implied(swap):
    out = []
    for i, ep in enumerate(eps):
        batch = {"observation.state": torch.from_numpy(R.state16(T[i]["observation.state"][:1], names)).float(), "task": [instruction]}
        for cam, key in R.CAMERA_KEYS.items():
            batch[f"observation.images.{key}"] = img(eps[perm[i]] if cam in swap else ep, cam)
        policy.reset()
        torch.manual_seed(i)
        with torch.no_grad():
            c = post(policy.predict_action_chunk(pre(batch)))[0].float().cpu().numpy()
        out.append(np.r_[c[s, left], 1] @ W)
    return np.array(out)


print(f"{task}, {len(eps)} demonstrations, step {s}, model {model}")
print("corr of object y between i and its swap partner j:", round(float(np.corrcoef(O[:, 1], O[perm, 1])[0, 1]), 2))
for swap in ((), ("first_person",), ("left_hand",), ("right_hand",), ("first_person", "left_hand")):
    imp = implied(swap)
    line = f"swapped {'+'.join(swap) or 'nothing':24s}"
    for k, nm in enumerate("xy"):
        A = np.c_[O[:, k] - O[:, k].mean(), O[perm, k] - O[:, k].mean(), np.ones(len(O))]
        b, *_ = np.linalg.lstsq(A, imp[:, k], rcond=None)
        line += f" | {nm}: follows own layout {b[0]:+.2f}, follows swapped image {b[1]:+.2f}"
    print(line, flush=True)
