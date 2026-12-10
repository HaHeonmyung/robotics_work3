"""How much of the hand-position error is sampling noise of the flow-matching head?  No simulator.
For every demonstration, frame 0: draw K chunks from the same observation (different noise), turn the left-arm targets at one step into an
implied object (x, y) with the linear map fitted on the demonstrations, and compare one sample with the mean of K.
Usage: run_python.sh team6/analysis/sample_spread.py <pretrained_model> <task> <oracle_raw folder> [step] [K]"""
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
K = int(sys.argv[5]) if len(sys.argv) > 5 else 8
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
S = []
torch.manual_seed(0)
for i, ep in enumerate(eps):
    batch = {"observation.state": torch.from_numpy(R.state16(T[i]["observation.state"][:1], names)).float(), "task": [instruction]}
    for cam, key in R.CAMERA_KEYS.items():
        batch[f"observation.images.{key}"] = (torch.from_numpy(np.array(Image.open(f"{ep}/{cam}/000000.png").convert("RGB"))).permute(2, 0, 1).float() / 255.0)[None]
    row = []
    for _ in range(K):
        policy.reset()
        with torch.no_grad():
            c = post(policy.predict_action_chunk(pre(dict(batch))))[0].float().cpu().numpy()
        row.append(np.r_[c[s, left], 1] @ W)
    S.append(row)
S = np.array(S)  # demos, K, 2
print(f"{task}, {len(eps)} demonstrations x {K} samples, step {s}, model {model}")
for k, nm in enumerate("xy"):
    one, mean = S[:, 0, k], S[:, :, k].mean(1)
    print(f"{nm}: spread between samples (sd) {S[:, :, k].std(1).mean() * 100:.2f} cm | one sample: slope {np.polyfit(O[:, k], one, 1)[0]:.2f}, mean |error| {np.abs(one - O[:, k]).mean() * 100:.2f} cm, "
          f">=3 cm {int((np.abs(S[:, :, k] - O[:, k:k + 1]) >= 0.03).sum())}/{S[:, :, k].size} | mean of {K}: slope {np.polyfit(O[:, k], mean, 1)[0]:.2f}, mean |error| {np.abs(mean - O[:, k]).mean() * 100:.2f} cm, >=3 cm {int((np.abs(mean - O[:, k]) >= 0.03).sum())}/{len(O)}")
