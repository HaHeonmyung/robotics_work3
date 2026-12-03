"""Team 6 diagnosis: the first 50-step action chunk the policy predicts from the LIVE first observation of a layout seed (no stepping).
Run on training seeds (0..) and evaluation seeds (100000..) to separate 'unseen layout' from 'live observation differs from the dataset'.

  ./run_python.sh team6/analysis/live_first_chunk.py --policy-path <dir> --task T10 --seeds 0 1 2 ... --out <file.npz>
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vla_lab/scripts"))
import project_paths as paths

p = argparse.ArgumentParser()
p.add_argument("--policy-path", type=Path, required=True)
p.add_argument("--task", required=True)
p.add_argument("--seeds", type=int, nargs="+", required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--text", default=None, help="override the language instruction")
p.add_argument("--front", type=int, nargs=2, default=None, help="also create the front video render product (evaluator: 960 540, collector: 1280 720)")
p.add_argument("--raw", type=Path, default=None, help="raw demo root; compare the live images with frame 0 of the demo of the same seed")
a = p.parse_args()
paths.prepare_assets()

import pinocchio  # noqa: F401
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import rby1_format as R
import sim_env

env = sim_env.TaskEnv(app, a.task, front_video_size=tuple(a.front) if a.front else None)
instruction = a.text or env.meta["Language Instruction"]
policy = SmolVLAPolicy.from_pretrained(str(a.policy_path)); policy.to("cuda").eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=str(a.policy_path), preprocessor_overrides={"device_processor": {"device": "cuda"}})
chunks, states, objs, imgs = [], [], [], []
for seed in a.seeds:
    env.reset(seed)
    images, _ = env.capture()
    q = env.get_q()
    batch = {"observation.state": torch.from_numpy(R.state16(q[None], env.names)).float(), "task": [instruction]}
    for cam, key in R.CAMERA_KEYS.items():
        batch[f"observation.images.{key}"] = (torch.from_numpy(np.ascontiguousarray(images[cam])).permute(2, 0, 1).float() / 255.0)[None]
    policy.reset(); torch.manual_seed(0)
    out = []
    with torch.inference_mode():
        for _ in range(50):
            out.append(post(policy.select_action(pre(batch))).float().cpu().numpy().reshape(-1))
    chunks.append(np.array(out)); states.append(R.state16(q[None], env.names)[0])
    row = {}
    for o in env.meta["objects"]:
        try:
            row[o["name"]] = env.object_center(o["name"])[:3].round(4).tolist()
        except Exception:
            pass
    objs.append(row)
    imgs.append({key: np.ascontiguousarray(images[cam]) for cam, key in R.CAMERA_KEYS.items()})
    print("BRIGHT seed", seed, {c: round(float(images[c].mean()), 1) for c in images}, flush=True)
    if a.raw:
        import glob, json as _j
        from PIL import Image
        for e in glob.glob(str(a.raw) + "/episode-*/initial_state.json"):
            if _j.load(open(e))["layout"]["seed"] == seed:
                d = Path(e).parent
                for c in images:
                    f = d / c / "000000.png"
                    if f.exists():
                        ref = np.asarray(Image.open(f).convert("RGB")).astype(float); live = images[c].astype(float)
                        if ref.shape == live.shape:
                            print(f"  RAW {c}: demo mean {ref.mean():.1f} rgb {ref.mean((0, 1)).round(1).tolist()} | live rgb {live.mean((0, 1)).round(1).tolist()} | mean abs diff {np.abs(ref - live).mean():.1f} | diff after 180 flip {np.abs(ref[::-1, ::-1] - live).mean():.1f}", flush=True)
                        else:
                            print("  RAW", c, "shape", ref.shape, live.shape, flush=True)
    print("SEED", seed, "left close step", int(np.argmax(np.array(out)[:, 15] < 0.5)) if (np.array(out)[:, 15] < 0.5).any() else -1, flush=True)
import json
np.savez_compressed(a.out, seeds=np.array(a.seeds), chunks=np.array(chunks), states=np.array(states), objects=json.dumps(objs),
                    **{f"img_{k}": np.stack([im[k] for im in imgs[:6]]) for k in imgs[0]})
print("SAVED", a.out, flush=True)
app.close()
