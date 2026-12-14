"""Train SmolVLA with temporally smooth flow-matching noise (see smooth_noise.py).

  python vla_lab/scripts/train_smooth_noise_experiment.py --sigma 4 --max-vram-gb 7.0 -- <lerobot-train arguments>

Same as train_smolvla.py (VRAM cap, PEAK report) plus the noise change. Writes smooth_noise.json into
the run folder so the evaluation can check it uses the same sigma.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--sigma", type=float, required=True)
a, rest = p.parse_known_args()

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smooth_noise  # noqa: E402

smooth_noise.install(a.sigma)
out = next((x.split("=", 1)[1] for x in rest if x.startswith("--output_dir=")), None)
if out:
    Path(out + "_smooth_noise.json").write_text(json.dumps({"sigma_steps": a.sigma}) + "\n")

sys.argv = [str(Path(__file__).with_name("train_smolvla.py")), *rest]
runpy.run_path(sys.argv[0], run_name="__main__")
