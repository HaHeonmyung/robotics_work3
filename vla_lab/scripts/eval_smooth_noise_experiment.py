"""Evaluate a SmolVLA checkpoint trained with smooth noise: runs eval_smolvla.py with one change,
the same noise installed right after SmolVLA is imported (import order vs Isaac Sim unchanged;
scene, seeds, horizon, success check unchanged). The original evaluator file is not modified.

  python vla_lab/scripts/eval_smooth_noise_experiment.py --sigma 4 --task T2 --policy-path ... --output ...
"""
import argparse
import sys
from pathlib import Path

p = argparse.ArgumentParser(add_help=False)
p.add_argument("--sigma", type=float, required=True)
a, rest = p.parse_known_args()

evaluator = Path(__file__).with_name("eval_smolvla.py")
source = evaluator.read_text()
needle = "from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy\n"
assert source.count(needle) == 1
source = source.replace(needle, needle + f"import smooth_noise\nsmooth_noise.install({a.sigma!r})\n")
sys.argv = [str(evaluator), *rest]
exec(compile(source, str(evaluator), "exec"), {"__name__": "__main__", "__file__": str(evaluator)})
