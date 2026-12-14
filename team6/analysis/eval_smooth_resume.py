"""Team 6: resume an interrupted smooth-noise evaluation (experiment 26) without redoing finished episodes.

Runs vla_lab/scripts/eval_smolvla.py with two changes and does not modify that file:
1. smooth_noise.install(sigma) right after SmolVLA is imported (same as eval_smooth_noise_experiment.py);
2. a seed whose episode_seed<seed>.npz already exists and loads is not run again; its success is read from the file.
Each episode resets the scene, the policy and torch's seed from its own seed, so skipped episodes do not change the others.
For a skipped episode wall_seconds and self_contact_frames are unknown (null / empty) and "resumed" is true.

  PYTHONPATH=vla_lab/scripts ./run_python.sh team6/analysis/eval_smooth_resume.py --sigma 4 --task T9 --policy-path P --output DIR --avg-samples 8
"""
import argparse
import sys
from pathlib import Path

p = argparse.ArgumentParser(add_help=False)
p.add_argument("--sigma", type=float, required=True)
a, rest = p.parse_known_args()

evaluator = Path(__file__).resolve().parents[2] / "vla_lab/scripts/eval_smolvla.py"
source = evaluator.read_text()


def patch(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


needle = "from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy\n"
patch(needle, needle + f"import smooth_noise\nsmooth_noise.install({a.sigma!r})\n")
patch("for i, seed in enumerate(seeds):\n    env.reset(seed)\n", '''for i, seed in enumerate(seeds):
    _f = out / f"episode_seed{seed}.npz"
    _old = None
    if _f.exists():
        try:
            _z = np.load(_f, allow_pickle=True)
            _old = (bool(_z["success"]), int(len(_z["actions"])))
        except Exception as _e:
            print(f"RESUME unreadable {_f.name}, running it again: {_e}", flush=True)
    if _old is not None:
        _steps = _old[1] + (1 if _old[0] else 0)
        results.append({"task": a.task, "seed": seed, "success": _old[0], "steps": _steps, "sim_seconds": round(_steps / sim_env.FPS, 2),
                        "wall_seconds": None, "self_contact_frames": {}, "resumed": True})
        for _k in ("success", "failure"):
            _v = out / f"{a.task}_{_k}_seed{seed}.mp4"
            if kept[_k] is None and _v.exists():
                kept[_k] = _v.name
        print(f"[{a.task}] episode {i + 1}/{len(seeds)} seed {seed}: {'SUCCESS' if _old[0] else 'fail'} (kept from the interrupted run) | {sum(r['success'] for r in results)}/{i + 1}", flush=True)
        continue
    env.reset(seed)
''')
sys.argv = [str(evaluator), *rest]
exec(compile(source, str(evaluator), "exec"), {"__name__": "__main__", "__file__": str(evaluator)})
