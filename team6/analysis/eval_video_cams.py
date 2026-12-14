"""Team 6: run vla_lab/scripts/eval_smolvla.py unchanged except for the saved video.

The video of every episode is kept and shows the head camera, the left-hand camera and the right-hand camera
side by side (the three images the policy sees). Scene, seeds, horizon, success check and
the policy call are the code of eval_smolvla.py itself: this file only patches the four video lines below.
Usage (repo root): PYTHONPATH=vla_lab/scripts ./run_python.sh team6/analysis/eval_video_cams.py --task T7 --policy-path P --output DIR --episodes 4 --avg-samples 8
"""
import sys
from pathlib import Path

src_path = Path(__file__).resolve().parents[2] / "vla_lab/scripts/eval_smolvla.py"
src = src_path.read_text()
PATCHES = [
    ("    images, _ = env.capture()\n", "    images, _ = env.capture()\n    LAST['img'] = images\n"),
    ('    if not a.no_video and (kept["success"] is None or kept["failure"] is None):\n', "    if True:\n"),
    ("writer.frame(env.front_image(), ", "writer.frame(compose(env.front_image(), LAST['img']), "),
    ('        if kept[key] is None and writer.path.exists():\n', "        if writer.path.exists():\n"),
]
for old, new in PATCHES:
    assert src.count(old) == 1, old
    src = src.replace(old, new)
HEAD = '''
LAST = {}
def compose(front, images):
    import numpy as _np
    from PIL import Image as _Image
    canvas = _np.zeros((720, 1920, 3), dtype=_np.uint8)
    def fit(img, w, h):
        return _np.asarray(_Image.fromarray(_np.asarray(img, dtype=_np.uint8)).resize((w, h)))
    canvas[:, 0:960] = fit(images["first_person"], 960, 720)       # head camera (what the policy sees as "front")
    canvas[40:680, 960:1440] = fit(images["left_hand"], 480, 640)
    canvas[40:680, 1440:1920] = fit(images["right_hand"], 480, 640)
    return canvas
'''
marker = "def observation():\n"
assert src.count(marker) == 1
src = src.replace(marker, HEAD + "\n\n" + marker)
exec(compile(src, str(src_path), "exec"), {"__file__": str(src_path), "__name__": "__main__"})
