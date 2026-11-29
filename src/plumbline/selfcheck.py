"""What the build check runs inside every installed app: the whole way from images to a result.

Opening the window shows that the app starts. It does not show that the libraries packed with it can
find a board and solve a camera, so the installed app does that once with images it renders itself:
work out which board they show (starting from a wrong setting), detect it, calibrate, and compare the
focal length with the one the images were rendered with.
"""
from __future__ import annotations

import numpy as np

from .core import synth
from .core.calibrate import calibrate
from .core.detect import detect
from .core.recognise import recognise
from .core.targets import CHARUCO, CHECKERBOARD, Target

BOARD = Target(CHARUCO, 11, 8, 30.0, 22.0, "DICT_5X5_250")
IMAGES = 6
OFF_BY_MOST_PX = 15.0


def self_check() -> str:
    """One line saying what came out. Raises RuntimeError when a step does not give what it should."""
    camera = synth.default_camera()
    rng = np.random.default_rng(1007)
    images = [synth.render(BOARD, camera, r, t, rng) for r, t in synth.sample_poses(BOARD, camera, IMAGES)]
    found = recognise(images[:3], Target(CHECKERBOARD, 9, 6, 25.0))      # set wrong on purpose
    if found is None or (found.target.kind, found.target.squares_x, found.target.squares_y) != (CHARUCO, 11, 8):
        raise RuntimeError(f"the board in the images was not recognised: {found and found.sentence()}")
    detections = [detect(image, found.target, f"check-{i + 1}.png") for i, image in enumerate(images)]
    usable = sum(d.usable for d in detections)
    if usable < IMAGES - 1:
        raise RuntimeError(f"the board was found in {usable} of {IMAGES} images")
    result = calibrate(detections, found.target)
    off = abs(result.fx - float(camera.K[0, 0]))
    if off > OFF_BY_MOST_PX or result.rms_point > 0.3:
        raise RuntimeError(f"focal length {result.fx:.1f} px against {camera.K[0, 0]:.1f}, error {result.rms_point:.3f} px")
    return f"board=charuco-11x8 images={usable} fx={result.fx:.1f} rms={result.rms_point:.3f}"
