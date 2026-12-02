"""Client-side per-camera image preprocessing that reproduces a dataset's image conversion.

Some checkpoints were trained on camera images that were not just resized: the
RB-Y1 towel dataset (``rby1_towel8_real`` / ``_17d``, converted by
``dxreal/dataset.py`` ``to_policy_image``) rotates both wrist cameras by 90 degrees
and letterboxes them into a 240x320 canvas with 70 px black side bars. The policy
server only resizes (bilinear, aspect ratio ignored), so the client must apply the
same conversion before sending, with ``--image_resize_scale=1.0``.

Presets (input: RGB uint8 HWC, normally 480x640 from RealSense; output 240x320x3):

- ``dxreal_front``: PIL bilinear resize of the whole frame to 320x240 (W x H).
- ``dxreal_wrist_right``: ``np.rot90(k=-1)`` (clockwise) -> PIL bilinear resize to
  180x240 (W x H) -> pasted at x0=70 on a black 320x240 canvas
  (columns 0-69 and 250-319 stay black).
- ``dxreal_wrist_left``: same with ``np.rot90(k=1)`` (counter-clockwise).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
from PIL import Image

DXREAL_OUT_W, DXREAL_OUT_H = 320, 240
DXREAL_WRIST_W = 180
DXREAL_WRIST_X0 = (DXREAL_OUT_W - DXREAL_WRIST_W) // 2  # 70


def _as_rgb_uint8(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ValueError(f"camera preprocess expects an RGB uint8 HWC image, got {array.shape} {array.dtype}")
    return array


def dxreal_front(image: Any) -> np.ndarray:
    rgb = _as_rgb_uint8(image)
    return np.asarray(Image.fromarray(rgb).resize((DXREAL_OUT_W, DXREAL_OUT_H), Image.BILINEAR))


def _dxreal_wrist(image: Any, k: int) -> np.ndarray:
    rgb = _as_rgb_uint8(image)
    rotated = np.ascontiguousarray(np.rot90(rgb, k=k))
    small = Image.fromarray(rotated).resize((DXREAL_WRIST_W, DXREAL_OUT_H), Image.BILINEAR)
    canvas = Image.new("RGB", (DXREAL_OUT_W, DXREAL_OUT_H), (0, 0, 0))
    canvas.paste(small, (DXREAL_WRIST_X0, 0))
    return np.asarray(canvas)


def dxreal_wrist_right(image: Any) -> np.ndarray:
    return _dxreal_wrist(image, k=-1)


def dxreal_wrist_left(image: Any) -> np.ndarray:
    return _dxreal_wrist(image, k=1)


CAMERA_PREPROCESS_PRESETS: dict[str, Callable[[Any], np.ndarray]] = {
    "dxreal_front": dxreal_front,
    "dxreal_wrist_right": dxreal_wrist_right,
    "dxreal_wrist_left": dxreal_wrist_left,
}


def validate_camera_preprocess_presets(spec: Mapping[str, str]) -> None:
    unknown = {key: name for key, name in spec.items() if name not in CAMERA_PREPROCESS_PRESETS}
    if unknown:
        raise ValueError(
            f"Unknown camera_preprocess preset(s) {unknown}; "
            f"available: {sorted(CAMERA_PREPROCESS_PRESETS)}"
        )


def validate_camera_preprocess_keys(spec: Mapping[str, str], camera_keys: Iterable[str]) -> None:
    camera_keys = list(camera_keys)
    missing = [key for key in spec if key not in camera_keys]
    if missing:
        raise ValueError(f"camera_preprocess names camera(s) {missing} that the robot does not have: {camera_keys}")


def apply_camera_preprocess(observation: Mapping[str, Any], spec: Mapping[str, str]) -> dict[str, Any]:
    """Return a shallow copy of ``observation`` with each camera in ``spec`` converted by its preset."""
    result = dict(observation)
    for camera_key, preset in spec.items():
        result[camera_key] = CAMERA_PREPROCESS_PRESETS[preset](observation[camera_key])
    return result
