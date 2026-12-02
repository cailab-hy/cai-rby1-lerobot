import pickle  # nosec
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image

from lerobot.policies.common.vla_utils import resize_with_pad  # noqa: F401  (import check: same env as server)
from lerobot_async_inference.camera_preprocess import (
    apply_camera_preprocess,
    dxreal_front,
    dxreal_wrist_left,
    dxreal_wrist_right,
    validate_camera_preprocess_keys,
)
from lerobot_async_inference.configs import RobotClientConfig
from lerobot_async_inference.helpers import TimedObservation, raw_observation_to_observation
from lerobot_async_inference.robot_client import RobotClient
from lerobot_async_inference.image_transport import decode_observation_images, encode_observation_images

TOWEL_SPEC = {"camera1": "dxreal_front", "camera2": "dxreal_wrist_right", "camera3": "dxreal_wrist_left"}


def marker_image(h=480, w=640):
    """Grey image with a red block at the raw top-left corner."""
    img = np.full((h, w, 3), 128, np.uint8)
    img[:40, :40] = (255, 0, 0)
    return img


def reference_wrist(rgb, k):
    """dxreal/dataset.py to_policy_image (wrist), written independently of the module."""
    rot = np.ascontiguousarray(np.rot90(rgb, k=k))
    small = Image.fromarray(rot).resize((180, 240), Image.BILINEAR)
    canvas = Image.new("RGB", (320, 240))
    canvas.paste(small, (70, 0))
    return np.asarray(canvas)


def black_columns(img, thr=30):
    return np.flatnonzero(img.max(axis=(0, 2)) < thr)


class DxrealPresetTest(unittest.TestCase):
    def test_front_is_plain_resize(self):
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        out = dxreal_front(rgb)
        self.assertEqual(out.shape, (240, 320, 3))
        np.testing.assert_array_equal(out, np.asarray(Image.fromarray(rgb).resize((320, 240), Image.BILINEAR)))

    def test_wrist_shape_bars_and_reference(self):
        rng = np.random.default_rng(1)
        rgb = rng.integers(40, 256, (480, 640, 3), dtype=np.uint8)
        for fn, k in ((dxreal_wrist_right, -1), (dxreal_wrist_left, 1)):
            out = fn(rgb)
            self.assertEqual(out.shape, (240, 320, 3))
            self.assertEqual(out.dtype, np.uint8)
            np.testing.assert_array_equal(black_columns(out), np.r_[0:70, 250:320])
            self.assertEqual(int(out[:, :70].max()), 0)
            self.assertEqual(int(out[:, 250:].max()), 0)
            np.testing.assert_array_equal(out, reference_wrist(rgb, k))

    def test_rotation_direction(self):
        # raw top-left -> clockwise (right wrist) -> top-right of the content area
        right = dxreal_wrist_right(marker_image())
        self.assertGreater(right[5, 245, 0], 200)
        self.assertLess(right[5, 245, 1], 60)
        # raw top-left -> counter-clockwise (left wrist) -> bottom-left of the content area
        left = dxreal_wrist_left(marker_image())
        self.assertGreater(left[234, 74, 0], 200)
        self.assertLess(left[234, 74, 1], 60)

    def test_rejects_non_rgb_uint8(self):
        with self.assertRaises(ValueError):
            dxreal_front(np.zeros((480, 640), np.uint8))
        with self.assertRaises(ValueError):
            dxreal_wrist_left(np.zeros((480, 640, 3), np.float32))

    def test_apply_leaves_other_keys_and_input_untouched(self):
        rgb = marker_image()
        obs = {"camera1": rgb, "camera2": rgb, "camera3": rgb, "right_arm_0.pos": 0.1, "task": "Fold the towel."}
        out = apply_camera_preprocess(obs, TOWEL_SPEC)
        self.assertIs(obs["camera1"], rgb)
        self.assertEqual(out["right_arm_0.pos"], 0.1)
        self.assertEqual(out["task"], "Fold the towel.")
        for key in TOWEL_SPEC:
            self.assertEqual(out[key].shape, (240, 320, 3))


class ConfigTest(unittest.TestCase):
    def test_unknown_preset_rejected(self):
        with self.assertRaises(ValueError):
            RobotClientConfig(robot=None, actions_per_chunk=50, camera_preprocess={"camera2": "wrist_cw"})

    def test_non_grpc_backend_rejected(self):
        with self.assertRaises(ValueError):
            RobotClientConfig(robot=None, actions_per_chunk=50, backend="groot", camera_preprocess={"camera1": "dxreal_front"})

    def test_valid_spec_kept(self):
        cfg = RobotClientConfig(robot=None, actions_per_chunk=50, camera_preprocess=dict(TOWEL_SPEC))
        self.assertEqual(cfg.camera_preprocess, TOWEL_SPEC)
        self.assertEqual(cfg.to_dict()["camera_preprocess"], TOWEL_SPEC)

    def test_keys_must_exist_on_robot(self):
        validate_camera_preprocess_keys(TOWEL_SPEC, ["camera1", "camera2", "camera3"])
        with self.assertRaises(ValueError):
            validate_camera_preprocess_keys(TOWEL_SPEC, ["front", "right", "left"])


class ServerPathTest(unittest.TestCase):
    """Client preprocess + JPEG at scale 1.0 -> real server decode/resize leaves the image unchanged
    (up to JPEG loss), even though the robot advertises 480x640 camera features."""

    def test_end_to_end(self):
        yy, xx = np.mgrid[0:480, 0:640]
        base = np.stack([xx * 255 // 639, yy * 255 // 479, 160 + 0 * xx], axis=-1).astype(np.uint8)
        base[200:280, 300:380] = (200, 40, 40)  # a block so rotation is not trivially symmetric
        raw = {key: base.copy() for key in TOWEL_SPEC}
        raw.update({"j0.pos": 0.0, "j1.pos": 1.0, "task": "Fold the towel."})

        sent = apply_camera_preprocess(raw, TOWEL_SPEC)
        transport, _ = encode_observation_images(sent, tuple(TOWEL_SPEC), 1.0, True)
        decoded, _ = decode_observation_images(transport)

        lerobot_features = {
            "observation.state": {"dtype": "float32", "shape": (2,), "names": ["j0.pos", "j1.pos"]},
            **{
                f"observation.images.{key}": {"dtype": "image", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
                for key in TOWEL_SPEC
            },
        }

        class Feature:
            shape = (3, 240, 320)

        policy_image_features = {f"observation.images.{key}": Feature() for key in TOWEL_SPEC}
        obs = raw_observation_to_observation(decoded, lerobot_features, policy_image_features)
        for key in TOWEL_SPEC:
            tensor = obs[f"observation.images.{key}"]
            self.assertEqual(tuple(tensor.shape), (1, 3, 240, 320))
            got = (tensor[0].permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
            diff = np.abs(got.astype(int) - sent[key].astype(int)).mean()
            self.assertLess(diff, 4.0, f"{key}: mean abs diff {diff:.2f}")
            if key != "camera1":
                # JPEG 8x8 blocks straddle the bar edges (x=64-71, 248-255), so allow ringing there.
                bars = np.concatenate([got[:, :70], got[:, 250:]], axis=1)
                self.assertLess(bars.mean(), 2.0)
                self.assertLess(int(np.concatenate([got[:, :64], got[:, 256:]], axis=1).max()), 30)


class SendObservationTest(unittest.TestCase):
    """RobotClient.send_observation applies the preset before transport and before image logging."""

    def run_send(self, camera_preprocess):
        client = RobotClient.__new__(RobotClient)
        client.backend = "grpc"
        client.shutdown_event = threading.Event()
        client.logger = Mock()
        client.camera_keys = tuple(TOWEL_SPEC)
        client.config = SimpleNamespace(
            camera_preprocess=camera_preprocess, image_resize_scale=1.0, jpeg_compression=True
        )
        client.camera_image_writer = Mock()
        sent = []

        def send(iterator):
            sent.append(b"".join(chunk.data for chunk in iterator))

        client.stub = SimpleNamespace(SendObservations=send)
        raw = {key: marker_image() for key in TOWEL_SPEC}
        raw["task"] = "Fold the towel."
        self.assertTrue(client.send_observation(TimedObservation(timestamp=1.0, timestep=3, observation=raw)))
        received = pickle.loads(sent[0])  # nosec
        decoded, _ = decode_observation_images(received.get_observation())
        logged = client.camera_image_writer.submit.call_args.args[0]
        return raw, decoded, logged

    def test_preprocess_applied(self):
        raw, decoded, logged = self.run_send(dict(TOWEL_SPEC))
        self.assertEqual(raw["camera2"].shape, (480, 640, 3))  # caller's observation untouched
        for key in TOWEL_SPEC:
            self.assertEqual(decoded[key].shape, (240, 320, 3))
        self.assertLess(np.abs(decoded["camera2"].astype(int) - dxreal_wrist_right(raw["camera2"]).astype(int)).mean(), 2.0)
        self.assertEqual(decoded["task"], "Fold the towel.")
        # the image logger sees what is sent (JPEG transport form, not the raw 480x640 frame)
        self.assertIsNot(logged["camera2"], raw["camera2"])

    def test_no_preprocess_keeps_legacy_behaviour(self):
        raw, decoded, _ = self.run_send({})
        for key in TOWEL_SPEC:
            self.assertEqual(decoded[key].shape, (480, 640, 3))


if __name__ == "__main__":
    unittest.main()
