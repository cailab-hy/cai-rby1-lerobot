# LeRobot Async Inference (RB-Y1)

A standalone package that extracts LeRobot's `async_inference` module for RB-Y1.
It supports the GR00T-ZMQ / Pi0.5-ZMQ backends alongside the gRPC backend.

> **lerobot 0.7.x (cai lab fork).** LeRobot 0.7.0 removed the `AsyncInference`
> gRPC service (Rainbow Robotics dropped this package upstream for the same
> reason). This fork vendors the service in `lerobot_async_inference/transport/`
> (`async_inference.proto` + generated code) with the same wire protocol as
> lerobot <= 0.6.x, so the client/server run on lerobot 0.7.x.
>
> **Start the policy server with `rby1-policy-server`** (or
> `python -m lerobot_async_inference.policy_server`). On lerobot 0.7,
> `lerobot-policy-server` is LeRobot's *own* Zenoh remote-inference server, a
> different program with different options. `lerobot-robot-client` is unchanged.

## Installation

```bash
pip install -e .   # this package
```

## Structure

| Module | Description |
|--------|-------------|
| `policy_server.py` | gRPC policy server |
| `transport/` | Vendored `AsyncInference` gRPC service (removed from lerobot 0.7) |
| `robot_client.py` | Robot client (gRPC / groot_zmq / pi05_zmq) |
| `robot_replay.py` | Replay recorded actions (JSONL) |
| `trajectory.py` | Stateful jerk-limited command generation |
| `policy/groot_zmq.py` | GR00T N1.6 ZMQ client |
| `policy/pi05_zmq.py` | Pi0.5 ZMQ client |

## CLI

```bash
# Policy server
rby1-policy-server --host=0.0.0.0 --port=8080

# Robot client (gRPC)
rby1-robot-client --server_address=127.0.0.1:8080 --robot.type=rby1

# Robot client (GR00T ZMQ)
rby1-robot-client --backend=groot_zmq --robot.type=rby1 --server_address=127.0.0.1:5555

# Action replay
rby1-robot-replay --robot.type=rby1 --actions_file=actions.jsonl --fps=30
```

Running via `python -m lerobot_async_inference.robot_client` works the same way.

## Action aggregation and trajectory post-processing

The gRPC server assigns each chunk action an absolute timestep and a wall-clock
policy timestamp at the configured policy rate (15 Hz in the RB-Y1 launch
scripts). The client converts that timestamp once, at chunk receipt, into its
local monotonic clock domain. Queue overlap is matched by absolute timestep;
`cosine_ramp` remains exactly
`(1-alpha)*old + alpha*new`, where
`alpha=(1-cos(pi*(i+1)/(N+1)))/2`. Old-only prefixes and incoming-only tails
are retained. Actions already stale when received are discarded, and a delayed
control tick selects only the newest due waypoint rather than sending a burst.

RB-Y1 joint-mode action order is `right_arm_0..6`, `left_arm_0..6`, then
`right_gripper_0`, `left_gripper_0`. Arm positions are radians. Grippers use the
normalised LeRobot convention (1=open, 0=closed), so they are deliberately not
fed through the arm limiter. The default gripper mode is immediate passthrough;
an independent optional rate limiter is available.

Trajectory generation is disabled by default. See
`trajectory_postprocess.example.yaml`. With `limits_source=active_urdf`, live
use requires an exact `active_model` and `urdf_version`; the parser refuses a
generic URDF fallback and validates the complete 14-joint map and SI units.
Position, manufacturer velocity, and manufacturer acceleration limits come
from that versioned URDF. The named mild/balanced/strong task profile supplies
lower operational velocity/acceleration and jerk limits and is rejected if it
exceeds the URDF. `limits_source=explicit` still requires all four maps for all
enabled arm joints. The SDK model reports a 2 ms internal update period, but
the host-side 500 Hz loop still needs end-to-end timing validation;
`normal_min_time` remains an independent SDK trajectory setting.

The high-rate loop uses actual monotonic `dt`, starts from
`Rby1.get_joint_positions()` at reset, and falls back to the last command only
when a measurement read fails. Other robot adapters without a lightweight
reader fall back to `get_observation()`; if neither produces all arm joints and
there is no prior command, no command is sent. Call `client.reset_trajectory()`
after any external episode reset.

## gRPC camera image transport

The robot still captures each camera at the resolution and FPS configured under
`--robot.cameras`. The following client-only options transform camera images
after capture and immediately before gRPC serialization. The policy server
detects the transport metadata automatically and restores every image to its
original HWC RGB `uint8` shape before policy preprocessing.

Legacy behavior (the defaults):

```bash
lerobot-robot-client \
  ... \
  --image_resize_scale=1.0 \
  --jpeg_compression=false
```

Resize only (`640x480 -> 320x240 -> network -> 640x480`):

```bash
lerobot-robot-client \
  ... \
  --image_resize_scale=0.5 \
  --jpeg_compression=false
```

JPEG only (`640x480 -> JPEG -> network -> decode -> 640x480`):

```bash
lerobot-robot-client \
  ... \
  --image_resize_scale=1.0 \
  --jpeg_compression=true
```

Resize and JPEG
(`640x480 -> 320x240 -> JPEG -> network -> decode -> 640x480`):

```bash
lerobot-robot-client \
  ... \
  --image_resize_scale=0.5 \
  --jpeg_compression=true
```

`image_resize_scale` must satisfy `0 < scale <= 1.0`. JPEG quality is fixed at
85 and is intentionally not exposed as another CLI option. No matching policy
server option is needed:

```bash
rby1-policy-server --host=0.0.0.0 --port=8080 --fps=15
```

### Policies with a different state/action layout (`--policy_feature_map`)

Some checkpoints use a vector layout that differs from the robot's own feature
order. Example: the towel SmolVLA (`rby1_smolVLA_towl_261201`) is 17-D, with
both arms, both grippers and `torso_5`. The robot with `use_torso=true`
exposes 22 joints, torso first. `--policy_feature_map=<json>` names each policy
entry with a robot feature and holds the joints the policy does not command at
`fixed_actions`:

```bash
lerobot-robot-client ... --robot.use_torso=true \
  --policy_feature_map=policy_maps/towel_smolvla_17d.json
```

The client refuses to start, before sending any command, when:
- a mapped feature is missing on the robot (e.g. `use_torso=false`);
- the ready pose disagrees with `fixed_actions`;
- after connect, a held joint is more than `--fixed_action_tolerance_deg`
  (default 3) away from its fixed value.

### Dataset-specific camera conversion (`--camera_preprocess`)

The server only resizes camera images to the checkpoint's image shape (bilinear,
aspect ratio ignored, no padding). When the training dataset converted images in
another way, the client must apply the same conversion before transport.
`--camera_preprocess` maps a camera key to a preset in `camera_preprocess.py`
(gRPC backend only):

| Preset | Conversion (input RGB 480x640) | Output |
|---|---|---|
| `dxreal_front` | PIL bilinear resize to 320x240 | 240x320 |
| `dxreal_wrist_right` | `np.rot90(k=-1)` (clockwise), PIL bilinear to 180x240, pasted at x=70 on black | 240x320, cols 0-69 / 250-319 black |
| `dxreal_wrist_left` | same with `np.rot90(k=1)` (counter-clockwise) | same |

These reproduce `dxreal/dataset.py` `to_policy_image`, used for the towel datasets
`rby1_towel8_real` / `rby1_towel8_real_17d`. Use `--image_resize_scale=1.0`: the
images already have the policy resolution, so the server's restore/resize steps
leave them unchanged. See `../run_lerobot_robot_client_smolVLA_towel.sh`:

```bash
lerobot-robot-client ... \
  --camera_preprocess='{"camera1": "dxreal_front", "camera2": "dxreal_wrist_right", "camera3": "dxreal_wrist_left"}' \
  --image_resize_scale=1.0 --jpeg_compression=true
```

`--save_camera_images=true` saves the converted images, i.e. what the server
receives.

### Client camera-image capture

The client can asynchronously save the exact camera images sent with inference
requests. When JPEG transport is enabled, the writer reuses the transmitted
JPEG bytes instead of encoding each image again.

```bash
lerobot-robot-client \
  ... \
  --jpeg_compression=true \
  --save_camera_images=true \
  --camera_image_log_dir=logs/camera_capture \
  --camera_image_save_every_n=1
```

Each run creates a timestamped directory containing one subdirectory per camera
and a `manifest.jsonl` that maps image paths to observation timestamps and
timesteps. `camera_image_save_every_n` counts inference observations, not every
control-loop frame. Disk writes happen on a bounded background queue; capture
sets are dropped with a warning if the writer cannot keep up.
