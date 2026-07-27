# NEXT-FORGE Sim-to-Real Task-Board Digital Twin

NVIDIA Isaac Sim digital-twin and manipulation demos for the Robothon TBv2023 task board, developed as part of the NEXT-FORGE sim-to-real work.

The repository demonstrates three complementary modes:

1. a Franka robot performing a task-board sequence: press a button, move the slider, retrieve the probe, and open the door;
2. a keyboard-driven digital twin that reproduces physical sensor events in simulation; and
3. a ROS 2-enabled digital twin that publishes and receives task-board states over DDS.

## Compatibility

### Recommended

Use **NVIDIA Isaac Sim 6.0 or later**. The current repository has been tested successfully with:

- Isaac Sim 6.0.1;
- Ubuntu 24.04.4 with kernel `7.0.0-28-generic`;
- NVIDIA driver 595.84;
- ROS 2 Jazzy;
- Python 3.12 supplied by Isaac Sim;
- PyTorch 2.11.0 with CUDA 12.8;
- an NVIDIA GeForce RTX 4090.

The tested Isaac Sim 6.0.1 configuration starts the RTX renderer, runs the task-board simulation, loads ROS 2 Jazzy, and exchanges task-board states through DDS.

### Legacy Isaac Sim 5.1

The original implementation and commands for Isaac Sim 5.1 are retained below for reproducibility. However, 5.1 is no longer the recommended configuration. On newer systems and NVIDIA driver branches, Isaac Sim 5.1 may fail during RTX renderer startup even when the same project works with Isaac Sim 6.0.1.

## Contents

| File | Description |
|---|---|
| `Task_Board_physics.usd` | Baked task-board asset, flattened in meters, Z-up, approximately 290 × 184 × 108 mm, with materials included. |
| `taskboard_franka_press.py` | Franka manipulation demo covering the ST1–ST4 task sequence. |
| `taskboard_twin_keyboard.py` | Keyboard- and ROS 2-driven digital twin that reflects external sensor events and writes an event log. |
| `taskboard_ros_publisher.py` | Helper ROS 2 publisher for interactive and one-shot testing of the task-board topics. |

## Requirements

- NVIDIA Isaac Sim 6.0 or later; 6.0.1 is the tested and recommended version.
- NVIDIA RTX GPU.
- The `Task_Board_physics.usd` asset included in this repository.
- ROS 2 Jazzy for DDS topic inspection and external control.
- PyTorch 2.11.0 with a compatible CUDA and NCCL package set when PyTorch is required by the Isaac Sim installation.

The demos are standalone Isaac Sim applications and must be launched with Isaac Sim's bundled Python rather than the system Python.


## Isaac Sim 6.0.1 installation

Download and extract Isaac Sim 6.0.1, then run its post-installation script:

```bash
wget https://downloads.isaacsim.nvidia.com/isaac-sim-standalone-6.0.1-linux-x86_64.zip
unzip isaac-sim-standalone-6.0.0-linux-x86_64.zip -d /data/isaac-sim/isaac-sim-6.0.1/
cd /data/isaac-sim/isaac-sim-6.0.1
./post_install.sh
```

### PyTorch and NCCL compatibility fix

This is a **PyTorch/NCCL fix, not a TensorFlow fix**.

A user-level PyTorch 2.9.0 installation with NCCL 2.27.5 caused the deprecated Isaac extension `omni.isaac.ml_archive` to fail with:

```text
libtorch_cuda.so: undefined symbol: ncclDevCommCreate
```

The issue was resolved by replacing the older user-level packages with the Isaac Sim 6.0-compatible PyTorch 2.11 CUDA 12.8 build:

```bash
cd /data/isaac-sim/isaac-sim-6.0.1

./python.sh -m pip install \
  --user \
  --upgrade \
  --force-reinstall \
  --no-cache-dir \
  torch==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

The tested working environment reported:

```text
Torch:        2.11.0+cu128
Torch CUDA:   12.8
NCCL package: 2.28.9
CUDA usable:  True
GPU:          NVIDIA GeForce RTX 4090
```

### Optional TorchVision compatibility fix

If an older TorchVision package remains after upgrading PyTorch, importing it may fail with:

```text
RuntimeError: operator torchvision::nms does not exist
```

Install the package versions paired with PyTorch 2.11:

```bash
cd /data/isaac-sim/isaac-sim-6.0.1

./python.sh -m pip uninstall -y torchvision torchaudio

./python.sh -m pip install \
  --user \
  --no-cache-dir \
  --no-deps \
  torchvision==0.26.0 \
  torchaudio==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

## Project setup

The `Task_Board_physics.usd` asset ships inside this repository. `taskboard_franka_press.py` resolves it **relative to the script location** (`Path(__file__)`), so a normal checkout runs without setting any asset variable — regardless of the current working directory.

Set `TASKBOARD_USD` only to point at an alternative task-board asset:

```bash
# Optional: use a different task-board USD (absolute path recommended).
export TASKBOARD_USD=/absolute/path/to/alternative_board.usd

# Optional: choose where CSV logs are written (defaults to the current directory).
export TASKBOARD_LOG_DIR=/path/to/logs
```

`TASKBOARD_LOG_DIR` defaults to the current working directory.

## 1. Franka robot demo

Run the manipulation sequence with Isaac Sim 6.0.1. No environment variable is required — the task-board asset is loaded from the repository automatically:

```bash
cd /data/eurobin/next-forge-sim2real-isaac-sim
/data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_franka_press.py
```

The script may also be launched from any directory by its absolute path; the asset still resolves to the repository copy:

```bash
/data/isaac-sim/isaac-sim-6.0.1/python.sh \
  /data/eurobin/next-forge-sim2real-isaac-sim/taskboard_franka_press.py
```

To load a different task-board asset, set `TASKBOARD_USD` (optional override):

```bash
TASKBOARD_USD=/absolute/path/to/alternative_board.usd \
  /data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_franka_press.py
```

The Franka robot executes:

- ST1 — press the blue button;
- ST2 — move the slider to a target position;
- ST3 — release the pin and retrieve the `Probe` from its holder;
- ST4 — grasp the cover handle nut and pull the hinged cover open.

The board components use PhysX joints, including the spring-loaded button, prismatic slider, and the cover hinge. PhysX contact pairs are logged to:

```text
taskboard_contacts_press_then_slider_<timestamp>.csv
```

Useful parameters near the top of the script include `BOARD_POS`, `DOOR_OPEN_DEG`, and the `D_ST*` phase durations.

> **Startup camera framing.** The viewport opens already framed on the task board
> and robot (an oblique close view) instead of the default distant view, so no
> manual zooming is needed. Override with `TASKBOARD_CAMERA_EYE="x,y,z"` and/or
> `TASKBOARD_CAMERA_TARGET="x,y,z"` (defaults are derived from the board pose).
> Set `TASKBOARD_SHOTS=<dir>` to save startup/ST4 validation screenshots.

> **ST4 is physically contact-driven.** The cover hinge is a *free*, lightly
> damped revolute joint with **no** opening drive target — the state machine
> never commands the hinge. In ST4 the Franka returns to a home configuration,
> approaches and grasps the handle nut, and only begins the hinge-consistent
> opening arc **after real PhysX contact is confirmed** (contact report on the
> cover rigid body). The cover rotates purely as a physical consequence of the
> grasp. A safety check asserts the cover stays closed until contact is acquired,
> and ST4 reports SUCCESS/FAILED from the *measured* cover angle — it never
> teleports the hinge open. (An earlier version drove the hinge open on a timer,
> which looked telekinetic; that autonomous drive was removed.)

> **Asset correction (cover handle):** the task-board USD was corrected so the
> cover handle nut (`tn__DoorHandleNut_nDB`) is part of the hinged cover
> (`Door`) rigid body and follows the cover during ST4. Previously the handle
> was authored as a sibling of the cover, so it stayed fixed in world space
> while the cover opened. This is a model-authoring fix in
> `Task_Board_physics.usd`, not a change to the robot motion code.

### Isaac Sim 6 API migration (Franka manipulation)

`taskboard_franka_press.py` is **validated with Isaac Sim 6.0.1**. The full ST1–ST4
sequence (button press, slider drag, probe retrieval, and door open) runs to
completion and PhysX contact pairs are logged as before.

Isaac Sim 6 reorganized the Franka manipulation example. The Isaac Sim 5.1 API

```python
from isaacsim.robot.manipulators.examples.franka import Franka
from isaacsim.robot.manipulators.examples.franka.controllers.rmpflow_controller import RMPFlowController
```

was removed. Its replacement lives in the **experimental manipulators examples
extension**, which must be enabled at runtime before the class can be imported:

```python
from isaacsim.robot.experimental.manipulators.examples.franka.franka import Franka
```

Accordingly, the legacy failure

```text
ModuleNotFoundError: No module named 'isaacsim.robot.manipulators.examples'
```

is expected on Isaac Sim 6 and is resolved by the port. The experimental class
replaces the RMPflow controller with a differential-inverse-kinematics Cartesian
interface (`set_end_effector_pose`, `set_gripper_position`, `open_gripper`,
`close_gripper`). The script now selects the correct backend automatically
through guarded imports, so the same file runs on both Isaac Sim 5.1 (legacy
`Franka` + `RMPFlowController`) and Isaac Sim 6.x (experimental `Franka` +
Cartesian control). It prints a short startup diagnostic showing the detected
backend, the selected `Franka` class, the motion-control method, and the robot
prim path.

**This migration is purely an Isaac Sim API change and is unrelated to MoveIt.**
The demo remains a self-contained Isaac Sim standalone application; it does not
use MoveIt, ROS motion planning, or any external robot-control dependency.

## 2. Keyboard digital twin

Launch the task-board digital twin:

```bash
cd /data/eurobin/next-forge-sim2real-isaac-sim
/data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_twin_keyboard.py
```

Click the Isaac Sim viewport so that it has keyboard focus.

| Key | Action |
|---|---|
| `1` / `2` | Hold and release the red or blue button. |
| `Left` / `Right` | Move the slider in the −Y or +Y direction. |
| `Up` / `Down` | Open or close the door. |
| `R` | Reset all sensors to their resting state. |
| `H` | Print the keyboard controls. |
| `Esc` | Exit the application. |

Every state change is printed and written to `taskboard_twin_events.csv` using the fields:

```text
timestamp, sensor, value, note
```

Useful parameters include `DOOR_OPEN_DEG`, `SLIDER_STEP`, `SLIDER_RAMP`, and `DOOR_RAMP`.

## 3. ROS 2 integration with Isaac Sim 6.0.1

`taskboard_twin_keyboard.py` starts a ROS 2 node named `taskboard_twin` when ROS 2 Jazzy is available.

| Topic | Type | Meaning |
|---|---|---|
| `/task_board/red_button` | `std_msgs/msg/Bool` | Red button pressed or released. |
| `/task_board/blue_button` | `std_msgs/msg/Bool` | Blue button pressed or released. |
| `/task_board/slider` | `std_msgs/msg/Float32` | Slider position normalized to `0.0..1.0`. |
| `/task_board/door` | `std_msgs/msg/Float32` | Door position normalized to `0.0..1.0`. |

The same topic interface is used for keyboard events, ROS 2 test messages, and future micro-ROS messages from the physical task board.

### Terminal 1 — run the digital twin

The recommended tested configuration uses the native ROS 2 Jazzy environment:

```bash
source /opt/ros/jazzy/setup.bash

cd /data/eurobin/next-forge-sim2real-isaac-sim
/data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_twin_keyboard.py
```

Expected output includes the ROS 2 bridge startup and an active task-board node:

```text
[ext: isaacsim.ros2.bridge-5.1.2] startup
[twin] ROS 2 node 'taskboard_twin' active on /task_board/{red_button,blue_button,slider,door}
```

### Terminal 2 — inspect the ROS 2 topics

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic list
ros2 topic echo /task_board/blue_button
```

Pressing and releasing key `2` in the Isaac Sim viewport produces messages such as:

```text
data: true
---
data: false
---
```

You can also publish external test states:

```bash
ros2 topic pub --once /task_board/blue_button std_msgs/msg/Bool "{data: true}"
ros2 topic pub --once /task_board/blue_button std_msgs/msg/Bool "{data: false}"
ros2 topic pub --once /task_board/slider std_msgs/msg/Float32 "{data: 0.9}"
ros2 topic pub --once /task_board/door std_msgs/msg/Float32 "{data: 1.0}"
```

Or use the helper publisher:

```bash
source /opt/ros/jazzy/setup.bash
python3 taskboard_ros_publisher.py --interactive
```

One-shot examples:

```bash
python3 taskboard_ros_publisher.py --pulse-red
python3 taskboard_ros_publisher.py --blue 1
python3 taskboard_ros_publisher.py --blue 0
python3 taskboard_ros_publisher.py --slider 0.9
python3 taskboard_ros_publisher.py --door 1.0
```

## Legacy Isaac Sim 5.1 instructions

The original 5.1 launch method uses Isaac Sim's internal Jazzy libraries in a terminal where the system ROS installation is not sourced:

```bash
cd /data/eurobin/next-forge-sim2real-isaac-sim

export LD_LIBRARY_PATH=/data/isaac-sim-5.1/exts/isaacsim.ros2.bridge/jazzy/lib:$LD_LIBRARY_PATH
/data/isaac-sim-5.1/python.sh taskboard_twin_keyboard.py
```

Use a second terminal for the system ROS 2 command-line tools:

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic list
ros2 topic echo /task_board/blue_button
```

Isaac Sim 5.1 remains documented for reproducibility, but Isaac Sim 6.0 or later is recommended for current deployments.

## Troubleshooting

### `libtorch_cuda.so: undefined symbol: ncclDevCommCreate`

A conflicting user-level PyTorch/NCCL installation is being loaded. Reinstall PyTorch 2.11.0 with the CUDA 12.8 wheel as shown in the compatibility-fix section.

### `RuntimeError: operator torchvision::nms does not exist`

TorchVision does not match the installed PyTorch version. Use TorchVision 0.26.0 with PyTorch 2.11.0.

### `ModuleNotFoundError: No module named 'rclpy'`

Source ROS 2 Jazzy before launching Isaac Sim 6.0.1:

```bash
source /opt/ros/jazzy/setup.bash
```

Then confirm the import with Isaac Sim's `python.sh`.

### RTX renderer crash under Isaac Sim 5.1

If Isaac Sim 5.1 crashes inside RTX libraries during application startup, test the same project with Isaac Sim 6.0.1. On the tested machine, 6.0.1 ran successfully with the same RTX 4090, kernel, and NVIDIA driver environment that caused 5.1 to fail.

## Notes

- The USD asset already uses `metersPerUnit = 1.0`; do not scale it again.
- If a script cannot find the board asset, check `TASKBOARD_USD`.
- The ROS 2 state interface is intentionally shared by keyboard input, external DDS messages, and future physical-board integration.
- CSV event logging provides a simple timestamped record for replay, validation, and sim-to-real analysis.
