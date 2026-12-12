# NEXT-FORGE Sim-to-Real Task-Board Digital Twin

NVIDIA Isaac Sim digital-twin and manipulation demos for the Robothon TBv2023 task board, developed as part of the NEXT-FORGE sim-to-real work.

<p align="center">
  <img src="docs/media/franka_demo.gif" alt="Franka robot pressing the button, moving the slider, retrieving the probe and prying the door open" width="49%">
  <img src="docs/media/web_interface.gif" alt="Browser interface streaming the headless digital twin while buttons, slider, door and camera are operated" width="49%">
</p>
<p align="center">
  <em>Left: Franka ST1&ndash;ST4 sequence (4&times; speed, rendered headless). Right: the browser interface driving the headless digital twin over SSH.</em>
</p>

The repository demonstrates three complementary modes:

1. a Franka robot performing a task-board sequence: press a button, move the slider, retrieve the probe, and open the door;
2. a keyboard-driven digital twin that reproduces physical sensor events in simulation; and
3. a ROS 2-enabled digital twin that publishes and receives task-board states over DDS.

All demos run either **graphically** (Isaac Sim window, keyboard control) or
**headless** on a shared GPU server over SSH, optionally producing PNG screenshots
and H.264 MP4 videos through offscreen RTX rendering. Headless execution is an
additional mode; the graphical behaviour is unchanged. See
[Headless operation](#headless-operation-shared-gpu-server-over-ssh).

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
| `taskboard_web_server.py` | Web interface for headless runs: live MJPEG stream of the main camera plus buttons for the board (red/blue button, slider, door), camera presets, scenario replay, pause, snapshots. |
| `taskboard_board.py` | Kinematic task-board model (part lookup, door hinge, sensor smoothing) shared by the keyboard/ROS 2 twin and the web interface. Import after `SimulationApp`. |
| `taskboard_runtime.py` | Shared CLI (`--headless`, capture, video options), output-directory layout, console log tee, and `metadata.json` writer. No Isaac Sim imports. |
| `taskboard_capture.py` | Offscreen RTX capture: dedicated USD camera, Replicator render product + RGB annotator, PNG writer, FFmpeg H.264 streaming recorder. |
| `scenarios/demo.json` | Deterministic timed task-board events for the headless digital twin. |
| `run_headless.sh` | Convenience launcher: `./run_headless.sh franka|twin|web [options]`. |

## Requirements

- NVIDIA Isaac Sim 6.0 or later; 6.0.1 is the tested and recommended version.
- NVIDIA RTX GPU.
- The `Task_Board_physics.usd` asset included in this repository.
- ROS 2 Jazzy for DDS topic inspection and external control.
- PyTorch 2.11.0 with a compatible CUDA and NCCL package set when PyTorch is required by the Isaac Sim installation.
- **FFmpeg** (`ffmpeg` and `ffprobe` on `PATH`) for `--record-video`. Ubuntu: `sudo apt install ffmpeg` (tested with FFmpeg 6.1.1, `libx264`). Not needed for physics-only or screenshot runs.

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

`TASKBOARD_LOG_DIR` defaults to the current working directory and applies to
legacy graphical runs only; with `--headless`, `--output-dir`, or any capture
option the CSV files go to `<output-dir>/logs/`.

## Headless operation (shared GPU server over SSH)

The demos run without a desktop, X11 forwarding, VNC, or any interactive
viewport. For interactive use there is a browser front end, see
[Web interface](#web-interface-live-camera--board-controls-in-the-browser). Headless mode uses Isaac Sim's standalone `SimulationApp` with
`headless=True`; physics is stepped without rendering, and the RTX renderer is
used **only** when screenshots or a video are requested (offscreen, through a
dedicated capture camera and a Replicator render product -- no desktop
screenshot tools are involved).

### Quick start

```bash
ssh student3@gpu-server
cd /data/eurobin/next-forge-sim2real-isaac-sim
export ROS_DOMAIN_ID=13          # unique per student, see "ROS 2 on a shared server"

# Physics-only Franka demo (ST1-ST4), no rendering at all
/data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_franka_press.py \
    --headless --output-dir ~/sim_output/franka

# Same, with screenshots (initial, st1..st4_complete, final, + every 100 steps)
/data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_franka_press.py \
    --headless --capture-images --capture-interval 100 \
    --output-dir ~/sim_output/images

# Same, with an H.264 MP4 of the whole run
/data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_franka_press.py \
    --headless --record-video --video-fps 30 \
    --output-dir ~/sim_output/video

# Headless digital twin driven by a scripted scenario
/data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_twin_keyboard.py \
    --headless --scenario scenarios/demo.json --output-dir ~/sim_output/twin
```

Or use the launcher, which picks a timestamped `~/sim_output/<demo>_<time>`
directory, adds `--headless`, and reports the detailed exit code from
`metadata.json`:

```bash
./run_headless.sh franka --capture-images --record-video
./run_headless.sh twin --record-video            # uses scenarios/demo.json
ISAAC_SIM_ROOT=/opt/isaac-sim ./run_headless.sh franka   # other install location
```

Run long jobs under `nohup`/`tmux` so an SSH drop does not kill them:

```bash
nohup ./run_headless.sh franka --record-video > ~/franka_run.log 2>&1 &
tail -f ~/franka_run.log
```

> The first headless start on a new account compiles RTX shaders into
> `~/.cache/ov` and can take a few minutes; later starts take ~15-30 s.

### Web interface (live camera + board controls in the browser)

`taskboard_web_server.py` is the interactive counterpart of the scripted
headless runs: it starts the digital twin headless and serves a web page with
the **main camera as a live MJPEG stream** and **buttons for the board**. No
X11, VNC or desktop is involved; frames come from the same offscreen RTX
capture camera that `--record-video` uses.

```bash
cd /data/eurobin/next-forge-sim2real-isaac-sim
export ROS_DOMAIN_ID=13
/data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_web_server.py --port 8080
#   or:  ./run_headless.sh web --port 8080
```

The server binds to `127.0.0.1` by default. From a laptop, forward the port
through SSH and open <http://localhost:8080/>:

```bash
ssh -L 8080:localhost:8080 student3@gpu-server
```

![Web interface: live camera stream with board, camera and simulation controls](docs/media/web_interface.jpg)

(`--host 0.0.0.0` exposes the page on the network instead; anyone who can
reach the port can then drive the board.)  The page can be opened while Isaac
Sim is still starting; it shows "starting ..." until the first frame arrives
(a few seconds, or minutes on the first start of an account while RTX shaders
compile).

The page offers:

* **Red / blue button** -- hold (press and release like the physical button) or tap (press + automatic release after 15 steps).
* **Slider** -- range control, step buttons, min/centre/max.
* **Door** -- open / close and a partial-angle range control.
* **Camera** -- orbit left/right, higher/lower, zoom, and presets (default, top, front, buttons, slider, door). The presets are computed from the asset geometry.
* **Simulation** -- pause/resume, reset all sensors, replay a scenario from `scenarios/*.json` (events are scheduled relative to the current step), save a snapshot PNG, shut the server down.
* **State and event log** -- reported vs. rendered sensor values, step / simulated time, stream fps, viewers, ROS 2 status, and the same `timestamp,sensor,value,note` events that go to `logs/events.csv`.
* Keyboard shortcuts identical to `taskboard_twin_keyboard.py` (`1`/`2` hold the buttons, arrows move the slider / door, `R` resets, `Space` pauses).

Options: `--port` (8080), `--host` (127.0.0.1), `--stream-fps` (15; frames
are only rendered at that rate while a browser is connected, 1 fps otherwise),
`--stream-width/--stream-height` (960x540), `--jpeg-quality` (80), `--no-ros`,
plus the common `--camera-eye/--camera-target`, `--renderer`, `--max-steps`,
`--output-dir`, and the capture options (`--record-video`, `--capture-images`)
which record the session from the same camera the page shows.

ROS 2 works as in the twin: web events are published on
`/task_board/{red_button,blue_button,slider,door}` and messages received on
those topics (e.g. from `taskboard_ros_publisher.py` or a physical board
bridge) move the board and appear in the page's event log with note `ros`.

The HTTP API behind the page is plain JSON and can be scripted:

```bash
curl -s localhost:8080/api/state
curl -s -X POST localhost:8080/api/sensor -H 'Content-Type: application/json' -d '{"sensor":"door","value":1.0}'
curl -s -X POST localhost:8080/api/pulse  -H 'Content-Type: application/json' -d '{"sensor":"red_button","steps":15}'
curl -s -X POST localhost:8080/api/camera -H 'Content-Type: application/json' -d '{"preset":"door"}'
curl -s -X POST localhost:8080/api/scenario -H 'Content-Type: application/json' -d '{"name":"demo"}'
curl -s localhost:8080/frame.jpg -o frame.jpg          # single frame; /stream.mjpg is the stream
```

Measured on the RTX 4090: a 960x540 stream at 15 fps uses about 4.2 GB of GPU
memory and roughly 60 % of one CPU core; the simulation keeps real-time pacing
(60 Hz physics) while streaming. Run it under `tmux` or `nohup` so an SSH drop
does not stop it; the **Shut down server** button (or `POST /api/shutdown`)
ends the run cleanly and writes `metadata.json`.

### Command-line options (both demos)

| Option | Meaning |
|---|---|
| `--headless` | No window / UI. Physics-only stepping unless capture is requested. |
| `--max-steps N` | Stop after `N` simulation steps (deterministic; never wall-clock). Without it the Franka demo stops `--done-hold-steps` (120) steps after ST4 in headless mode, and the twin stops after its scenario (last event + `settle_steps`), or after 3000 steps under ROS 2 control. |
| `--output-dir DIR` | Where `logs/`, `images/`, `videos/`, `metadata.json` go. Defaults to `~/sim_output/<demo>_<timestamp>` when `--headless` or any capture option is given. Without any of these the scripts keep their legacy behaviour (CSV next to the current directory / `TASKBOARD_LOG_DIR`). |
| `--capture-images` | Save PNGs: `initial.png`, `final.png`, Franka `st1_complete.png` ... `st4_complete.png`. |
| `--capture-interval STEPS` | Also save `frame_000001.png`, `frame_000002.png`, ... every `STEPS` steps. |
| `--image-width/--image-height` | Screenshot resolution (default 1280x720). |
| `--record-video` | Record `videos/simulation.mp4` (H.264, `yuv420p`, `+faststart`). |
| `--video-fps F` | Video frame rate (default 30). Frames are scheduled from **simulation time** (`step x physics_dt`), so the MP4 duration equals simulated time and physics never depends on this value. |
| `--video-width/--video-height` | Video resolution (default 1280x720; rounded down to even values). |
| `--video-codec` | `libx264` (default, CPU) or `h264_nvenc` (GPU encoder). |
| `--rt-subframes N` | RTX sub-frames per captured frame (default 1; raise for cleaner path-traced images). |
| `--camera-eye X,Y,Z` / `--camera-target X,Y,Z` | Capture/viewport framing. Same semantics as `TASKBOARD_CAMERA_EYE` / `TASKBOARD_CAMERA_TARGET` (CLI wins over env). |
| `--capture-fixed-camera` | Keep the startup framing for the whole run instead of following the viewport (e.g. the ST4 door close-up). |
| `--renderer` | `RealTimePathTracing` (Isaac default), `RaytracedLighting` (faster), `PathTracing`. |

Digital-twin only: `--scenario FILE.json`, `--no-demo`, `--controller-wait S`,
`--settle-steps N`, `--realtime`. Franka only: `--done-hold-steps N`.

`TASKBOARD_SHOTS=<dir>` (viewport screenshots at ST4 moments) keeps working in
both modes, independently of `--capture-images`.

### How capture works (Isaac Sim 6.0.1)

* `taskboard_capture.py` creates `/World/CaptureCamera` (a `UsdGeom.Camera`
  with the default viewport intrinsics) and frames it with
  `isaacsim.core.rendering_manager.ViewportManager.set_camera_view`.
* One `omni.replicator.core` render product (+ `rgb` annotator) is created per
  distinct resolution; screenshots and video share one product when their
  sizes match, so no redundant RTX contexts are allocated.
* Frames are rendered on demand with `rep.orchestrator.step(delta_time=0.0)`,
  which draws the current state **without advancing the timeline** -- physics
  stepping (`World.step(render=False)` in headless mode) and capture
  scheduling are fully separated.
* Empty or uniform frames are detected and re-rendered; a persistent blank
  frame raises an error instead of producing black images.
* Video frames are streamed to an FFmpeg subprocess (`rawvideo` on stdin), so
  memory use is bounded by the OS pipe. The file is written as
  `simulation.mp4.part` and renamed only after FFmpeg exits successfully with at
  least one frame; on any failure the partial file is deleted and the run exits
  with code 3. `ffprobe` results (codec, size, fps, frame count, duration) are
  stored in `metadata.json`.
* Deprecated APIs (`omni.isaac.*`, the removed `isaacsim.sensors.camera.Camera`
  wrapper) are not used.

### Output directory structure

```text
~/sim_output/franka_20261021_161500/
├── logs/
│   ├── simulation.log      # everything the demo printed (Kit's own log stays in ~/.nvidia-omniverse/logs)
│   ├── contacts.csv        # Franka: PhysX contact pairs (same columns as before)
│   ├── events.csv          # Twin: timestamp,sensor,value,note (same columns as before)
│   └── ffmpeg.log          # only with --record-video
├── images/
│   ├── initial.png
│   ├── st1_complete.png ... st4_complete.png   # Franka milestones
│   ├── final.png
│   └── frame_000001.png ...                    # --capture-interval
├── videos/
│   └── simulation.mp4
└── metadata.json
```

`metadata.json` records the demo, status (`completed`, `interrupted`,
`output_failed`, `failed`), exit code, Isaac Sim version, user/host, ROS domain,
start/end timestamps, simulation steps and simulated seconds, physics dt, all
simulation and capture parameters, per-stage results (Franka `ST1`..`ST4`,
final door angle; twin event counts and final sensor state), and the relative
paths of every output file.

CSV contents and schemas are unchanged; only their location moves into
`logs/` when an output directory is in use.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Run completed. |
| 1 | Simulation error (traceback in `logs/simulation.log`). |
| 3 | Simulation ran but rendering/encoding failed (no partial MP4 is left behind). |
| 130 | Interrupted with Ctrl-C (outputs are still finalised). |

`python.sh` itself only reports 0 or 1 (it wraps the interpreter); the detailed
code is always in `metadata.json` and is re-emitted by `run_headless.sh`.
Non-zero exits use Isaac Sim 6's `SimulationApp.close(exit_code=...)`, which
flushes stdio and terminates the process; the GPU context is released by the
driver on exit.

### Headless digital twin: control sources

In headless mode there is no keyboard. The board is driven by, in order:

1. **ROS 2 messages** on the unchanged topics `/task_board/{red_button,blue_button,slider,door}`
   (`std_msgs/Bool`, `std_msgs/Float32`). The `rclpy` subscriber thread keeps
   running; messages are applied on the simulation thread every step.
2. **A scenario file** (`--scenario scenarios/demo.json`): timed events in
   simulation steps (60 Hz physics by default, so step 180 = 3.0 s):

   ```json
   {
     "settle_steps": 120,
     "events": [
       {"step": 30,  "sensor": "blue_button", "value": true},
       {"step": 60,  "sensor": "blue_button", "value": false},
       {"step": 100, "sensor": "slider",      "value": 0.8},
       {"step": 180, "sensor": "door",        "value": 1.0}
     ]
   }
   ```

   Scenario events take the **same path as key presses**: they are published
   on the ROS 2 topics and the twin's own subscriber applies them (so external
   `ros2 topic echo` listeners see them too). Without ROS 2 they are applied
   directly. The run ends `settle_steps` after the last event. Scenario files
   are validated (known sensors, numeric steps/values) before the simulation
   starts.
3. **Built-in demo**: with neither `--scenario` nor an external ROS 2 publisher
   detected within `--controller-wait` seconds (default 2 s), the twin replays
   the same events as `scenarios/demo.json`. Use `--no-demo` for pure ROS 2
   control (the loop is then paced to real time and stops at `--max-steps`,
   default 3000).

```bash
# Terminal 1 (student): headless twin waiting for an external controller
export ROS_DOMAIN_ID=13
/data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_twin_keyboard.py \
    --headless --no-demo --max-steps 3600 --record-video --output-dir ~/sim_output/twin_ros

# Terminal 2 (same student, same ROS_DOMAIN_ID)
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=13
python3 taskboard_ros_publisher.py --blue 1
python3 taskboard_ros_publisher.py --slider 0.9 --door 1.0
```

### ROS 2 on a shared server

ROS 2 discovers every node in the same DDS domain on the host (and the LAN).
Seven students on one machine with the default domain would see and drive each
other's boards. Give every student a **unique `ROS_DOMAIN_ID`** (0-101) and
set it in **every** terminal (Isaac Sim and `ros2` CLI alike):

```bash
# ~/.bashrc of student3
export ROS_DOMAIN_ID=13
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

Suggested allocation: `student1`->11, `student2`->12, ..., `student7`->17.
Wait for the twin to print `ROS 2 node 'taskboard_twin' active` before
publishing; DDS discovery of a new publisher then takes well under a second
(one-shot `ros2 topic pub --once` and `taskboard_ros_publisher.py` calls were
verified against a running headless twin). The twin logs the rclpy location,
RMW implementation and domain id it is using, which is the first thing to
compare when messages do not arrive.
Optionally add `export ROS_LOCALHOST_ONLY=1` to keep DDS traffic off the LAN
entirely. No fixed TCP/UDP ports are opened by the demos; DDS picks its ports
from the domain ID.

### Multi-user notes

* Assets are resolved relative to the repository (`Task_Board_physics.usd` next
  to the scripts); `TASKBOARD_USD` overrides. No user home directories are
  hard-coded.
* Outputs go to `--output-dir` or `~/sim_output/...`; nothing is written into
  the Isaac Sim installation or the shared repository. Shader caches, Kit logs
  and extension data live in the user's own `~/.cache/ov`,
  `~/.nvidia-omniverse` and `~/.local/share/ov`.
* No root, `sudo`, or Docker group membership is needed.
* The RTX 4090 has 24 GB. Measured on this server (Isaac Sim 6.0.1): the
  headless Franka demo uses about 4.6 GB of GPU memory (physics only) and the
  headless twin with a 1280x720 video about 3.1 GB; memory returns to idle
  (~160 MB) when a run exits. Check `nvidia-smi` before starting, avoid several
  rendering jobs at once (they slow each other down far more than physics-only
  jobs), and keep one render product per run (the scripts already share one
  between images and video when the resolutions match).

### Retrieving results

```bash
# From your laptop
scp -r student3@gpu-server:~/sim_output/franka_20261021_161500 ./
rsync -avz --progress student3@gpu-server:~/sim_output/ ./sim_output/

# Only the video and the metadata
rsync -avz student3@gpu-server:'~/sim_output/*/videos/*.mp4' ./videos/
```

Validate a video on the server:

```bash
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames,duration \
  -of default=noprint_wrappers=1 ~/sim_output/video/videos/simulation.mp4
```

### Troubleshooting

| Symptom | What to check |
|---|---|
| `There was an error running python` right after start, log shows `Vulkan`/`RTX` errors | Another process may hold the GPU, or the driver is unhealthy. `nvidia-smi`; wait for other render jobs; try `--renderer RaytracedLighting`. |
| CUDA/Vulkan out-of-memory, or `offscreen rendering produced empty/blank frames` | Too many simultaneous renders on the GPU, or a very large resolution. Lower `--video-width/--video-height`, run physics-only, or wait for other users' jobs. |
| `FFmpeg is required for --record-video but was not found` | Install FFmpeg (`sudo apt install ffmpeg`) or put a static `ffmpeg` binary on `PATH`. |
| `ffmpeg exited early` / exit code 3 | See `logs/ffmpeg.log`. Unsupported `--video-codec`? Use the default `libx264`. `h264_nvenc` needs an NVENC-capable driver. |
| Run stops immediately with `reached --max-steps` | `--max-steps` is in simulation steps (60 per simulated second); the full Franka demo needs about 4100 steps. |
| First run takes minutes before anything happens | RTX shader compilation into `~/.cache/ov`; subsequent starts are fast. |
| `[twin] ROS 2 unavailable` | The `isaacsim.ros2.bridge` extension could not load its libraries. Check `ROS_DISTRO=jazzy`, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`, and that `/opt/ros/jazzy` (if sourced) matches Isaac Sim's Python 3.12. |
| Another student's `ros2 topic pub` moves your board | Both terminals share a DDS domain. Set a unique `ROS_DOMAIN_ID` everywhere. |
| Ctrl-C leaves no video | Ctrl-C is handled: the video is finalised and status becomes `interrupted` (exit 130). A second Ctrl-C during finalisation aborts and removes the partial file. |
| Output directory not writable | `--output-dir` must be in your home or another writable location; never the Isaac Sim installation or the shared repository. |

Kit's own logs (renderer, extensions) are in
`~/.nvidia-omniverse/logs/Kit/Isaac-Sim/6.0/`.

### Validation status (Isaac Sim 6.0.1, RTX 4090, 2026-10-21)

Executed successfully on the target server, headless over SSH with no display:

| Test | Result |
|---|---|
| Franka ST1-ST4, headless, physics only | 4090 steps, ST1 SUCCESS (3.2 mm), ST4 SUCCESS (102.7 deg), `contacts.csv` identical in size to the graphical runs, exit 0 |
| Franka ST1-ST4 with `--capture-images --capture-interval 500 --record-video` | 14 PNGs (initial, st1-st4_complete, final, 8 interval frames); MP4 h264 1280x720 30 fps, 2046 frames = 68.2 s (= 4090 steps / 60 Hz), exit 0 |
| Twin, `--scenario scenarios/demo.json`, images + video | 600 steps, 8 events in `events.csv`, 301-frame 10.03 s MP4, exit 0 |
| Twin, built-in demo fallback (no scenario, no external publisher) | control mode `demo`, 8 events, exit 0 |
| Twin under external ROS 2 control (`--no-demo`), domain 0 and 42 | late-joining Python node matched in 0.1 s; `ros2 topic pub --once`, `taskboard_ros_publisher.py` one-shots and `--pulse-red` all logged |
| Bad `--video-codec` | status `output_failed`, exit 3 via `run_headless.sh`, no partial MP4 left |
| Ctrl-C during a video recording | final.png written, MP4 finalised (186 frames = 6.2 s for 370 steps), status `interrupted`, exit 130 |
| GPU release | memory back to idle after every run |

Not executed in this validation: **graphical mode** (no X display was reachable
from the test account). The graphical code path is unchanged apart from the
shared argument parsing and the optional capture hooks, which are inactive
without `--capture-images` / `--record-video`.

## 1. Franka robot demo

Run the manipulation sequence with Isaac Sim 6.0.1. No environment variable is required — the task-board asset is loaded from the repository automatically:

```bash
cd /data/eurobin/next-forge-sim2real-isaac-sim
/data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_franka_press.py
```

The Franka robot executes:

- ST1 — press the blue button;
- ST2 — move the slider to a target position;
- ST3 — drop the pressing pin and retrieve the `Probe` from its holder;
- ST4 — use the retrieved probe as a lever, sliding its tip under the cover's free edge and prying the hinged cover open past vertical.

| ST1 — press button | ST2 — move slider | ST3 — retrieve probe | ST4 — pry door open |
|---|---|---|---|
| ![ST1 complete](docs/media/franka_st1_complete.jpg) | ![ST2 complete](docs/media/franka_st2_complete.jpg) | ![ST3 complete](docs/media/franka_st3_complete.jpg) | ![ST4 complete](docs/media/franka_st4_complete.jpg) |

*Frames from `--capture-images` (`images/st1_complete.png` ... `st4_complete.png`) of a headless run.*

The board components use PhysX joints, including the spring-loaded button, prismatic slider, and the cover hinge. PhysX contact pairs are logged to:

```text
taskboard_contacts_press_then_slider_<timestamp>.csv
```

With `--output-dir` (or `--headless`) the same CSV is written as `<output-dir>/logs/contacts.csv` with identical columns.

Useful parameters near the top of the script include `BOARD_POS`, `DOOR_OPEN_DEG`, and the `D_ST*` phase durations.

> **Startup camera framing.** The viewport opens already framed on the task board
> and robot (an oblique close view) instead of the default distant view, so no
> manual zooming is needed. Override with `TASKBOARD_CAMERA_EYE="x,y,z"` and/or
> `TASKBOARD_CAMERA_TARGET="x,y,z"` (defaults are derived from the board pose).
> Set `TASKBOARD_SHOTS=<dir>` to save startup/ST4 validation screenshots.
> For offscreen PNG/MP4 output in any mode use `--capture-images` / `--record-video`
> (the capture camera follows the same framing and the ST4 close-up cut).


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

Click the Isaac Sim viewport so that it has keyboard focus. (For servers without
a display use `--headless` with a scenario file or ROS 2 control, see
[Headless digital twin](#headless-digital-twin-control-sources).)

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

The same topic interface is used for keyboard events, scripted scenario events, ROS 2 test messages, and future micro-ROS messages from the physical task board. On a shared server set a unique `ROS_DOMAIN_ID` per user in every terminal (see [ROS 2 on a shared server](#ros-2-on-a-shared-server)).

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

## Notes

- The USD asset already uses `metersPerUnit = 1.0`; do not scale it again.
- If a script cannot find the board asset, check `TASKBOARD_USD`.
- The ROS 2 state interface is intentionally shared by keyboard input, external DDS messages, and future physical-board integration.
- CSV event logging provides a simple timestamped record for replay, validation, and sim-to-real analysis.
