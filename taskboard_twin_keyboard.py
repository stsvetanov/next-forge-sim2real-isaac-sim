#!/usr/bin/env python3
r"""
Task Board DIGITAL TWIN -- keyboard-driven, mirrors the physical board.

This is a minimal stand-in for the ROS 2 / micro-ROS Task Board Recorder
(hpcbg/ERTiRoB). The physical M5StickC PLUS2 board publishes sensor events
(button pressed, slider moved, door opened). Here those events are produced by
the keyboard instead, and the SIMULATED board reflects them in real time -- so a
press on the physical port shows up as a press in Isaac Sim. No robot is loaded;
the board is the mirror, not the manipulator.

Every event is logged as  timestamp -> event  (console + CSV), exactly the shape
a recorder needs. Keyboard input publishes ROS 2 messages; the ROS subscriber
feeds those messages back into the Isaac update loop, so the rendered model is
changed by the received board message. If ROS 2 is unavailable, keyboard input
falls back to the same local event path for offline use.

KEYS
    1            red button   (hold = pressed, release = up)
    2            blue button  (hold = pressed, release = up)
    Left / Right slide the slider  (-Y / +Y)
    Up / Down    open / close the door
    R            reset all sensors to rest
    H            print this help
    Esc          quit

Run from Isaac Sim:
    ./python.sh /path/to/taskboard_twin_keyboard.py

HEADLESS (no window, no keyboard) -- see README "Headless operation":
    ./python.sh taskboard_twin_keyboard.py --headless --scenario scenarios/demo.json \
        --output-dir ~/sim_output/twin [--capture-images] [--record-video]

    In headless mode the board is driven by, in order of precedence:
      1. ROS 2 messages on /task_board/{red_button,blue_button,slider,door}
         (same topics and message types as the graphical mode);
      2. a --scenario JSON file of timed events ({"step": N, "sensor": ..., "value": ...});
      3. a built-in deterministic demo scenario when no external ROS 2 publisher
         is detected within --controller-wait seconds (disable with --no-demo).

Env vars:
    TASKBOARD_USD=/path/to/Task_Board_physics.usd   (default: the asset in this repository)
    TASKBOARD_LOG_DIR=/path/to/logs                  (legacy runs: where the CSV goes)
    TASKBOARD_CAMERA_EYE / TASKBOARD_CAMERA_TARGET   ("x,y,z" camera framing)
"""
import builtins
import csv
import functools
import json
import os
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------- #
# Command line + output layout (parsed BEFORE SimulationApp; no Isaac imports).
# --------------------------------------------------------------------------- #
from taskboard_runtime import (
    EXIT_ERROR, EXIT_INTERRUPTED, EXIT_OK, EXIT_OUTPUT_FAILED,
    ConsoleTee, RunMetadata, install_interrupt_handler, interrupt_requested,
    parse_common_args, resolve_output, simulation_app_config, wants_capture,
)

REPO_DIR = Path(__file__).resolve().parent
SENSORS = ("red_button", "blue_button", "slider", "door")

# Console output is block-buffered when redirected to a file (nohup, tee, SSH
# jobs); flush every line so the log is readable while the run is in progress.
print = functools.partial(builtins.print, flush=True)  # noqa: A001


def _add_twin_arguments(parser):
    g = parser.add_argument_group("digital twin control")
    g.add_argument("--scenario", type=str, default=None, metavar="FILE.json",
                   help="timed task-board events to replay (simulation steps)")
    g.add_argument("--no-demo", action="store_true",
                   help="headless: never fall back to the built-in demo scenario "
                        "(pure ROS 2 control; stops at --max-steps)")
    g.add_argument("--controller-wait", type=float, default=2.0, metavar="SECONDS",
                   help="headless: how long to wait for an external ROS 2 publisher "
                        "before starting the built-in demo scenario")
    g.add_argument("--settle-steps", type=int, default=120,
                   help="steps to keep simulating after the last scenario event")
    g.add_argument("--realtime", action="store_true",
                   help="pace the loop to real time (physics dt per step); automatically "
                        "enabled for ROS 2-controlled headless runs")


ARGS = parse_common_args(
    "Task-board digital twin: keyboard / ROS 2 / scripted scenario -> simulated board.",
    add_extra=_add_twin_arguments)
OUTPUT = resolve_output(ARGS, "twin")
CONSOLE_TEE = ConsoleTee(OUTPUT.simulation_log) if OUTPUT is not None else None

from isaacsim import SimulationApp  # noqa: E402

CONFIG = simulation_app_config(ARGS)
simulation_app = SimulationApp(CONFIG)
if CONSOLE_TEE is not None:
    CONSOLE_TEE.reattach()   # Kit swapped sys.stdout/err during startup
install_interrupt_handler()  # first Ctrl-C sets a flag checked between steps
RENDER_EACH_STEP = not CONFIG["headless"]
METADATA = (RunMetadata(OUTPUT, "twin", ARGS, {"scenario": ARGS.scenario})
            if OUTPUT is not None else None)
RUN_STATE = {"step": 0, "sim_time": 0.0, "capture": None}

# --------------------------------------------------------------------------- #
# ROS 2.  The Isaac Sim ros2 bridge extension puts the ROS 2 Jazzy client
# libraries on the path (Isaac Sim 6 ships Python 3.12, matching Jazzy on
# Ubuntu 24.04, so a sourced /opt/ros/jazzy works too).  rclpy is imported
# only after the extension is enabled.
# --------------------------------------------------------------------------- #
os.environ.setdefault("ROS_DISTRO", "jazzy")
os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")

_HAVE_ROS2 = False
try:
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.ros2.bridge")
    simulation_app.update()  # let the extension load its internal ROS 2 libs
    import rclpy
    from std_msgs.msg import Bool, Float32
    _HAVE_ROS2 = True
    print("[twin] ROS 2 enabled via Isaac internal libraries")
except Exception as exc:
    print(f"[twin] ROS 2 unavailable ({type(exc).__name__}: {exc}); "
          f"keyboard/scenario -> emit() directly. "
          f"If you expected ROS: check $ROS_DISTRO, $RMW_IMPLEMENTATION and that the "
          f"isaacsim.ros2.bridge extension loads.")

import numpy as np  # noqa: E402
from pxr import Usd, UsdGeom, UsdLux, Gf  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402

from taskboard_capture import CaptureError, CaptureManager  # noqa: E402

_HAVE_INPUT = False
if not CONFIG["headless"]:
    try:
        import carb
        import carb.input
        import omni.appwindow
        _HAVE_INPUT = True
    except Exception as exc:  # pragma: no cover
        print(f"[twin] keyboard interface unavailable: {exc}")

# --------------------------------------------------------------------------- #
# Config (matches the baked asset used by the robot demo)
# --------------------------------------------------------------------------- #
# The asset ships in this repository and is resolved relative to this file;
# TASKBOARD_USD overrides it (no hard-coded user directories).
DEFAULT_BOARD_USD = REPO_DIR / "Task_Board_physics.usd"
BOARD_PRIM = "/World/TaskBoard"
BOARD_GEOM = "/World/TaskBoard/Geom"
BOARD_POS = np.array([0.45, 0.0, 0.0795])

RED_BUTTON_NAME = "tn__RedButton_i9"
BLUE_BUTTON_NAME = "tn__BlueButton_kA"
SLIDER_NAME = "Slider"
DOOR_NAME = "Door"

PRESS_DEPTH = 0.003     # how far a button visibly sinks (m)
SLIDER_TRAVEL = 0.020   # full slider travel along board Y (m)
SLIDER_STEP = 0.12      # slider target change per Left/Right key event (fraction)
SLIDER_RAMP = 0.05      # slider smoothing per frame (fraction)
DOOR_OPEN_DEG = 70.0    # door open angle; negate if it opens the wrong way
DOOR_RAMP = 0.04        # door smoothing per frame (fraction)

# Startup camera framing (board only -- no robot in this demo).  Overridable
# with --camera-eye/--camera-target or TASKBOARD_CAMERA_EYE/TASKBOARD_CAMERA_TARGET.
CAMERA_EYE_OFFSET = np.array([-0.28, -0.40, 0.34])   # relative to the board centre
CAMERA_TARGET = np.array([0.45, 0.0, 0.09])

if OUTPUT is not None:
    LOG_DIR = str(OUTPUT.logs)
    EVENT_CSV = str(OUTPUT.events_csv)
else:
    LOG_DIR = os.environ.get("TASKBOARD_LOG_DIR", os.getcwd())
    EVENT_CSV = os.path.join(LOG_DIR, "taskboard_twin_events.csv")

# Built-in demo (identical to scenarios/demo.json) used when running headless
# without a scenario file and without an external ROS 2 controller.
DEMO_SCENARIO = {
    "settle_steps": 120,
    "events": [
        {"step": 30, "sensor": "blue_button", "value": True},
        {"step": 60, "sensor": "blue_button", "value": False},
        {"step": 100, "sensor": "slider", "value": 0.8},
        {"step": 180, "sensor": "door", "value": 1.0},
        {"step": 300, "sensor": "red_button", "value": True},
        {"step": 330, "sensor": "red_button", "value": False},
        {"step": 400, "sensor": "slider", "value": 0.2},
        {"step": 480, "sensor": "door", "value": 0.0},
    ],
}


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def resolve_board_usd():
    configured = os.environ.get("TASKBOARD_USD")
    if configured:
        path = Path(configured).expanduser().resolve()
        source = "TASKBOARD_USD override"
    else:
        path = DEFAULT_BOARD_USD
        source = "repository-local default"
    if not path.is_file():
        raise FileNotFoundError(
            f"Task-board USD asset not found: {path} ({source}). "
            "Set TASKBOARD_USD only to use an alternative asset.")
    print(f"[twin] board USD ({source}): {path}")
    return str(path)


def find_child(root, name):
    for prim in Usd.PrimRange(root):
        if prim.GetName() == name:
            return prim
    return None


def bbox_range(prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    return cache.ComputeWorldBound(prim).ComputeAlignedRange()


def _parse_vec3_env(name):
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        parts = [float(x) for x in raw.replace(" ", "").split(",")]
        if len(parts) == 3:
            return np.array(parts, dtype=float)
    except Exception:
        pass
    print(f"[twin] (ignoring malformed {name}={raw!r}; expected 'x,y,z')")
    return None


def compute_startup_camera():
    """(eye, target): --camera-* flags, then env vars, then board-relative defaults."""
    target = (np.asarray(ARGS.camera_target, dtype=float) if ARGS.camera_target
              else _parse_vec3_env("TASKBOARD_CAMERA_TARGET"))
    if target is None:
        target = CAMERA_TARGET.copy()
    eye = (np.asarray(ARGS.camera_eye, dtype=float) if ARGS.camera_eye
           else _parse_vec3_env("TASKBOARD_CAMERA_EYE"))
    if eye is None:
        eye = BOARD_POS + CAMERA_EYE_OFFSET
    return eye, target


def apply_viewport_camera(eye, target):
    """Frame the interactive viewport (no-op failure in headless mode)."""
    try:
        from isaacsim.core.rendering_manager import ViewportManager

        camera = ViewportManager.get_camera()
        ViewportManager.set_camera_view(camera, eye=[float(v) for v in eye],
                                        target=[float(v) for v in target])
        return "ViewportManager"
    except Exception as exc:
        print(f"[twin] (viewport camera not set: {exc})")
        return None


# --------------------------------------------------------------------------- #
# Scenario files
# --------------------------------------------------------------------------- #
def load_scenario(path_or_dict, label):
    """Validate and normalise a scenario: sorted events with step/sensor/value."""
    if isinstance(path_or_dict, dict):
        raw = path_or_dict
    else:
        path = Path(path_or_dict).expanduser()
        if not path.is_absolute() and not path.exists():
            alt = REPO_DIR / path
            if alt.exists():
                path = alt
        with open(path) as fh:
            raw = json.load(fh)
    events = []
    for i, ev in enumerate(raw.get("events", [])):
        try:
            step = int(ev["step"])
            sensor = str(ev["sensor"])
            value = ev["value"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{label}: event #{i} malformed ({exc}): {ev!r}") from exc
        if sensor not in SENSORS:
            raise ValueError(f"{label}: event #{i} unknown sensor {sensor!r}; "
                             f"expected one of {SENSORS}")
        if step < 0:
            raise ValueError(f"{label}: event #{i} has negative step")
        if sensor in ("red_button", "blue_button"):
            value = 1 if (value in (True, 1, "1", "true", "pressed")) else 0
        else:
            value = float(np.clip(float(value), 0.0, 1.0))
        events.append({"step": step, "sensor": sensor, "value": value})
    events.sort(key=lambda e: e["step"])
    settle = int(raw.get("settle_steps", ARGS.settle_steps))
    return {"label": label, "events": events, "settle_steps": settle,
            "end_step": (events[-1]["step"] if events else 0) + settle}


# --------------------------------------------------------------------------- #
# Kinematic part: mirror one board part by overwriting one transform op/frame.
# A digital twin reflects external truth, so the parts are posed directly (no
# physics) from the incoming sensor state -- deterministic and never explodes.
# --------------------------------------------------------------------------- #
class KinematicPart:
    def __init__(self, prim, label):
        self.prim = prim
        self.label = label
        xc = UsdGeom.XformCache()
        self.W0 = xc.GetLocalToWorldTransform(prim)             # rest world pose
        self.Mp_inv = xc.GetLocalToWorldTransform(prim.GetParent()).GetInverse()
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        self.op = xf.AddTransformOp()
        self._set_world(self.W0)

    def _set_world(self, W):
        self.op.Set(W * self.Mp_inv)

    def translate(self, t):
        T = Gf.Matrix4d(1.0)
        T.SetTranslate(Gf.Vec3d(float(t[0]), float(t[1]), float(t[2])))
        self._set_world(self.W0 * T)

    def rotate_about(self, hinge, axis, deg):
        h = Gf.Vec3d(float(hinge[0]), float(hinge[1]), float(hinge[2]))
        Tn = Gf.Matrix4d(1.0); Tn.SetTranslate(-h)
        R = Gf.Matrix4d(1.0); R.SetRotate(Gf.Rotation(Gf.Vec3d(*axis), float(deg)))
        Tp = Gf.Matrix4d(1.0); Tp.SetTranslate(h)
        self._set_world(self.W0 * (Tn * R * Tp))


# --------------------------------------------------------------------------- #
def main():
    print("=" * 64)
    print("Task Board DIGITAL TWIN (keyboard / ROS 2 / scenario -> board, micro-ROS style)")
    print(f"mode: {'HEADLESS' if CONFIG['headless'] else 'graphical'}")
    print("=" * 64)

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    stage = world.stage
    physics_dt = float(world.get_physics_dt())
    if METADATA is not None:
        METADATA.set("physics_dt", physics_dt)

    capture = None
    if OUTPUT is not None and wants_capture(ARGS):
        capture = CaptureManager(ARGS, OUTPUT, stage, physics_dt, log=print)
        RUN_STATE["capture"] = capture

    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(1000.0)
    UsdLux.DistantLight.Define(stage, "/World/KeyLight").CreateIntensityAttr(300.0)

    wrapper = UsdGeom.Xform.Define(stage, BOARD_PRIM)
    UsdGeom.Xformable(wrapper.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*BOARD_POS.tolist()))
    add_reference_to_stage(usd_path=resolve_board_usd(), prim_path=BOARD_GEOM)

    root = stage.GetPrimAtPath(BOARD_GEOM)

    def need(name):
        p = find_child(root, name)
        if not (p and p.IsValid()):
            raise RuntimeError(f"part '{name}' not found under {BOARD_GEOM}")
        return p

    red = KinematicPart(need(RED_BUTTON_NAME), "red_button")
    blue = KinematicPart(need(BLUE_BUTTON_NAME), "blue_button")
    slider = KinematicPart(need(SLIDER_NAME), "slider")
    door_prim = need(DOOR_NAME)
    door = KinematicPart(door_prim, "door")

    # Door hinge: board X axis at the door's -Y edge (the door swings up).
    dr = bbox_range(door_prim)
    dmn, dmx = dr.GetMin(), dr.GetMax()
    hinge_world = np.array([(dmn[0] + dmx[0]) / 2.0, dmn[1], (dmn[2] + dmx[2]) / 2.0])
    print(f"[twin] door hinge at world {np.round(hinge_world, 4)}")

    world.reset()

    # ---- camera framing (viewport + offscreen capture camera) ------------- #
    cam_eye, cam_target = compute_startup_camera()
    for _ in range(2):
        cam_api = apply_viewport_camera(cam_eye, cam_target)
        world.step(render=RENDER_EACH_STEP)
    print(f"[twin] camera: api={cam_api} eye={np.round(cam_eye, 3).tolist()} "
          f"target={np.round(cam_target, 3).tolist()}")
    if capture is not None:
        capture.set_view(cam_eye, cam_target)
        capture.start()
        capture.milestone("initial")

    # ---- sensor state ---------------------------------------------------- #
    # 'target' is what the (physical) board reports; 'actual' is the smoothed
    # value we render. Buttons are momentary so they snap.
    state = {
        "running": True,
        "red_button": 0, "blue_button": 0,
        "slider_target": 0.5, "slider_actual": 0.5,   # 0..1, 0.5 = centred
        "door_target": 0.0, "door_actual": 0.0,        # 0 closed .. 1 open
        "events": 0,
    }

    # ---- event log ------------------------------------------------------- #
    try:
        os.makedirs(os.path.dirname(EVENT_CSV) or ".", exist_ok=True)
        csv_file = open(EVENT_CSV, "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["timestamp", "sensor", "value", "note"])
        csv_file.flush()
    except Exception as exc:
        csv_file, writer = None, None
        print(f"[twin] could not open {EVENT_CSV}: {exc}")

    def log_event(sensor, value, note=""):
        stamp = now_iso()
        print(f"[event] {stamp}  {sensor:12s} -> {value}   {note}")
        state["events"] += 1
        if writer is not None:
            writer.writerow([stamp, sensor, value, note])
            csv_file.flush()

    def emit(sensor, value, note=""):
        """Single ingestion point for board events.

        ROS subscriber callbacks enqueue messages that are drained into this
        function on the Isaac simulation thread. Offline keyboard/scenario
        fallback uses it directly when ROS 2 is not available.
        """
        if sensor in ("red_button", "blue_button"):
            if state[sensor] == value:
                return
            state[sensor] = value
            log_event(sensor, "PRESSED" if value else "RELEASED", note)
        elif sensor == "slider":
            state["slider_target"] = float(np.clip(value, 0.0, 1.0))
            log_event("slider", round(state["slider_target"], 3), note)
        elif sensor == "door":
            state["door_target"] = float(np.clip(value, 0.0, 1.0))
            log_event("door", "OPEN" if value >= 0.5 else "CLOSED", note)

    def print_help():
        print(__doc__[__doc__.index("KEYS"):__doc__.index("Run from")])

    # ---- ROS 2 integration ----------------------------------------------- #
    # Key presses / scenario events publish to /task_board/<sensor>; subscriber
    # callbacks enqueue the received ROS messages, then the simulation loop
    # applies them. This keeps keyboard, scripted, ROS test messages, and later
    # micro-ROS board messages on the same model-update path.
    _ros_node = _ros_thread = None
    _pub_red = _pub_blue = _pub_slider = _pub_door = None
    ros_events = queue.Queue()

    def enqueue_ros_event(sensor, value):
        ros_events.put((sensor, value, "ros"))

    if _HAVE_ROS2:
        if not rclpy.ok():
            rclpy.init()
        _ros_node = rclpy.create_node("taskboard_twin")

        _pub_red    = _ros_node.create_publisher(Bool,    "/task_board/red_button",  10)
        _pub_blue   = _ros_node.create_publisher(Bool,    "/task_board/blue_button", 10)
        _pub_slider = _ros_node.create_publisher(Float32, "/task_board/slider",      10)
        _pub_door   = _ros_node.create_publisher(Float32, "/task_board/door",        10)

        _ros_node.create_subscription(
            Bool,    "/task_board/red_button",  lambda m: enqueue_ros_event("red_button",  int(m.data)), 10)
        _ros_node.create_subscription(
            Bool,    "/task_board/blue_button", lambda m: enqueue_ros_event("blue_button", int(m.data)), 10)
        _ros_node.create_subscription(
            Float32, "/task_board/slider",      lambda m: enqueue_ros_event("slider",      m.data),      10)
        _ros_node.create_subscription(
            Float32, "/task_board/door",        lambda m: enqueue_ros_event("door",        m.data),      10)

        _ros_thread = threading.Thread(target=rclpy.spin, args=(_ros_node,), daemon=True)
        _ros_thread.start()
        try:
            from rclpy.utilities import get_rmw_implementation_identifier
            _domain = rclpy.get_default_context().get_domain_id()
            print(f"[twin] rclpy={os.path.dirname(rclpy.__file__)} "
                  f"rmw={get_rmw_implementation_identifier()} domain={_domain}")
        except Exception as exc:
            print(f"[twin] (rclpy diagnostics unavailable: {exc})")
        print("[twin] ROS 2 node 'taskboard_twin' active on /task_board/{red_button,blue_button,slider,door}"
              f" (ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0 (default)')})")
    else:
        print("[twin] running without ROS 2.")

    def publish_sensor(sensor, value, note="local"):
        """Publish a board-sensor event to ROS 2; subscriber updates the model.

        Falls back to calling emit() directly when rclpy is unavailable.
        """
        if _ros_node is None:
            emit(sensor, value, note)
            return
        if sensor == "red_button":
            m = Bool(); m.data = bool(value); _pub_red.publish(m)
        elif sensor == "blue_button":
            m = Bool(); m.data = bool(value); _pub_blue.publish(m)
        elif sensor == "slider":
            m = Float32(); m.data = float(value); _pub_slider.publish(m)
        elif sensor == "door":
            m = Float32(); m.data = float(value); _pub_door.publish(m)

    def publish_reset():
        publish_sensor("red_button", 0)
        publish_sensor("blue_button", 0)
        publish_sensor("slider", 0.5)
        publish_sensor("door", 0.0)
        if _ros_node is None:
            log_event("system", "RESET")

    def external_publishers():
        """Number of ROS 2 publishers on the task-board topics other than ourselves."""
        if _ros_node is None:
            return 0
        total = 0
        for topic in ("/task_board/red_button", "/task_board/blue_button",
                      "/task_board/slider", "/task_board/door"):
            try:
                total += max(0, _ros_node.count_publishers(topic) - 1)
            except Exception:
                pass
        return total

    # ---- control source: scenario / demo / external ROS 2 ----------------- #
    scenario = None
    control_mode = "keyboard+ros"
    if ARGS.scenario:
        scenario = load_scenario(ARGS.scenario, ARGS.scenario)
        control_mode = "scenario"
    elif CONFIG["headless"] and not ARGS.no_demo:
        # Wait briefly for DDS discovery of an external controller (a physical
        # board bridge or taskboard_ros_publisher.py); otherwise run the demo.
        found = 0
        if _ros_node is not None and ARGS.controller_wait > 0:
            deadline = time.monotonic() + ARGS.controller_wait
            while time.monotonic() < deadline:
                found = external_publishers()
                if found:
                    break
                time.sleep(0.1)
        try:
            print(f"[twin] ROS 2 graph: nodes={_ros_node.get_node_names() if _ros_node else []} "
                  f"external_publishers={found}")
        except Exception:
            pass
        if found:
            control_mode = "ros"
            print(f"[twin] external ROS 2 publisher(s) detected ({found}); "
                  "headless board follows ROS 2 messages (no demo scenario)")
        else:
            scenario = load_scenario(DEMO_SCENARIO, "built-in demo")
            control_mode = "demo"
            print(f"[twin] no external ROS 2 publisher within {ARGS.controller_wait:.1f}s; "
                  "running the built-in demo scenario")
    elif CONFIG["headless"]:
        control_mode = "ros"

    if scenario is not None:
        print(f"[twin] scenario '{scenario['label']}': {len(scenario['events'])} events, "
              f"last at step {scenario['end_step'] - scenario['settle_steps']}, "
              f"settle {scenario['settle_steps']} steps")
        for ev in scenario["events"]:
            print(f"         step {ev['step']:6d}  {ev['sensor']:12s} -> {ev['value']}")

    # Termination (simulation steps).  Graphical runs without --max-steps keep
    # the window open until Esc, exactly as before.
    max_steps = ARGS.max_steps
    if max_steps is None and CONFIG["headless"]:
        max_steps = scenario["end_step"] if scenario is not None else 3000
    realtime = ARGS.realtime or (CONFIG["headless"] and control_mode == "ros")
    if METADATA is not None:
        METADATA.set_parameter("control_mode", control_mode)
        METADATA.set_parameter("max_steps_effective", max_steps)
        METADATA.set_parameter("realtime", bool(realtime))
        METADATA.set_parameter("ros2", bool(_HAVE_ROS2))
        if scenario is not None:
            METADATA.set_parameter("scenario_events", scenario["events"])
    print(f"[twin] control mode: {control_mode}; max_steps={max_steps}; realtime={realtime}")

    # ---- keyboard (graphical mode only) ----------------------------------- #
    kb_sub = keyboard = input_iface = None
    if _HAVE_INPUT:
        app_window = omni.appwindow.get_default_app_window()
        keyboard = app_window.get_keyboard()
        input_iface = carb.input.acquire_input_interface()
        ET = carb.input.KeyboardEventType
        K = carb.input.KeyboardInput

        def on_kb(event, *args):
            et, k = event.type, event.input
            if et == ET.KEY_PRESS:
                if k == K.KEY_1:
                    publish_sensor("red_button", 1)
                elif k == K.KEY_2:
                    publish_sensor("blue_button", 1)
                elif k == K.LEFT:
                    publish_sensor("slider", state["slider_target"] - SLIDER_STEP)
                elif k == K.RIGHT:
                    publish_sensor("slider", state["slider_target"] + SLIDER_STEP)
                elif k == K.UP:
                    publish_sensor("door", 1.0)
                elif k == K.DOWN:
                    publish_sensor("door", 0.0)
                elif k == K.R:
                    publish_reset()
                elif k == K.H:
                    print_help()
                elif k == K.ESCAPE:
                    state["running"] = False
            elif et == ET.KEY_REPEAT:
                if k == K.LEFT:
                    publish_sensor("slider", state["slider_target"] - SLIDER_STEP)
                elif k == K.RIGHT:
                    publish_sensor("slider", state["slider_target"] + SLIDER_STEP)
            elif et == ET.KEY_RELEASE:
                if k == K.KEY_1:
                    publish_sensor("red_button", 0)
                elif k == K.KEY_2:
                    publish_sensor("blue_button", 0)
            return True

        kb_sub = input_iface.subscribe_to_keyboard_events(keyboard, on_kb)
        print_help()
    elif CONFIG["headless"]:
        print("[twin] headless: keyboard disabled; control via ROS 2 / scenario.")
    else:
        print("[twin] running without keyboard input (no carb.input).")

    print(f"[twin] event log -> {EVENT_CSV}")
    if not CONFIG["headless"]:
        print("[twin] ready. Click the viewport so it has focus, then press keys.")

    # ---- main loop: ingest -> mirror ------------------------------------ #
    step = 0
    next_event = 0
    run_status = "failed"
    try:
        while simulation_app.is_running() and state["running"]:
            # Scheduled scenario events due at this step go through the same
            # publish path as key presses (ROS echo -> emit, or emit directly).
            if scenario is not None:
                events = scenario["events"]
                while next_event < len(events) and events[next_event]["step"] <= step:
                    ev = events[next_event]
                    print(f"[scenario] step {step}: {ev['sensor']} -> {ev['value']}")
                    publish_sensor(ev["sensor"], ev["value"], note="scenario")
                    next_event += 1

            # Apply all received ROS messages on the Isaac simulation thread.
            while True:
                try:
                    sensor, value, note = ros_events.get_nowait()
                except queue.Empty:
                    break
                emit(sensor, value, note)

            # Smooth the slowly-moving sensors toward their reported value.
            for key in ("slider", "door"):
                a, t = state[f"{key}_actual"], state[f"{key}_target"]
                ramp = SLIDER_RAMP if key == "slider" else DOOR_RAMP
                state[f"{key}_actual"] = a + float(np.clip(t - a, -ramp, ramp))

            # Pose every part from the current sensor state.
            red.translate((0.0, 0.0, -PRESS_DEPTH * state["red_button"]))
            blue.translate((0.0, 0.0, -PRESS_DEPTH * state["blue_button"]))
            slider.translate((0.0, (state["slider_actual"] - 0.5) * SLIDER_TRAVEL, 0.0))
            door.rotate_about(hinge_world, (1.0, 0.0, 0.0),
                              state["door_actual"] * DOOR_OPEN_DEG)

            t_step = time.monotonic()
            world.step(render=RENDER_EACH_STEP)
            step += 1
            RUN_STATE["step"] = step
            RUN_STATE["sim_time"] = step * physics_dt
            if capture is not None:
                capture.on_step(step - 1, RUN_STATE["sim_time"])

            if interrupt_requested():
                run_status = "interrupted"
                print("[twin] interrupted by user (Ctrl-C); finalising outputs")
                break
            if max_steps is not None and step >= max_steps:
                print(f"[twin] reached {max_steps} steps; stopping")
                break
            if realtime:
                remaining = physics_dt - (time.monotonic() - t_step)
                if remaining > 0:
                    time.sleep(remaining)
        if run_status != "interrupted":
            run_status = "completed"
    except KeyboardInterrupt:
        run_status = "interrupted"
        print("[twin] interrupted by user (Ctrl-C); finalising outputs")
    finally:
        if kb_sub is not None and input_iface is not None:
            try:
                input_iface.unsubscribe_to_keyboard_events(keyboard, kb_sub)
            except Exception:
                pass
        if _ros_node is not None:
            _ros_node.destroy_node()
        if _HAVE_ROS2 and rclpy.ok():
            rclpy.shutdown()
        if _ros_thread is not None:
            _ros_thread.join(timeout=2.0)
        if csv_file is not None:
            csv_file.flush()
            csv_file.close()
            print(f"[twin] event log saved: {EVENT_CSV}")
        if METADATA is not None:
            METADATA.set_result("events_logged", state["events"])
            METADATA.set_result("scenario_events_sent", next_event)
            METADATA.set_result("final_state", {
                "red_button": state["red_button"], "blue_button": state["blue_button"],
                "slider": round(state["slider_actual"], 3), "door": round(state["door_actual"], 3)})
            METADATA.set_output("events_csv", OUTPUT.relative(EVENT_CSV))

    if capture is not None:
        summary = capture.finish()
        RUN_STATE["capture"] = None
        if METADATA is not None:
            METADATA.set_output("images", summary["images"])
            METADATA.set_output("video", summary["video"])
    return run_status


def _abort_capture():
    cap = RUN_STATE.get("capture")
    if cap is not None:
        try:
            cap.abort()
        except Exception as exc:
            print(f"[twin] (capture abort failed: {exc})")
        RUN_STATE["capture"] = None


if __name__ == "__main__":
    import traceback as _traceback

    exit_code = EXIT_OK
    status = "failed"
    try:
        status = main()
        if status == "interrupted":
            exit_code = EXIT_INTERRUPTED
    except KeyboardInterrupt:
        print("[twin] interrupted by user (Ctrl-C); shutting down cleanly", flush=True)
        status, exit_code = "interrupted", EXIT_INTERRUPTED
        _abort_capture()
    except CaptureError as exc:
        print(f"[twin] OUTPUT FAILURE: {exc}", flush=True)
        status, exit_code = "output_failed", EXIT_OUTPUT_FAILED
        if METADATA is not None:
            METADATA.add_error(str(exc))
        _abort_capture()
    except Exception:
        print("[twin] FATAL: unhandled exception during application lifecycle:", flush=True)
        _traceback.print_exc()
        status, exit_code = "failed", EXIT_ERROR
        if METADATA is not None:
            METADATA.add_error(_traceback.format_exc())
        _abort_capture()
    finally:
        if METADATA is not None:
            METADATA.finish(status, exit_code, steps=RUN_STATE["step"],
                            sim_time=RUN_STATE["sim_time"])
            print(f"[twin] metadata written: {OUTPUT.metadata_json}", flush=True)
        print(f"[twin] status={status} exit_code={exit_code} steps={RUN_STATE['step']}",
              flush=True)
        if CONSOLE_TEE is not None:
            CONSOLE_TEE.close()
        if simulation_app.is_running():
            # Kit's fast shutdown ends the process inside close(); pass the exit
            # code through so failures remain visible to callers.
            simulation_app.close(exit_code=exit_code)
    sys.exit(exit_code)
