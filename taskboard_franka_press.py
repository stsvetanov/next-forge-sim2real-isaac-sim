#!/usr/bin/env python3
r"""
Task board + Franka -- ST1 blue-button press, then ST2 slider movement,
using a CLOSED gripper holding a red pin/stylus, with collision/contact logging.

Updated from the original taskboard_franka_press.py so the same demo continues
from ST1 to ST2 instead of stopping after the button press.

What you should see in Isaac Sim:
  1) The Franka approaches the blue button with a closed gripper holding a pin.
  2) The pin presses the blue button.
  3) The arm retracts and moves to the ST2 slider.
  4) The pin touches the slider handle and drags it to a new position.
  5) All PhysX contact pairs are logged to a CSV file.

Run from Isaac Sim:
    ./python.sh /path/to/taskboard_franka_press.py

Headless (no window; optional offscreen PNG/MP4 output, see README):
    ./python.sh taskboard_franka_press.py --headless --output-dir ~/sim_output/franka
    ./python.sh taskboard_franka_press.py --headless --capture-images --record-video \
        --video-fps 30 --output-dir ~/sim_output/video
    ./python.sh taskboard_franka_press.py --help

Useful environment variable (legacy graphical runs):
    TASKBOARD_LOG_DIR=/data/isaac-sim/logs ./python.sh taskboard_franka_press.py

Important notes:
  - The pin is modeled as an attached tool under panda_hand. This is robust for
    skill/digital-twin demos. Learning the actual free-body grasp of the probe
    should be a separate skill.
  - The script first tries to find the real CAD slider by name. If it cannot find
    it, it creates a small visible proxy slider near the blue button so that ST2
    is still demonstrable. Tune SLIDER_PROXY_* offsets if your USD coordinate
    frame differs.
"""
import csv
import math
import os
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Command line + output layout.  Parsed BEFORE SimulationApp so the --headless
# flag is known when Kit starts (taskboard_runtime has no Isaac imports).
# Without --headless / --output-dir / capture flags the script keeps its legacy
# behaviour: a window, and a timestamped contact CSV next to the current dir.
# ---------------------------------------------------------------------------
import sys

from taskboard_runtime import (
    EXIT_ERROR, EXIT_INTERRUPTED, EXIT_OK, EXIT_OUTPUT_FAILED,
    ConsoleTee, RunMetadata, install_interrupt_handler, interrupt_requested,
    parse_common_args, resolve_output, simulation_app_config, wants_capture,
)


def _add_franka_arguments(parser):
    parser.add_argument(
        "--done-hold-steps", type=int, default=120,
        help="headless only: steps to hold the final pose after ST4 before exiting")


ARGS = parse_common_args(
    "Task board + Franka: ST1 button press, ST2 slider, ST3 probe retrieval, "
    "ST4 cover opening, with PhysX contact logging.",
    add_extra=_add_franka_arguments)
OUTPUT = resolve_output(ARGS, "franka")
CONSOLE_TEE = ConsoleTee(OUTPUT.simulation_log) if OUTPUT is not None else None

from isaacsim import SimulationApp  # noqa: E402

CONFIG = simulation_app_config(ARGS)
simulation_app = SimulationApp(CONFIG)
if CONSOLE_TEE is not None:
    CONSOLE_TEE.reattach()   # Kit swapped sys.stdout/err during startup
install_interrupt_handler()  # first Ctrl-C sets a flag checked between steps
# Headless runs step physics only; rendering happens on demand through the
# capture module when images/video are requested.
RENDER_EACH_STEP = not CONFIG["headless"]
METADATA = RunMetadata(OUTPUT, "franka", ARGS) if OUTPUT is not None else None
RUN_STATE = {"step": 0, "sim_time": 0.0, "capture": None}

import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import RigidPrim  # noqa: E402
from isaacsim.core.utils.rotations import euler_angles_to_quat  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402

from taskboard_capture import CaptureError, CaptureManager  # noqa: E402
# ---------------------------------------------------------------------------
# Franka backend detection (Isaac Sim 5.1 legacy vs Isaac Sim 6.x experimental)
# ---------------------------------------------------------------------------
# Isaac Sim 6 reorganized the Franka manipulation example.  The legacy
#   isaacsim.robot.manipulators.examples.franka.Franka  (+ RMPFlowController)
# was removed and replaced by the *experimental* manipulators examples
# extension:
#   isaacsim.robot.experimental.manipulators.examples.franka.franka.Franka
# which exposes a differential-inverse-kinematics Cartesian interface
# (set_end_effector_pose / set_gripper_position) instead of RMPflow.
#
# This reorganization is purely an Isaac Sim API change -- it is unrelated to
# MoveIt or any external motion planner.  The two backends use different
# constructors and control interfaces, so we detect the available API through
# guarded imports rather than hard-coding a version, and adapt behind
# FrankaControlAdapter below.
FRANKA_BACKEND = None
Franka = None
RMPFlowController = None
LEGACY_IMPORT_ERROR = None
EXPERIMENTAL_EXT = "isaacsim.robot.experimental.manipulators.examples"

try:
    # Isaac Sim 5.1 legacy API.
    from isaacsim.robot.manipulators.examples.franka import Franka  # noqa: E402
    from isaacsim.robot.manipulators.examples.franka.controllers.rmpflow_controller import (  # noqa: E402
        RMPFlowController,
    )

    FRANKA_BACKEND = "legacy"
except ImportError as legacy_exc:  # noqa: E402
    LEGACY_IMPORT_ERROR = legacy_exc
    # Isaac Sim 6.x experimental API.  The extension must be enabled at runtime
    # (after SimulationApp exists) before the experimental Franka can be
    # imported.  Any failure here is deliberately NOT swallowed: if neither
    # backend is available the script must fail loudly.
    import omni.kit.app  # noqa: E402

    _ext_manager = omni.kit.app.get_app().get_extension_manager()
    _ext_manager.set_extension_enabled_immediate(EXPERIMENTAL_EXT, True)
    from isaacsim.robot.experimental.manipulators.examples.franka.franka import (  # noqa: E402
        Franka,
    )

    FRANKA_BACKEND = "experimental"

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

# Contact reporting imports vary slightly between Isaac Sim versions.
try:  # noqa: E402
    import omni.physx
    from pxr import PhysxSchema, PhysicsSchemaTools

    HAVE_CONTACT_REPORTS = True
except Exception as exc:  # noqa: E402
    omni = None
    PhysxSchema = None
    PhysicsSchemaTools = None
    HAVE_CONTACT_REPORTS = False
    CONTACT_IMPORT_ERROR = exc

# ============================================================================
# Task-board USD asset.
#
# The asset ships inside this repository, so by default it is resolved relative
# to THIS script's location (__file__) -- not the current working directory, a
# machine-specific absolute path, or the Isaac Sim install.  A normal checkout
# therefore runs without setting any environment variable.
#
# Set TASKBOARD_USD only to point at an alternative task-board asset, e.g.:
#   TASKBOARD_USD=/absolute/path/to/alternative_board.usd \
#       /data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_franka_press.py
REPO_DIR = Path(__file__).resolve().parent
DEFAULT_BOARD_USD = REPO_DIR / "Task_Board_physics.usd"
# ============================================================================

BOARD_POS = np.array([0.45, 0.0, 0.0795])
BOARD_PRIM = "/World/TaskBoard"
BOARD_GEOM = "/World/TaskBoard/Geom"

# ST1: blue button.
TARGET_BUTTON = "tn__BlueButton_kA"
BUTTON_TRAVEL = 0.0035   # button is only 3.2 mm tall -> keep travel small
PRESS_DEPTH = 0.003      # press ~3 mm (>2 mm success) without burying it
BUTTON_HOVER_H = 0.10
BUTTON_SUCCESS_SINK_M = 0.002

# ST2: slider. The script searches by these names/hints. If nothing is found,
# it creates a visible proxy slider.
SLIDER_EXACT_NAME_CANDIDATES = [
    # Try the environment variable first if you discover the exact prim name
    # from the terminal output. Example:
    #   TASKBOARD_SLIDER_NAME=Meter_Slider ./python.sh taskboard_franka_press.py
    os.environ.get("TASKBOARD_SLIDER_NAME", ""),
    "tn__Slider_u03",
    "tn__Slider",
    "MeterSlider",
    "Meter_Slider",
    "meter_slider",
    "Slider",
    "slider",
    "Slide",
    "slide",
    "SliderHandle",
    "slider_handle",
]
SLIDER_NAME_HINTS = [
    "slider",
    "slide",
    "meter",
    "m5stick",
    "screen",
    "fader",
    "potentiometer",
    "linear",
    "knob",
]
SLIDER_BAD_HINTS = [
    "button",
    "red",
    "blue",
    "cable",
    "probe",
    "post",
    "door",
    "base",
    "case",
    "board",
]

# If a real CAD slider is found, this vector is applied as an extra transform
# while the robot drags it. Try changing sign or axis if the slider moves the
# wrong way in your USD. In the screenshot the slider is horizontal on the board;
# most Onshape exports work with either X or Y. Start with Y, then try X below.
SLIDER_MOVE_VECTOR = np.array([0.0, 0.045, 0.0])
# Alternative to test manually:
# SLIDER_MOVE_VECTOR = np.array([0.045, 0.0, 0.0])

# If the real slider cannot be found, a proxy slider is created at:
#     proxy_start_top = blue_button_top + SLIDER_PROXY_START_OFFSET_FROM_BUTTON
# Then it moves by SLIDER_PROXY_MOVE_VECTOR.
# These offsets are deliberately easy to tune from the Isaac GUI.
SLIDER_PROXY_START_OFFSET_FROM_BUTTON = np.array([-0.060, 0.020, 0.012])
SLIDER_PROXY_MOVE_VECTOR = np.array([0.0, 0.050, 0.0])
SLIDER_PROXY_HANDLE_SIZE = np.array([0.018, 0.012, 0.018])
SLIDER_PROXY_RAIL_EXTRA = 0.025

# When dragging the slider, keep the pin tip this much above/into the top of
# the handle. A small positive value usually looks cleaner than penetrating it.
SLIDER_TIP_CLEARANCE = 0.002
SLIDER_HOVER_H = 0.085

# For a realistic ST2, the pin should push the slider from the SIDE of the knob,
# not press on top of it. The code computes the side automatically from the
# slider motion vector: if the slider moves +Y, the pin is placed on the -Y side.
SLIDER_SIDE_PUSH = True
SLIDER_SIDE_PUSH_PENETRATION = 0.0008  # small visual overlap so contact is clear
SLIDER_SIDE_Z_FRACTION = 0.55         # 0=bottom, 1=top of slider bbox

# Tool/pin geometry. In this Franka/USD setup, +Z of panda_hand points toward
# the fingertips/TCP, matching the original stylus script.
TCP_BELOW_HAND = 0.1034
PIN_LEN = 0.123
PIN_RAD = 0.003
TIP_BELOW_TCP = PIN_LEN - TCP_BELOW_HAND

# Close the Franka fingers around the pin. Each joint is half of the total
# opening. For a 6 mm diameter pin, 0.0035-0.005 m is reasonable.
GRIPPER_HALF_OPENING_FOR_PIN = PIN_RAD + 0.0015
GRIPPER_OPEN_HALF_OPENING = 0.035     # open enough before grasping the probe
GRIPPER_PROBE_HALF_OPENING = 0.0065   # closed around the probe body

# Rotate the held pin around the approach axis to test clearance. If the gripper
# hits CableWrapPostLeft or the M5Stick, try 90, -90, or 180 degrees.
TOOL_YAW_DEG = 0.0

# Collision/contact logging.
if OUTPUT is not None:
    # Headless / capture / --output-dir runs: fixed name inside <output>/logs.
    LOG_DIR = str(OUTPUT.logs)
    CONTACT_CSV = str(OUTPUT.contacts_csv)
else:
    # Legacy graphical runs: timestamped CSV in TASKBOARD_LOG_DIR (or the cwd).
    LOG_DIR = os.environ.get("TASKBOARD_LOG_DIR", os.getcwd())
    CONTACT_CSV = os.path.join(
        LOG_DIR,
        "taskboard_contacts_press_then_slider_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv",
    )
PRINT_EACH_UNIQUE_PAIR_ONCE = True
PRINT_EVERY_CONTACT = False

PLAN = [
    ("ST1", "Press Button", "ACTIVE: blue button"),
    ("ST2", "Match Slider to Screen", "ACTIVE: drag slider"),
    ("ST3", "Move Probe Plug", "later"),
    ("ST4", "Open Door / Probe Circuit", "later"),
    ("ST5", "Wrap Cable / Stow Probe", "later"),
    ("ST6", "Press Stop Button", "later: red button"),
]


def log(message):
    print(f"[task] {message}", flush=True)


def print_plan():
    print("\n" + "=" * 72, flush=True)
    print(" TASK BOARD MANIPULATION PLAN  (Robothon TBv2023)", flush=True)
    print("=" * 72, flush=True)
    for sid, name, status in PLAN:
        print(f"   {sid}  {name:<30s} [{status}]", flush=True)
    print("=" * 72 + "\n", flush=True)


def find_child(root, name):
    for prim in Usd.PrimRange(root):
        if prim.GetName() == name:
            return prim
    return None


def lower_name(prim):
    return prim.GetName().lower()


def prim_path(prim):
    if prim and prim.IsValid():
        return str(prim.GetPath())
    return ""


def bbox_range(stage, prim):
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    return bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()


def bbox_top_center(stage, prim):
    rng = bbox_range(stage, prim)
    mn, mx = rng.GetMin(), rng.GetMax()
    return np.array([(mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0, mx[2]], dtype=float)


def bbox_center(stage, prim):
    rng = bbox_range(stage, prim)
    mn, mx = rng.GetMin(), rng.GetMax()
    return np.array([(mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0, (mn[2] + mx[2]) / 2.0], dtype=float)


def normalized(v, fallback=None):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.asarray(fallback if fallback is not None else [1.0, 0.0, 0.0], dtype=float)
    return v / n


def bbox_half_extent_along(stage, prim, unit):
    size = bbox_size(stage, prim)
    unit = np.abs(normalized(unit))
    return 0.5 * float(size[0] * unit[0] + size[1] * unit[1] + size[2] * unit[2])


def bbox_side_point_for_push(stage, prim, top_at_start, move_vector):
    """Return the pin-tip point on the side of a slider knob.

    The pin is put on the side opposite the desired travel direction.  This
    makes the vertical red pin visibly push the side wall of the slider instead
    of pressing down from above.
    """
    move_unit = normalized(move_vector, fallback=[0.0, 1.0, 0.0])
    side_unit = -move_unit
    rng = bbox_range(stage, prim)
    mn, mx = rng.GetMin(), rng.GetMax()
    center = np.array([(mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0, (mn[2] + mx[2]) / 2.0], dtype=float)
    half = bbox_half_extent_along(stage, prim, move_unit)
    offset = half + PIN_RAD - SLIDER_SIDE_PUSH_PENETRATION
    z = float(mn[2] + SLIDER_SIDE_Z_FRACTION * (mx[2] - mn[2]))
    # Preserve the actuator's top_at() XY, because for a physics joint the bbox
    # may not update until the simulation has stepped.
    p = np.asarray(top_at_start, dtype=float).copy()
    p[0] = center[0]
    p[1] = center[1]
    p[2] = z
    return p + side_unit * offset


def bbox_size(stage, prim):
    rng = bbox_range(stage, prim)
    mn, mx = rng.GetMin(), rng.GetMax()
    return np.array([mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]], dtype=float)


def find_slider_candidate(stage, root_path):
    """Find the real ST2 slider/handle in the imported CAD.

    The Onshape export names can vary. This function first checks exact names,
    then prints and ranks fuzzy candidates. If it picks the wrong prim, rerun
    with TASKBOARD_SLIDER_NAME=<exact_prim_name>.
    """
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return None

    for name in SLIDER_EXACT_NAME_CANDIDATES:
        if not name:
            continue
        prim = find_child(root, name)
        if prim and prim.IsValid():
            log(f"ST2 exact slider name matched: {name}")
            return prim

    candidates = []
    debug_names = []
    for prim in Usd.PrimRange(root):
        lname = lower_name(prim)
        if any(h in lname for h in SLIDER_NAME_HINTS) and not any(b in lname for b in SLIDER_BAD_HINTS):
            try:
                size = bbox_size(stage, prim)
                center = bbox_top_center(stage, prim)
                # Prefer small/medium movable parts close to the board top.
                # Huge assemblies get a large penalty.
                diagonal = float(np.linalg.norm(size))
                volume = float(max(size[0], 1e-6) * max(size[1], 1e-6) * max(size[2], 1e-6))
                score = diagonal + 10.0 * volume
            except Exception:
                size = np.array([999.0, 999.0, 999.0])
                center = np.array([999.0, 999.0, 999.0])
                score = 999.0
            candidates.append((score, prim, size, center))
            debug_names.append(prim.GetName())

    if not candidates:
        log("ST2 no real slider-like CAD prim found; will create proxy slider")
        return None

    candidates.sort(key=lambda x: x[0])
    log("ST2 slider-like CAD candidates, best first:")
    for score, prim, size, center in candidates[:8]:
        log(
            f"   candidate name='{prim.GetName()}' path='{prim.GetPath()}' "
            f"size={np.round(size, 4)} top={np.round(center, 4)} score={score:.4f}"
        )
    return candidates[0][1]

def get_or_add_translate_op(prim, suffix="drive"):
    xformable = UsdGeom.Xformable(prim)
    wanted = f"xformOp:translate:{suffix}"
    for op in xformable.GetOrderedXformOps():
        if op.GetOpName() == wanted:
            return op
    try:
        return xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, suffix)
    except Exception:
        # Fallback for older bindings; this may fail if there is already an
        # unsuffixed translate op, but works for many simple prims.
        return xformable.AddTranslateOp()


def apply_collision_to_meshes(root_prim, approximation="none"):
    count = 0
    for prim in Usd.PrimRange(root_prim):
        if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Sphere):
            UsdPhysics.CollisionAPI.Apply(prim)
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set(approximation)
            count += 1
    return count


def add_static_collision(stage, root_path, skip_paths):
    skip_paths = tuple(skip_paths)
    count = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        p = str(prim.GetPath())
        if prim.IsA(UsdGeom.Mesh) and not any(p.startswith(s) for s in skip_paths):
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("none")
            count += 1
    return count


def enable_contact_report_on_prim(prim, threshold=0.0):
    if not HAVE_CONTACT_REPORTS or not prim or not prim.IsValid():
        return False
    try:
        api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
        api.CreateThresholdAttr().Set(float(threshold))
        return True
    except Exception:
        return False


def enable_contact_reports(stage, root_paths):
    if not HAVE_CONTACT_REPORTS:
        log(f"contact reports unavailable in this Isaac/Python environment: {CONTACT_IMPORT_ERROR}")
        return 0

    count = 0
    for root_path in root_paths:
        root = stage.GetPrimAtPath(root_path)
        if not root or not root.IsValid():
            continue
        if enable_contact_report_on_prim(root):
            count += 1
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Sphere) or prim.HasAPI(UsdPhysics.CollisionAPI):
                if enable_contact_report_on_prim(prim):
                    count += 1
    return count


def make_button_spring(stage, button_prim, world_origin):
    UsdPhysics.RigidBodyAPI.Apply(button_prim)
    UsdPhysics.MassAPI.Apply(button_prim).CreateMassAttr().Set(0.02)
    # We filter out button<->board collision below, so the plate no longer holds
    # the button up; without this it would sag onto its lower limit and look
    # pressed/black before the pin ever touches it. Disable gravity so the spring
    # holds it exactly at rest (it's a spring-return button -- gravity is moot).
    try:
        from pxr import PhysxSchema
        PhysxSchema.PhysxRigidBodyAPI.Apply(button_prim).CreateDisableGravityAttr().Set(True)
    except Exception as exc:
        log(f"(could not disable gravity on button: {exc})")
    for sub in Usd.PrimRange(button_prim):
        if sub.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(sub)
            UsdPhysics.MeshCollisionAPI.Apply(sub).CreateApproximationAttr().Set("convexHull")

    # CRITICAL: the button sits ON the static plate, so pressing it down drives
    # it into the board collider -> it jams (won't spring back) and dips below
    # the black surface (looks black). Filter out button<->board collision so it
    # slides freely on its joint, pushed by the pin and returned by the spring.
    fp = UsdPhysics.FilteredPairsAPI.Apply(button_prim)
    fp.CreateFilteredPairsRel().AddTarget(Sdf.Path(BOARD_GEOM))

    joint = UsdPhysics.PrismaticJoint.Define(stage, f"{button_prim.GetPath()}/btn_slide")
    joint.CreateBody1Rel().SetTargets([button_prim.GetPath()])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*world_origin))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
    joint.CreateAxisAttr().Set("Z")
    joint.CreateLowerLimitAttr().Set(-BUTTON_TRAVEL)
    joint.CreateUpperLimitAttr().Set(0.0)

    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr().Set("force")
    drive.CreateStiffnessAttr().Set(250.0)   # stiff enough to spring back crisply
    drive.CreateDampingAttr().Set(15.0)
    drive.CreateTargetPositionAttr().Set(0.0)


def make_slider_joint(stage, slider_prim, axis="Y", travel=0.012):
    """Give the REAL slider part a bounded, damped prismatic joint.

    Unlike the button there is no return spring -- a slider stays where it is
    set. Bounded limits keep it on the board; heavy damping removes any inertia;
    gravity is disabled and board collision is filtered so it cannot jam.
    Returns a world-frame move vector for the actuator/pin to follow.
    """
    UsdPhysics.RigidBodyAPI.Apply(slider_prim)
    UsdPhysics.MassAPI.Apply(slider_prim).CreateMassAttr().Set(0.03)
    try:
        from pxr import PhysxSchema
        PhysxSchema.PhysxRigidBodyAPI.Apply(slider_prim).CreateDisableGravityAttr().Set(True)
    except Exception as exc:
        log(f"(could not disable gravity on slider: {exc})")
    for sub in Usd.PrimRange(slider_prim):
        if sub.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(sub)
            UsdPhysics.MeshCollisionAPI.Apply(sub).CreateApproximationAttr().Set("convexHull")
    fp = UsdPhysics.FilteredPairsAPI.Apply(slider_prim)
    fp.CreateFilteredPairsRel().AddTarget(Sdf.Path(BOARD_GEOM))

    origin = UsdGeom.XformCache().GetLocalToWorldTransform(slider_prim).ExtractTranslation()
    joint = UsdPhysics.PrismaticJoint.Define(stage, f"{slider_prim.GetPath()}/slide_joint")
    joint.CreateBody1Rel().SetTargets([slider_prim.GetPath()])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*origin))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
    joint.CreateAxisAttr().Set(axis)
    joint.CreateLowerLimitAttr().Set(0.0)
    joint.CreateUpperLimitAttr().Set(float(travel))
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr().Set("force")
    drive.CreateStiffnessAttr().Set(600.0)   # tracks the commanded position
    drive.CreateDampingAttr().Set(60.0)      # heavily damped -> no overshoot
    drive.CreateTargetPositionAttr().Set(0.0)

    unit = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]),
            "Z": np.array([0, 0, 1.0])}[axis]
    return unit * float(travel)


# ---- ST3 (probe) + ST4 (door) ----------------------------------------------
PROBE_PRIM_NAME = "Probe"
DOOR_PRIM_NAME = "Door"
DOOR_HANDLE_NAME = "tn__DoorHandleNut_nDB"

# ST3 probe handling.  The probe is not lifted vertically out of the clips.
# It is first grasped with an aligned gripper, then pulled along its own axis to
# release it from the holder, and only then lifted.  If it pulls the wrong way in
# your USD, change the sign of PROBE_PULL_VECTOR.
PROBE_GRASP_YAW_DEG = 90.0
PROBE_PULL_VECTOR = np.array([0.0, 0.075, 0.0])
PROBE_LIFT_VECTOR = np.array([0.0, 0.0, 0.105])

# The door hinges along the board X axis at its -Y edge and swings UP.
#
# ST4 is a TOOL-ASSISTED lever open (Webots TBv2023 style) using the PROBE the
# robot retrieved in ST3: the Franka slides the held probe tip under the cover's
# free (+Y) edge; once the tip is within ENGAGE_DISTANCE a TEMPORARY
# UsdPhysics.FixedJoint attaches the Door rigid body to the moving gripper link
# (panda_hand).  The arm then rotates rigidly about the real hinge axis, prying
# the cover UP PAST VERTICAL (>90 deg).  The Door has GRAVITY ENABLED and a 110
# deg hinge limit, so once past ~90 deg gravity carries it to the open limit and
# it stays open after the probe detaches.  Nothing ever commands the hinge
# angle/drive/transform directly.
DOOR_OPEN_DEG = 100.0            # HAND rotation about the hinge (deg); cover FOLLOWS
                                 # (past 90 so gravity keeps it open after release)
DOOR_HINGE_LIMIT_DEG = 110.0     # cover comes to rest against this open limit (gravity)
DOOR_OPEN_SUCCESS_DEG = 90.0     # cover must be lifted past vertical to count as success
DOOR_ANGLE_PREENGAGE_TOL_DEG = 5.0  # cover must stay within this of closed before attach
ENGAGE_DISTANCE = 0.015          # attach only when probe tip is within 15 mm of the edge
HINGE_DRIVE_DAMPING = 0.5        # light damping ONLY; there is NO opening position target
HINGE_JOINT_FRICTION = 0.0       # optional joint friction (0 = none)
RUNTIME_JOINTS_SCOPE = "/World/RuntimeJoints"
PROBE_DOOR_JOINT_PATH = RUNTIME_JOINTS_SCOPE + "/ProbeDoorAttachment"

# ---- Startup camera framing -------------------------------------------------
# The viewport opens already framed on the board + robot instead of the default
# far view.  Eye/target are derived from the board pose; override with, e.g.:
#   TASKBOARD_CAMERA_EYE="-0.15,-0.62,0.55" TASKBOARD_CAMERA_TARGET="0.42,0.0,0.09"
# The eye is an offset RELATIVE to the board centre unless an absolute override
# is supplied.  Defaults give a close oblique view over the robot's shoulder.
CAMERA_EYE_OFFSET = np.array([-0.45, -0.62, 0.50])   # relative to board centre
CAMERA_TARGET = np.array([0.42, 0.0, 0.085])          # ~board centre, biased to controls
# ST4 uses a closer view centred on the door/hinge so the probe engagement and
# the cover rotation are clearly visible and the contact point is not hidden.
ST4_CAMERA_EYE = np.array([0.16, -0.33, 0.30])        # absolute world eye for ST4
ST4_CAMERA_TARGET = np.array([0.40, 0.02, 0.10])      # ~door / hinge region


def make_door_hinge(stage, door_prim, hinge_world, axis="X", open_deg=110.0):
    """Free, damped revolute hinge on the real Door, WITH gravity enabled.

    Uses the corrected frame convention: localRot0 = identity (joint axis in
    world), localRot1 = inverse(door world rotation) so the door's own 180-deg
    CAD rotation does not fight the joint.  There is NO opening drive target; the
    cover only moves when the robot's temporary attachment drags it.  Gravity is
    left ENABLED and the open limit is past vertical, so once the robot lifts the
    cover past ~90 deg gravity carries it to the open limit and holds it there.
    """
    UsdPhysics.RigidBodyAPI.Apply(door_prim)
    UsdPhysics.MassAPI.Apply(door_prim).CreateMassAttr().Set(0.05)
    # Gravity ENABLED (do not disable): needed so the cover stays open past 90 deg.
    for sub in Usd.PrimRange(door_prim):
        if sub.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(sub)
            UsdPhysics.MeshCollisionAPI.Apply(sub).CreateApproximationAttr().Set("convexHull")
    fp = UsdPhysics.FilteredPairsAPI.Apply(door_prim)
    fp.CreateFilteredPairsRel().AddTarget(Sdf.Path(BOARD_GEOM))

    M = UsdGeom.XformCache().GetLocalToWorldTransform(door_prim)
    hinge_local = M.GetInverse().Transform(Gf.Vec3d(*hinge_world))
    door_rot_inv = Gf.Quatf(M.ExtractRotationQuat().GetInverse())

    joint = UsdPhysics.RevoluteJoint.Define(stage, f"{door_prim.GetPath()}/door_hinge")
    joint.CreateBody1Rel().SetTargets([door_prim.GetPath()])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*hinge_world))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*hinge_local))
    joint.CreateLocalRot1Attr().Set(door_rot_inv)
    joint.CreateAxisAttr().Set(axis)
    lo, hi = (0.0, float(open_deg)) if open_deg >= 0 else (float(open_deg), 0.0)
    joint.CreateLowerLimitAttr().Set(lo)
    joint.CreateUpperLimitAttr().Set(hi)
    # FREE hinge: mechanical limits + light damping only.  Stiffness is 0 and
    # there is no opening position target, so the joint never pulls the cover
    # open on its own -- it opens only when the robot drags it.  Gravity holds it
    # closed (against the lower limit) until the probe lifts it past vertical.
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr().Set("force")
    drive.CreateStiffnessAttr().Set(0.0)
    drive.CreateDampingAttr().Set(float(HINGE_DRIVE_DAMPING))
    drive.CreateTargetPositionAttr().Set(0.0)
    drive.CreateTargetVelocityAttr().Set(0.0)
    if HINGE_JOINT_FRICTION > 0.0:
        try:
            pj = PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
            pj.CreateJointFrictionAttr().Set(float(HINGE_JOINT_FRICTION))
        except Exception as exc:
            log(f"(could not set hinge joint friction: {exc})")
    return joint.GetPrim()


def rotate_about_axis(point, origin, axis_unit, theta_rad):
    """Rotate ``point`` about the line through ``origin`` along ``axis_unit``."""
    p = np.asarray(point, dtype=float) - np.asarray(origin, dtype=float)
    k = normalized(axis_unit)
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    rot = p * c + np.cross(k, p) * s + k * float(np.dot(k, p)) * (1.0 - c)
    return np.asarray(origin, dtype=float) + rot


def quat_angle_deg(q0, q1):
    """Absolute rotation angle (deg) between two [w,x,y,z] quaternions."""
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    q0 = q0 / (np.linalg.norm(q0) + 1e-12)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    dot = float(np.clip(abs(np.dot(q0, q1)), 0.0, 1.0))
    return math.degrees(2.0 * math.acos(dot))


def quat_mul(a, b):
    """Hamilton product of two [w,x,y,z] quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def quat_about_axis(axis_unit, theta_rad):
    """[w,x,y,z] quaternion for a rotation of ``theta`` about ``axis_unit``."""
    k = normalized(axis_unit)
    s = math.sin(theta_rad / 2.0)
    return np.array([math.cos(theta_rad / 2.0), k[0] * s, k[1] * s, k[2] * s], dtype=float)


class DoorInteraction:
    """Tool-assisted cover opening (Webots TBv2023 style).

    The robot brings the held probe tip to the cover's free edge.  Once
    the tip is within ``ENGAGE_DISTANCE`` a TEMPORARY ``UsdPhysics.FixedJoint``
    attaches the Door rigid body to the moving gripper link (``panda_hand``).
    The arm then rotates rigidly about the real hinge axis, so the cover follows
    as a physical consequence of the attachment plus its existing revolute hinge.

    The hinge angle/drive/transform is NEVER commanded -- the cover angle is only
    ever MEASURED (from the Door rigid body), and the opening path is generated
    from the real hinge geometry.
    """

    def __init__(self, stage, door_path, hand_path, hinge_world, axis_unit,
                 engage_point, label="Door"):
        self.stage = stage
        self.door_path = str(door_path)
        self.hand_path = str(hand_path)
        self.hinge_world = np.asarray(hinge_world, dtype=float)
        self.axis_unit = normalized(axis_unit)
        self.engage_point = np.asarray(engage_point, dtype=float)
        self.label = label
        # views / baseline (populated after world.reset())
        self.door_view = None
        self.baseline_quat = None
        self.attached = False

    def attach_views(self):
        """Create the door rigid-body view and record the closed-state pose."""
        self.door_view = RigidPrim(prim_paths_expr=self.door_path, name="door_view")
        self.baseline_quat = self._read_quat()

    def _read_quat(self):
        try:
            return np.asarray(self.door_view.get_world_poses()[1][0], dtype=float)
        except Exception:
            return None

    def door_angle_deg(self):
        if self.door_view is None or self.baseline_quat is None:
            return 0.0
        q = self._read_quat()
        if q is None:
            return 0.0
        return quat_angle_deg(self.baseline_quat, q)

    def engage_world(self, theta_deg):
        """World position of the engagement feature after opening by ``theta``."""
        return rotate_about_axis(
            self.engage_point, self.hinge_world, self.axis_unit, math.radians(theta_deg))

    def remove_attachment(self):
        """Remove the temporary fixed joint (leaves the door hinge intact)."""
        jp = self.stage.GetPrimAtPath(PROBE_DOOR_JOINT_PATH)
        if jp and jp.IsValid():
            self.stage.RemovePrim(PROBE_DOOR_JOINT_PATH)
        self.attached = False

    def create_attachment(self):
        """Create a temporary FixedJoint(Door, panda_hand) from current world poses.

        The two joint frames are authored from the current relative transform
        (row-vector convention) so neither body jumps at creation.  Returns True
        on success.
        """
        # Remove any stale joint from a prior run, and verify both bodies exist.
        self.remove_attachment()
        door_prim = self.stage.GetPrimAtPath(self.door_path)
        hand_prim = self.stage.GetPrimAtPath(self.hand_path)
        if not (door_prim and door_prim.IsValid() and hand_prim and hand_prim.IsValid()):
            log("[ST4] cannot attach: Door or panda_hand prim missing")
            return False
        # Confirm the door is already governed by its revolute hinge.
        if not self.stage.GetPrimAtPath(self.door_path + "/door_hinge").IsValid():
            log("[ST4] cannot attach: door hinge not found")
            return False
        UsdGeom.Scope.Define(self.stage, RUNTIME_JOINTS_SCOPE)
        xc = UsdGeom.XformCache()
        w_door = xc.GetLocalToWorldTransform(door_prim)
        w_hand = xc.GetLocalToWorldTransform(hand_prim)
        rel = w_door * w_hand.GetInverse()   # door frame expressed in hand frame
        joint = UsdPhysics.FixedJoint.Define(self.stage, PROBE_DOOR_JOINT_PATH)
        joint.CreateBody0Rel().SetTargets([self.door_path])
        joint.CreateBody1Rel().SetTargets([self.hand_path])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*rel.ExtractTranslation()))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(rel.ExtractRotationQuat()))
        self.attached = True
        return True


class ProbeTool:
    """Scripted rigid 'grasp': after grab(), the probe pose tracks the gripper.

    The probe carries no rigid body -- it is positioned purely by overwriting a
    single transform op each frame. That is reliable (no friction grasp to tune)
    and is enough here because the door is opened by its own driven joint; the
    probe just needs to be carried to and held against the door.
    """

    def __init__(self, stage, probe_prim, hand_prim):
        self.stage = stage
        self.probe = probe_prim
        self.hand = hand_prim
        self.parent = probe_prim.GetParent()
        self.grabbed = False
        self.C = None
        # Convert the probe to a single controllable transform op up-front (before
        # play) so it stays exactly in its holder until grabbed; no mid-sim op
        # reshuffle.
        xc = UsdGeom.XformCache()
        Wp0 = xc.GetLocalToWorldTransform(probe_prim)
        Mp0 = xc.GetLocalToWorldTransform(self.parent)
        L0 = Wp0 * Mp0.GetInverse()
        xf = UsdGeom.Xformable(probe_prim)
        xf.ClearXformOpOrder()
        self.op = xf.AddTransformOp()
        self.op.Set(L0)
        self._Mparent = Mp0  # holder/board is static -> constant

    def grab(self):
        xc = UsdGeom.XformCache()
        Wp = xc.GetLocalToWorldTransform(self.probe)
        Wh = xc.GetLocalToWorldTransform(self.hand)
        self.C = Wp * Wh.GetInverse()   # constant probe-in-hand relation
        self.grabbed = True
        self.update()

    def update(self):
        if not self.grabbed:
            return
        Wh = UsdGeom.XformCache().GetLocalToWorldTransform(self.hand)
        Wp = self.C * Wh
        self.op.Set(Wp * self._Mparent.GetInverse())


def make_material(stage, path, color, roughness=0.35):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/PBR")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def attach_held_pin(stage, hand_path):
    """Create a visible collision pin held in the closed Franka gripper."""
    cyl = UsdGeom.Cylinder.Define(stage, hand_path + "/HeldPin")
    cyl.CreateRadiusAttr(PIN_RAD)
    cyl.CreateHeightAttr(PIN_LEN)
    cyl.CreateAxisAttr("Z")
    UsdGeom.Xformable(cyl.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0, 0, PIN_LEN / 2.0))
    UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())

    # Rounded tip gives more stable visual/contact behavior than a sharp flat end.
    tip = UsdGeom.Sphere.Define(stage, hand_path + "/HeldPinTip")
    tip.CreateRadiusAttr(PIN_RAD * 1.05)
    UsdGeom.Xformable(tip.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0, 0, PIN_LEN))
    UsdPhysics.CollisionAPI.Apply(tip.GetPrim())

    mat = make_material(stage, hand_path + "/HeldPinMat", (0.8, 0.05, 0.05))
    UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(mat)
    UsdShade.MaterialBindingAPI(tip.GetPrim()).Bind(mat)
    return [str(cyl.GetPath()), str(tip.GetPath())]


# The slider is a real, SEPARABLE part: the knob is named "Slider" (5x8x8 mm),
# riding on the track "tn__SliderUnit_mA" (24x65 mm, long axis Y). So the robot
# moves just the knob along the track -- the faithful behaviour.
# NOTE: "tn__PotentiometerUnit_VI" is NOT this -- that's the door's angle-sensor
# potentiometer next to the hinge, which is why targeting it hit the hinge.
FORCE_PROXY_SLIDER = False
SLIDER_PRIM_NAME = "Slider"   # the movable knob riding on tn__SliderUnit_mA
SLIDER_AXIS = "Y"             # track long axis (slot runs along board Y)
SLIDER_TRAVEL = 0.020         # bounded knob travel (m) along the track

# Proxy fallback only (used if the real slider prim can't be found):

# Proxy slider geometry/placement (world frame). Travel is along board +X and is
# bounded by the joint limits below, so the knob always stays on the board.
SLIDER_PROXY_TRAVEL = 0.040
SLIDER_PROXY_HANDLE = np.array([0.016, 0.016, 0.012], dtype=float)


def create_proxy_slider(stage, button_top_world):
    """A bounded, damped physics slider knob (no real knob exists in the CAD)."""
    root_path = "/World/ST2ProxySlider"
    UsdGeom.Xform.Define(stage, root_path)

    travel = float(SLIDER_PROXY_TRAVEL)
    handle_size = SLIDER_PROXY_HANDLE.copy()
    move_vec = np.array([travel, 0.0, 0.0], dtype=float)  # slide along board +X

    # Place on the board top surface, centre-left, clear of the two buttons.
    knob_top_z = float(button_top_world[2]) + 0.004
    start_top = np.array([BOARD_POS[0] - 0.035, 0.015, knob_top_z], dtype=float)
    end_top = start_top + move_vec

    # Rail: static visual + collision, running along the travel.
    rail_size = np.array([travel + 0.025, 0.012, 0.004], dtype=float)
    rail_center = (start_top + end_top) / 2.0
    rail_center[2] = start_top[2] - handle_size[2] - 0.001
    rail = UsdGeom.Cube.Define(stage, root_path + "/Rail")
    rail.CreateSizeAttr(1.0)
    UsdGeom.Xformable(rail.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*rail_center.tolist()))
    UsdGeom.Xformable(rail.GetPrim()).AddScaleOp().Set(Gf.Vec3f(*rail_size.tolist()))
    UsdShade.MaterialBindingAPI(rail.GetPrim()).Bind(
        make_material(stage, root_path + "/RailMat", (0.08, 0.08, 0.08), roughness=0.6))
    UsdPhysics.CollisionAPI.Apply(rail.GetPrim())

    # Knob: dynamic rigid body.
    handle_center = start_top.copy()
    handle_center[2] = start_top[2] - handle_size[2] / 2.0
    handle = UsdGeom.Cube.Define(stage, root_path + "/Handle")
    handle.CreateSizeAttr(1.0)
    UsdGeom.Xformable(handle.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*handle_center.tolist()))
    UsdGeom.Xformable(handle.GetPrim()).AddScaleOp().Set(Gf.Vec3f(*handle_size.tolist()))
    UsdShade.MaterialBindingAPI(handle.GetPrim()).Bind(
        make_material(stage, root_path + "/HandleMat", (0.85, 0.85, 0.85), roughness=0.4))
    UsdPhysics.CollisionAPI.Apply(handle.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(handle.GetPrim())
    UsdPhysics.MassAPI.Apply(handle.GetPrim()).CreateMassAttr().Set(0.02)
    try:
        from pxr import PhysxSchema
        PhysxSchema.PhysxRigidBodyAPI.Apply(handle.GetPrim()).CreateDisableGravityAttr().Set(True)
    except Exception:
        pass
    # Knob must not fight the board/rail; the joint governs it entirely.
    fp = UsdPhysics.FilteredPairsAPI.Apply(handle.GetPrim())
    fp.CreateFilteredPairsRel().SetTargets([Sdf.Path(BOARD_GEOM), rail.GetPath()])

    # Prismatic joint: world -> knob, bounded by limits + damped (no inertia).
    handle_origin = UsdGeom.XformCache().GetLocalToWorldTransform(
        handle.GetPrim()).ExtractTranslation()
    joint = UsdPhysics.PrismaticJoint.Define(stage, root_path + "/Handle/slide_joint")
    joint.CreateBody1Rel().SetTargets([handle.GetPath()])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*handle_origin))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
    joint.CreateAxisAttr().Set("X")
    joint.CreateLowerLimitAttr().Set(0.0)
    joint.CreateUpperLimitAttr().Set(travel)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr().Set("force")
    drive.CreateStiffnessAttr().Set(400.0)   # tracks the target position
    drive.CreateDampingAttr().Set(40.0)      # heavily damped -> no overshoot
    drive.CreateTargetPositionAttr().Set(0.0)

    log(f"ST2 proxy slider (bounded physics joint): start_top={np.round(start_top, 3)} "
        f"travel={travel*1000:.0f}mm axis=X")
    return handle.GetPrim(), start_top, move_vec, [root_path]


class SliderActuator:
    """Drives the slider via its bounded, damped prismatic joint (no inertia)."""

    def __init__(self, prim, start_top, move_vector, label):
        self.prim = prim
        self.start_top = np.asarray(start_top, dtype=float)
        self.move_vector = np.asarray(move_vector, dtype=float)
        self.label = label
        self.travel = float(np.linalg.norm(self.move_vector))
        self.progress = 0.0
        self.drive = None
        self.drive_op = None
        # Prefer the physics prismatic joint created by create_proxy_slider.
        stage = prim.GetStage()
        jprim = stage.GetPrimAtPath(prim.GetPath().AppendChild("slide_joint"))
        if jprim and jprim.IsValid():
            self.drive = UsdPhysics.DriveAPI.Get(jprim, "linear")
        if self.drive is None:
            # Fallback (only if a CAD slider is forced): scripted xform.
            self.drive_op = get_or_add_translate_op(prim, suffix="st2_drive")
        self.set_progress(0.0)

    @property
    def end_top(self):
        return self.start_top + self.move_vector

    def set_progress(self, progress):
        self.progress = float(np.clip(progress, 0.0, 1.0))
        if self.drive is not None:
            self.drive.GetTargetPositionAttr().Set(self.travel * self.progress)
        elif self.drive_op is not None:
            offset = self.move_vector * self.progress
            self.drive_op.Set(Gf.Vec3d(*offset.tolist()))

    def top_at(self, progress):
        return self.start_top + self.move_vector * float(np.clip(progress, 0.0, 1.0))


def path_from_actor(actor_id):
    if not HAVE_CONTACT_REPORTS:
        return str(actor_id)
    try:
        return str(PhysicsSchemaTools.intToSdfPath(actor_id))
    except Exception:
        return str(actor_id)


def v3_to_tuple(v):
    if v is None:
        return ""
    try:
        return f"({float(v[0]):.5f},{float(v[1]):.5f},{float(v[2]):.5f})"
    except Exception:
        return str(v)


def _impulse_magnitude(value):
    """Return a scalar magnitude for a PhysX contact impulse.

    The impulse is typically a ``carb.Float3`` (or Gf.Vec3f); it may also be a
    scalar or the empty-string default.  This never raises and never compares
    against carb types (a ``carb.Float3 == ''`` comparison throws inside pybind
    and would abort the simulation from within the contact callback).
    """
    if value is None:
        return 0.0
    for getter in (lambda v: (v[0], v[1], v[2]), lambda v: (v.x, v.y, v.z)):
        try:
            x, y, z = getter(value)
            return math.sqrt(float(x) ** 2 + float(y) ** 2 + float(z) ** 2)
        except Exception:
            continue
    try:
        return abs(float(value))
    except Exception:
        return 0.0


def install_contact_logger(state, contact_monitor=None):
    """Subscribe to PhysX contact reports and stream contacts to CSV.

    If ``contact_monitor`` is provided (a DoorInteraction), each report is also
    forwarded to it so ST4 can confirm REAL robot<->handle/door contact.
    """
    if not HAVE_CONTACT_REPORTS:
        return None, None

    os.makedirs(LOG_DIR, exist_ok=True)
    contact_file = open(CONTACT_CSV, "w", newline="")
    writer = csv.writer(contact_file)
    writer.writerow([
        "step",
        "phase",
        "actor0",
        "actor1",
        "position",
        "normal",
        "impulse",
        "separation",
    ])
    seen_pairs = set()

    def on_contact_report_event(contact_headers, contact_data):
        for header in contact_headers:
            actor0 = path_from_actor(header.actor0)
            actor1 = path_from_actor(header.actor1)
            pair = tuple(sorted((actor0, actor1)))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                if PRINT_EACH_UNIQUE_PAIR_ONCE:
                    log(
                        f"COLLISION pair first seen at step={state['step']} "
                        f"phase={state['phase']}: {actor0}  <->  {actor1}"
                    )

            num_contacts = int(getattr(header, "num_contact_data", 0))
            offset = int(getattr(header, "contact_data_offset", 0))
            if num_contacts <= 0:
                writer.writerow([state["step"], state["phase"], actor0, actor1, "", "", "", ""])
                if contact_monitor is not None:
                    contact_monitor.note_contact(actor0, actor1, 0.0)
                continue

            header_max_impulse = 0.0
            for i in range(num_contacts):
                contact = contact_data[offset + i]
                pos = v3_to_tuple(getattr(contact, "position", None))
                normal = v3_to_tuple(getattr(contact, "normal", None))
                impulse = getattr(contact, "impulse", "")
                separation = getattr(contact, "separation", "")
                header_max_impulse = max(header_max_impulse, _impulse_magnitude(impulse))
                writer.writerow([
                    state["step"],
                    state["phase"],
                    actor0,
                    actor1,
                    pos,
                    normal,
                    impulse,
                    separation,
                ])
                if PRINT_EVERY_CONTACT:
                    log(
                        f"CONTACT step={state['step']} phase={state['phase']} "
                        f"{actor0} <-> {actor1} pos={pos} normal={normal} "
                        f"impulse={impulse} separation={separation}"
                    )
            if contact_monitor is not None:
                try:
                    contact_monitor.note_contact(actor0, actor1, header_max_impulse)
                except Exception as exc:
                    log(f"(contact monitor note failed: {exc})")
        contact_file.flush()

    sub = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
        on_contact_report_event
    )
    return sub, contact_file


class FrankaControlAdapter:
    """Unify the Isaac Sim 5.1 (RMPflow) and 6.x (experimental dIK) Franka APIs.

    The rest of the script speaks a single Cartesian language:

      * ``command_tcp(target_tcp, orientation_quat)`` -- drive the tool-centre
        point (TCP) to a world pose;
      * ``set_gripper_half_opening(half)`` -- set each finger joint target, in
        metres.

    ``target_tcp`` is expressed in the legacy RMPflow end-effector frame
    (``right_gripper``), which sits ``TCP_BELOW_HAND`` below ``panda_hand``.
    The experimental backend drives the ``panda_hand`` link directly, so it
    converts the TCP target into a ``panda_hand`` target by lifting it along the
    tool approach axis.  Every motion phase in this demo points the tool
    straight down (orientation ``euler[0, pi, yaw]``), so that axis is world
    +Z and the conversion is a constant +Z offset -- keeping the pin geometry
    identical to the legacy behaviour.
    """

    _MOTION_METHOD = {
        "legacy": "RMPFlowController.forward + Franka.apply_action",
        "experimental": "Franka.set_end_effector_pose (differential IK)",
    }

    def __init__(self, backend, prim_path):
        self.backend = backend
        self.prim_path = prim_path
        self.hand_path = prim_path + "/panda_hand"
        self.robot = None
        self.controller = None
        self.initialized = False

    @property
    def franka_class_name(self):
        return f"{Franka.__module__}.{Franka.__name__}"

    @property
    def motion_method(self):
        return self._MOTION_METHOD[self.backend]

    def create(self, world):
        """Instantiate the robot at ``prim_path`` BEFORE ``world.reset()``."""
        if self.backend == "legacy":
            # Legacy Franka is an isaacsim.core.api robot and must be registered
            # with the World scene so the World manages its articulation.
            self.robot = world.scene.add(
                Franka(
                    prim_path=self.prim_path,
                    name="franka",
                    position=np.array([0.0, 0.0, 0.0]),
                )
            )
        else:
            # Experimental Franka loads its own USD asset and is an
            # isaacsim.core.experimental Articulation.  It must NOT be passed
            # through world.scene.add(...): it registers itself with the
            # SimulationManager and becomes valid on world.reset().
            self.robot = Franka(robot_path=self.prim_path, create_robot=True)
        return self.robot

    def initialize(self):
        """Finish control setup AFTER ``world.reset()`` (physics view is live)."""
        if self.backend == "legacy":
            self.controller = RMPFlowController(
                name="rmpflow", robot_articulation=self.robot
            )
            self.controller.reset()
        else:
            if not self.robot.is_physics_tensor_entity_valid():
                raise RuntimeError(
                    "Experimental Franka physics view is not valid after "
                    "world.reset(); cannot initialize Cartesian control. "
                    "Check that the articulation loaded at "
                    f"{self.prim_path!r} and that physics is playing."
                )
            # Start from the known default pose (open gripper) for parity with
            # the legacy controller.reset().
            self.robot.reset_to_default_pose()
        self.initialized = True

    # Default Franka arm configuration (joints 0-6).  Driving back to this before
    # ST4 clears the null-space drift accumulated over ST1-ST3, so the position
    # differential IK can reliably lower the hand onto the door handle nut.
    HOME_ARM_DOFS = [0.012, -0.568, 0.0, -2.811, 0.0, 3.037, 0.741]

    def drive_to_home(self):
        """Drive the arm joints toward the default configuration (smooth)."""
        if self.backend == "experimental":
            self.robot.set_dof_position_targets(
                np.array(self.HOME_ARM_DOFS, dtype=np.float32),
                dof_indices=list(range(7)))
        else:
            # Legacy backend: best-effort joint target via the articulation.
            try:
                self.robot.set_joint_positions(
                    np.array(self.HOME_ARM_DOFS, dtype=np.float32),
                    joint_indices=list(range(7)))
            except Exception:
                pass

    def command_tcp(self, target_tcp, orientation_quat):
        """Send one Cartesian control command for ``target_tcp``."""
        if self.backend == "legacy":
            self.robot.apply_action(
                self.controller.forward(
                    target_end_effector_position=target_tcp,
                    target_end_effector_orientation=orientation_quat,
                )
            )
        else:
            # Convert the RMPflow TCP target into a panda_hand target (the tool
            # points down in every phase, so lift by TCP_BELOW_HAND along +Z).
            hand_target = np.asarray(target_tcp, dtype=float) + np.array(
                [0.0, 0.0, TCP_BELOW_HAND]
            )
            self.robot.set_end_effector_pose(
                position=hand_target,
                orientation=np.asarray(orientation_quat, dtype=float),
            )

    def set_gripper_half_opening(self, half_opening):
        """Set each finger joint target to ``half_opening`` metres."""
        positions = np.array([half_opening, half_opening], dtype=np.float32)
        try:
            if self.backend == "legacy":
                self.robot.gripper.set_joint_positions(positions)
            else:
                self.robot.set_gripper_position(positions)
        except Exception as exc:
            log(f"could not set gripper opening to {half_opening:.4f} m: {exc}")


def set_gripper_half_opening(franka, half_opening):
    franka.set_gripper_half_opening(half_opening)


def command_gripper_to_hold_pin(franka):
    """Close the Franka gripper to a small opening suitable for the attached pin."""
    set_gripper_half_opening(franka, GRIPPER_HALF_OPENING_FOR_PIN)
    log(
        "gripper set to hold pin: "
        f"finger joints {GRIPPER_HALF_OPENING_FOR_PIN * 1000:.1f} mm each"
    )


def gripper_opening_for_phase(phase, door=None):
    # ST3: approach the probe with open fingers, then close around it.
    if phase in ("ST3_TRANSIT", "ST3_DESCEND"):
        return GRIPPER_OPEN_HALF_OPENING
    if phase in ("ST3_GRASP", "ST3_PULL_RELEASE", "ST3_LIFT"):
        return GRIPPER_PROBE_HALF_OPENING
    # ST4 keeps holding the retrieved probe (same closed gripper as for the pin).
    return GRIPPER_HALF_OPENING_FOR_PIN


def tcp_for_tip_position(tip_world):
    """TCP target so the held tool tip reaches tip_world.

    Used for the pressing pin in ST1/ST2 and for the retrieved probe in ST4;
    both point straight down and their working tip sits ~PIN_LEN below panda_hand.
    """
    tip_world = np.asarray(tip_world, dtype=float)
    return np.array([tip_world[0], tip_world[1], tip_world[2] + TIP_BELOW_TCP], dtype=float)


def lerp(a, b, t):
    t = float(np.clip(t, 0.0, 1.0))
    return np.asarray(a, dtype=float) * (1.0 - t) + np.asarray(b, dtype=float) * t


def resolve_board_usd() -> str:
    """Resolve the task-board USD asset deterministically.

    Preference order:
      1. TASKBOARD_USD, if set -- an explicit override for an alternative asset;
      2. the repository-local default next to this script (Path(__file__)).

    The path is never guessed: no unrelated directory is searched and no
    "first *.usd found" heuristic is used.  A missing file fails immediately
    with a diagnostic identifying the resolved path and where it came from.
    """
    configured_path = os.environ.get("TASKBOARD_USD")

    if configured_path:
        board_path = Path(configured_path).expanduser()
        source = "TASKBOARD_USD override"
    else:
        board_path = DEFAULT_BOARD_USD
        source = "repository-local default"

    board_path = board_path.resolve()

    if not board_path.is_file():
        raise FileNotFoundError(
            "Task-board USD asset was not found.\n"
            f"Resolved path: {board_path}\n"
            f"Path source: {source}\n"
            f"Repository directory: {REPO_DIR}\n"
            "Set TASKBOARD_USD to an existing USD file only when using "
            "an alternative task-board asset."
        )

    log(f"board USD source: {source}")
    log(f"board USD path: {board_path}")

    return str(board_path)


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
    log(f"(ignoring malformed {name}={raw!r}; expected 'x,y,z')")
    return None


def compute_startup_camera(board_center):
    """Return (eye, target) for the startup view, honouring env overrides.

    The target defaults near the board centre; the eye defaults to a fixed
    offset RELATIVE to the board centre (an oblique elevated view over the
    robot's shoulder).  TASKBOARD_CAMERA_EYE, if set, is an ABSOLUTE eye.
    """
    # Precedence: --camera-target/--camera-eye, then the environment, then defaults.
    target = (np.asarray(ARGS.camera_target, dtype=float) if ARGS.camera_target
              else _parse_vec3_env("TASKBOARD_CAMERA_TARGET"))
    if target is None:
        target = np.asarray(CAMERA_TARGET, dtype=float)
    eye_abs = (np.asarray(ARGS.camera_eye, dtype=float) if ARGS.camera_eye
               else _parse_vec3_env("TASKBOARD_CAMERA_EYE"))
    if eye_abs is not None:
        eye = eye_abs
    else:
        eye = np.asarray(board_center, dtype=float) + np.asarray(CAMERA_EYE_OFFSET, dtype=float)
    return eye, target


def apply_camera_view(eye, target):
    """Set the active viewport camera using the Isaac Sim 6.0.1 ViewportManager.

    Falls back to the isaacsim.core.utils.viewports utility if the manager is
    unavailable (e.g. on legacy installs).  Failures are logged, not hidden.
    """
    try:
        from isaacsim.core.rendering_manager import ViewportManager

        camera = ViewportManager.get_camera()
        ViewportManager.set_camera_view(
            camera,
            eye=[float(eye[0]), float(eye[1]), float(eye[2])],
            target=[float(target[0]), float(target[1]), float(target[2])],
        )
        return "ViewportManager"
    except Exception as exc:
        try:
            from isaacsim.core.utils.viewports import set_camera_view

            set_camera_view(
                eye=np.asarray(eye, dtype=float),
                target=np.asarray(target, dtype=float),
                camera_prim_path="/OmniverseKit_Persp",
            )
            return "set_camera_view"
        except Exception as exc2:
            log(f"(could not set startup camera: {exc} / {exc2})")
            return None


def capture_viewport(tag):
    """Optional: save a viewport screenshot when TASKBOARD_SHOTS is set.

    Writes <TASKBOARD_SHOTS>/<tag>.png.  Used only for validation; a normal
    launch (no env var) is unaffected.
    """
    shots_dir = os.environ.get("TASKBOARD_SHOTS")
    if not shots_dir:
        return
    try:
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file

        os.makedirs(shots_dir, exist_ok=True)
        vp = get_active_viewport()
        capture_viewport_to_file(vp, os.path.join(shots_dir, f"{tag}.png"))
    except Exception as exc:
        log(f"(viewport capture '{tag}' failed: {exc})")


def main():
    print_plan()

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    stage = world.stage
    physics_dt = float(world.get_physics_dt())
    if METADATA is not None:
        METADATA.set("physics_dt", physics_dt)

    # Offscreen capture (images / video).  Only a camera prim is created here;
    # render products and the FFmpeg pipe are allocated in capture.start() once
    # the startup framing is known.  Nothing is rendered when neither images nor
    # video were requested.
    capture = None
    if OUTPUT is not None and wants_capture(ARGS):
        capture = CaptureManager(ARGS, OUTPUT, stage, physics_dt, log=log)
        RUN_STATE["capture"] = capture

    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(1000.0)
    UsdLux.DistantLight.Define(stage, "/World/KeyLight").CreateIntensityAttr(300.0)

    wrapper = UsdGeom.Xform.Define(stage, BOARD_PRIM)
    UsdGeom.Xformable(wrapper.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*BOARD_POS.tolist()))
    add_reference_to_stage(usd_path=resolve_board_usd(), prim_path=BOARD_GEOM)

    button = find_child(stage.GetPrimAtPath(BOARD_GEOM), TARGET_BUTTON)
    if button is None:
        raise RuntimeError(f"Could not find target button prim named {TARGET_BUTTON!r} under {BOARD_GEOM}")
    button_path = str(button.GetPath())
    button_top = bbox_top_center(stage, button)
    log(f"ST1 blue button '{TARGET_BUTTON}' localized at top={np.round(button_top, 4)}")

    # Prefer the REAL slider part (tn__PotentiometerUnit_VI) by exact name.
    slider_prim = None
    if not FORCE_PROXY_SLIDER:
        named = find_child(stage.GetPrimAtPath(BOARD_GEOM), SLIDER_PRIM_NAME)
        slider_prim = named if (named and named.IsValid()) else find_slider_candidate(stage, BOARD_GEOM)
    slider_extra_contact_roots = []
    slider_is_real = False
    if slider_prim and slider_prim.IsValid():
        slider_path = str(slider_prim.GetPath())
        slider_top = bbox_top_center(stage, slider_prim)
        slider_label = slider_prim.GetName()
        slider_is_real = True
        log(f"ST2 real slider '{slider_label}' at {slider_path}, top={np.round(slider_top, 4)}, "
            f"axis={SLIDER_AXIS}, travel={SLIDER_TRAVEL*1000:.0f}mm")
    else:
        slider_prim, slider_top, slider_move_vector, slider_extra_contact_roots = create_proxy_slider(
            stage, button_top
        )
        slider_path = str(slider_prim.GetPath())
        slider_label = "ST2ProxySlider"

    # ST3/ST4 parts. Keep all moving parts out of the fixed-board collider pass.
    board_root = stage.GetPrimAtPath(BOARD_GEOM)
    door_prim = find_child(board_root, DOOR_PRIM_NAME)
    probe_prim = find_child(board_root, PROBE_PRIM_NAME)
    handle_prim = find_child(board_root, DOOR_HANDLE_NAME)
    door_path = str(door_prim.GetPath()) if (door_prim and door_prim.IsValid()) else ""
    probe_path = str(probe_prim.GetPath()) if (probe_prim and probe_prim.IsValid()) else ""

    skip_paths = [button_path, slider_path]
    if door_path:
        skip_paths.append(door_path)
    if probe_path:
        skip_paths.append(probe_path)
    n_static = add_static_collision(stage, BOARD_GEOM, skip_paths)
    log(f"board prepared: {n_static} static collision meshes")

    make_button_spring(
        stage,
        button,
        UsdGeom.XformCache().GetLocalToWorldTransform(button).ExtractTranslation(),
    )

    # The real slider gets a bounded, damped prismatic joint on the part itself.
    # (The proxy already built its own joint inside create_proxy_slider.)
    if slider_is_real:
        slider_move_vector = make_slider_joint(
            stage, slider_prim, axis=SLIDER_AXIS, travel=SLIDER_TRAVEL)
    slider = SliderActuator(slider_prim, slider_top, slider_move_vector, slider_label)

    # ST4 door: FREE, damped revolute hinge on the real Door.  The cover is
    # opened only by the robot physically grasping the handle nut and moving it
    # along the hinge arc -- the state machine never commands the hinge.
    door = None
    if door_prim and door_prim.IsValid():
        dr = bbox_range(stage, door_prim)
        dmn, dmx = dr.GetMin(), dr.GetMax()
        hinge_world = np.array([(dmn[0] + dmx[0]) / 2.0, dmn[1], (dmn[2] + dmx[2]) / 2.0])
        # Gravity-enabled hinge with the open limit past vertical (110 deg).
        make_door_hinge(stage, door_prim, hinge_world, axis="X",
                        open_deg=DOOR_HINGE_LIMIT_DEG)
        # Engagement point = the cover's FREE (+Y) edge, so the probe engages
        # under the lip and pries it up (Webots-style), rather than pressing on
        # the handle nut on top.
        engage_point = np.array([(dmn[0] + dmx[0]) / 2.0, dmx[1] - 0.004,
                                 dmx[2] + 0.001])
        door = DoorInteraction(
            stage=stage, door_path=door_path, hand_path="/World/Franka/panda_hand",
            hinge_world=hinge_world, axis_unit=np.array([1.0, 0.0, 0.0]),
            engage_point=engage_point, label="Door")
        log(f"ST4 door hinge at world {np.round(hinge_world, 4)}, FREE hinge, "
            f"GRAVITY ON, open limit {DOOR_HINGE_LIMIT_DEG:.0f}deg (damping={HINGE_DRIVE_DAMPING})")
        log(f"ST4 engagement point (cover free edge) at {np.round(engage_point, 4)}; "
            f"engage<= {ENGAGE_DISTANCE*1000:.0f}mm, lift {DOOR_OPEN_DEG:.0f}deg (past 90), "
            f"success>= {DOOR_OPEN_SUCCESS_DEG:.0f}deg")
    else:
        log("ST4 door: 'Door' prim not found; ST4 will hold instead")

    franka = FrankaControlAdapter(FRANKA_BACKEND, "/World/Franka")
    franka.create(world)
    log("=" * 56)
    log("Franka control backend diagnostics:")
    log(f"   Isaac Sim API backend : {franka.backend}")
    log(f"   Franka class          : {franka.franka_class_name}")
    log(f"   Motion-control method : {franka.motion_method}")
    log(f"   Robot prim path       : {franka.prim_path}")
    if FRANKA_BACKEND == "experimental" and LEGACY_IMPORT_ERROR is not None:
        log(f"   (legacy API absent    : {LEGACY_IMPORT_ERROR})")
        log(f"   (experimental ext     : {EXPERIMENTAL_EXT})")
    log("=" * 56)

    pin_paths = attach_held_pin(stage, "/World/Franka/panda_hand")
    log("attached a thin red pin/stylus to panda_hand; the gripper will close around it")

    # ST3 probe: prepare a scripted-grasp tool on the real Probe part (set up its
    # single controllable transform op BEFORE play so it stays in its holder).
    probe_tool = None
    if probe_prim and probe_prim.IsValid():
        probe_tool = ProbeTool(
            stage, probe_prim, stage.GetPrimAtPath("/World/Franka/panda_hand"))
        log("ST3 probe tool ready (scripted rigid grasp)")
    else:
        log("ST3 probe: 'Probe' prim not found; ST3 will hold instead")

    cr_count = enable_contact_reports(
        stage,
        [
            BOARD_GEOM,
            slider_path,
            *slider_extra_contact_roots,
            "/World/Franka",
            "/World/Franka/panda_hand",
            *pin_paths,
            *( [door_path] if door_path else [] ),
            *( [probe_path] if probe_path else [] ),
        ],
    )
    log(f"contact reports enabled on {cr_count} prims; CSV: {CONTACT_CSV}")

    world.reset()
    franka.initialize()
    log(f"   Robot initialization  : COMPLETED ({franka.backend} backend, "
        f"method={franka.motion_method})")
    command_gripper_to_hold_pin(franka)

    # Let the gripper pose settle visually.
    for _ in range(30):
        world.step(render=RENDER_EACH_STEP)

    # Door rigid-body view + closed-state baseline for angle measurement.
    if door is not None:
        door.attach_views()
        log(f"ST4 door view attached; closed-state angle "
            f"{door.door_angle_deg():.2f} deg")

    # ---- Startup camera framing --------------------------------------------
    # Frame the board + robot right away, re-applying across a few render-only
    # updates because Isaac Sim can overwrite the camera during the first frames.
    board_center = np.array([BOARD_POS[0], BOARD_POS[1], BOARD_POS[2] + 0.02])
    cam_eye, cam_target = compute_startup_camera(board_center)
    cam_api = None
    for _ in range(3):
        cam_api = apply_camera_view(cam_eye, cam_target)
        world.step(render=RENDER_EACH_STEP)
    log("=" * 56)
    log("Startup camera:")
    log(f"   API                   : {cam_api}")
    log(f"   eye                   : {np.round(cam_eye, 4).tolist()}")
    log(f"   target                : {np.round(cam_target, 4).tolist()}")
    log("=" * 56)
    capture_viewport("00_startup")
    if capture is not None:
        capture.set_view(cam_eye, cam_target)
        capture.start()
        capture.milestone("initial")

    btn_view = RigidPrim(prim_paths_expr=button_path, name="btn_view")
    try:
        hand_view = RigidPrim(prim_paths_expr="/World/Franka/panda_hand", name="hand_view")
    except Exception:
        hand_view = None

    # ST1 button targets.
    button_hover_tip = button_top + np.array([0.0, 0.0, BUTTON_HOVER_H])
    button_press_tip = button_top + np.array([0.0, 0.0, -PRESS_DEPTH])
    button_hover_tcp = tcp_for_tip_position(button_hover_tip)
    button_press_tcp = tcp_for_tip_position(button_press_tip)

    # ST2 slider targets.  Push the side wall of the slider knob rather than
    # pressing the top.  This also makes the motion read as "pushing", not
    # "pulling from above".
    if SLIDER_SIDE_PUSH:
        slider_start_tip = bbox_side_point_for_push(
            stage, slider.prim, slider.top_at(0.0), slider.move_vector)
        slider_end_tip = slider_start_tip + slider.move_vector
        log(f"ST2 side-push point: start={np.round(slider_start_tip, 4)} "
            f"end={np.round(slider_end_tip, 4)}")
    else:
        slider_start_tip = slider.top_at(0.0) + np.array([0.0, 0.0, SLIDER_TIP_CLEARANCE])
        slider_end_tip = slider.top_at(1.0) + np.array([0.0, 0.0, SLIDER_TIP_CLEARANCE])
    slider_start_hover_tcp = tcp_for_tip_position(slider_start_tip + np.array([0.0, 0.0, SLIDER_HOVER_H]))
    slider_start_touch_tcp = tcp_for_tip_position(slider_start_tip)
    slider_end_touch_tcp = tcp_for_tip_position(slider_end_tip)
    slider_end_hover_tcp = tcp_for_tip_position(slider_end_tip + np.array([0.0, 0.0, SLIDER_HOVER_H]))

    down_q = euler_angles_to_quat(np.array([0.0, math.pi, math.radians(TOOL_YAW_DEG)]))
    probe_q = euler_angles_to_quat(np.array([0.0, math.pi, math.radians(PROBE_GRASP_YAW_DEG)]))

    def orientation_for_phase(phase):
        # ST3 aligns the fingers with the probe body (yawed).  ST4 grasps the
        # small round handle nut from directly above (plain downward gripper).
        if phase.startswith("ST3"):
            return probe_q
        return down_q

    # ST3 probe targets: grasp the probe body, pull it along its axis to release
    # from the clips, then lift. The gripper yaw is changed to PROBE_GRASP_YAW_DEG
    # before descending so the fingers are aligned with the probe.
    if probe_tool is not None:
        pr = bbox_range(stage, probe_prim)
        pmn, pmx = pr.GetMin(), pr.GetMax()
        cx = (pmn[0] + pmx[0]) / 2.0
        probe_tip_w = np.array([cx, pmn[1], (pmn[2] + pmx[2]) / 2.0])
        probe_grasp_w = np.array([cx, pmn[1] + 0.030, pmx[2] + 0.004])
        probe_grasp_hover = probe_grasp_w + np.array([0.0, 0.0, 0.10])
        probe_pull_w = probe_grasp_w + PROBE_PULL_VECTOR
        probe_grasp_lift = probe_pull_w + PROBE_LIFT_VECTOR
        tip_offset = probe_tip_w - probe_grasp_w   # tip vs TCP, fixed orientation while carried
        log(f"ST3 probe grasp~{np.round(probe_grasp_w, 3)} "
            f"pull_to~{np.round(probe_pull_w, 3)} tip~{np.round(probe_tip_w, 3)} "
            f"yaw={PROBE_GRASP_YAW_DEG:.0f}deg")
    else:
        probe_grasp_w = probe_grasp_hover = probe_pull_w = probe_grasp_lift = None
        tip_offset = np.zeros(3)

    # ST4 tool-assisted engagement anchors.  The held-probe TIP is driven to the
    # cover feature (targets converted to TCP via tcp_for_tip_position).
    #
    # ST4 is reached from the ST3 probe-lift configuration, in which the redundant
    # 7-DOF arm settles in a pose the differential IK cannot lower onto the board.
    # We first route the hand through a canonical high, board-centred pre-position
    # to RECONFIGURE the arm, after which the descent onto the feature converges.
    ST4_HOVER_H = 0.11                             # hover above the feature
    ST4_CANON_TCP = np.array([0.35, 0.0, 0.30])    # arm-reconfigure pre-position (TCP)
    if door is not None:
        engage_tip = door.engage_world(0.0)        # closed-state feature point (world)
        engage_tcp = tcp_for_tip_position(engage_tip)
        engage_hover_tcp = tcp_for_tip_position(engage_tip + np.array([0.0, 0.0, ST4_HOVER_H]))
    else:
        engage_tip = engage_tcp = engage_hover_tcp = None

    for _ in range(40):
        world.step(render=RENDER_EACH_STEP)

    try:
        button_rest_z = float(btn_view.get_world_poses()[0][0][2])
        measure_button = True
    except Exception as exc:
        button_rest_z = 0.0
        measure_button = False
        log(f"button readout unavailable: {exc}")

    def diag_button(tag):
        try:
            hand_z = float(hand_view.get_world_poses()[0][0][2]) if hand_view else float("nan")
            button_z = float(btn_view.get_world_poses()[0][0][2])
            log(
                f"     [diag {tag}] held_pin_tip_est={hand_z - PIN_LEN:.3f}  "
                f"button_top={button_top[2]:.3f}  button_z={button_z:.3f}  "
                f"sink={(button_rest_z - button_z) * 1000:.1f}mm"
            )
        except Exception as exc:
            log(f"     [diag {tag}] {exc}")

    state = {"step": 0, "phase": "INIT"}
    contact_sub, contact_file = install_contact_logger(state)

    # Timeline in simulation steps.
    D_ST1_APPROACH = 180
    D_ST1_PRESS = 300
    D_ST1_RELEASE = 160
    D_ST2_TRANSIT = 180
    D_ST2_DESCEND = 100
    D_ST2_DRAG = 360
    D_ST2_RELEASE = 160
    D_ST3_TRANSIT = 220   # slider -> above probe, while rotating/opening gripper
    D_ST3_DESCEND = 130   # lower onto probe body
    D_ST3_GRASP = 90      # close fingers before scripted attach
    D_ST3_PULL = 180      # pull along probe axis to release from the holder
    D_ST3_LIFT = 140      # lift the released probe clear of the board
    # ST4 is a tool-assisted lever open (no hinge commands): reconfigure, bring
    # the probe tip to the cover's free edge, attach a temporary fixed joint on
    # real proximity, rotate the arm about the hinge so the cover follows past
    # vertical, release (gravity then holds it open).
    D_ST4_HOME = 250      # drive the arm back to its home joint config (clears ST1-3 drift)
    D_ST4_APPROACH = 260  # reconfigure at canonical pose, then hover above the edge
    D_ST4_INSERT = 200    # lower the probe tip onto the cover free edge
    D_ST4_ENGAGE = 120    # confirm proximity and create the temporary attachment
    D_ST4_LIFT = 520      # rotate the arm ~100 deg about the hinge; the cover follows
    D_ST4_RELEASE = 120   # remove the attachment; gravity starts carrying it open
    D_ST4_RETREAT = 300   # lift the probe away while gravity settles the cover open

    t0 = 0
    t1 = t0 + D_ST1_APPROACH
    t2 = t1 + D_ST1_PRESS
    t3 = t2 + D_ST1_RELEASE
    t4 = t3 + D_ST2_TRANSIT
    t5 = t4 + D_ST2_DESCEND
    t6 = t5 + D_ST2_DRAG
    t7 = t6 + D_ST2_RELEASE
    t8 = t7 + D_ST3_TRANSIT
    t9 = t8 + D_ST3_DESCEND
    t10 = t9 + D_ST3_GRASP
    t11 = t10 + D_ST3_PULL
    t12 = t11 + D_ST3_LIFT
    t13 = t12 + D_ST4_HOME
    t14 = t13 + D_ST4_APPROACH
    t15 = t14 + D_ST4_INSERT
    t16 = t15 + D_ST4_ENGAGE
    t17 = t16 + D_ST4_LIFT
    t18 = t17 + D_ST4_RELEASE
    t19 = t18 + D_ST4_RETREAT

    log("--------------------------------------------------------")
    log("ST1  Press Button : START  (held pin, gripper closed)")
    log("ST1  -> APPROACH : moving the held pin above the blue button")

    last_phase = None
    max_button_sink = 0.0
    last_target_tcp = button_hover_tcp
    probe_grabbed = False
    probe_released = False
    last_phase_shot = None
    step = 0

    # ST4 tool-assisted state.
    door_initial_angle = door.door_angle_deg() if door is not None else 0.0
    st4_engaged = False           # temporary fixed-joint attachment created?
    st4_engage_logged = False
    st4_hand_pose0 = None         # panda_hand world position captured at attachment
    st4_min_engage_dist = float("inf")
    st4_preengage_violation = False
    st4_lift_theta = 0.0          # current commanded hand rotation about the hinge (deg)
    st4_lift_orient = None        # orientation for the current lift step
    st4_result = None             # "SUCCESS" / "FAILED" / "SKIPPED"

    # Per-stage outcomes (also written to metadata.json) and screenshot hook.
    task_results = {}

    def milestone(name):
        if capture is not None:
            capture.milestone(name)

    run_status = "failed"
    try:
        while simulation_app.is_running():
            if step < t1:
                phase = "ST1_APPROACH"
                target_tcp = button_hover_tcp
            elif step < t2:
                phase = "ST1_PRESS"
                target_tcp = button_press_tcp
            elif step < t3:
                phase = "ST1_RELEASE"
                target_tcp = button_hover_tcp
            elif step < t4:
                phase = "ST2_TRANSIT"
                u = (step - t3) / max(1, D_ST2_TRANSIT)
                target_tcp = lerp(button_hover_tcp, slider_start_hover_tcp, u)
            elif step < t5:
                phase = "ST2_DESCEND"
                u = (step - t4) / max(1, D_ST2_DESCEND)
                target_tcp = lerp(slider_start_hover_tcp, slider_start_touch_tcp, u)
            elif step < t6:
                phase = "ST2_DRAG"
                u = (step - t5) / max(1, D_ST2_DRAG)
                slider.set_progress(u)
                target_tcp = lerp(slider_start_touch_tcp, slider_end_touch_tcp, u)
            elif step < t7:
                phase = "ST2_RELEASE"
                slider.set_progress(1.0)
                u = (step - t6) / max(1, D_ST2_RELEASE)
                target_tcp = lerp(slider_end_touch_tcp, slider_end_hover_tcp, u)
            elif step < t8:
                phase = "ST3_TRANSIT"
                u = (step - t7) / max(1, D_ST3_TRANSIT)
                b = probe_grasp_hover if probe_grasp_hover is not None else slider_end_hover_tcp
                target_tcp = lerp(slider_end_hover_tcp, b, u)
            elif step < t9:
                phase = "ST3_DESCEND"
                u = (step - t8) / max(1, D_ST3_DESCEND)
                if probe_grasp_w is not None:
                    target_tcp = lerp(probe_grasp_hover, probe_grasp_w, u)
                else:
                    target_tcp = last_target_tcp
            elif step < t10:
                phase = "ST3_GRASP"
                target_tcp = probe_grasp_w if probe_grasp_w is not None else last_target_tcp
            elif step < t11:
                phase = "ST3_PULL_RELEASE"
                u = (step - t10) / max(1, D_ST3_PULL)
                if probe_pull_w is not None:
                    target_tcp = lerp(probe_grasp_w, probe_pull_w, u)
                else:
                    target_tcp = last_target_tcp
            elif step < t12:
                phase = "ST3_LIFT"
                u = (step - t11) / max(1, D_ST3_LIFT)
                if probe_grasp_lift is not None:
                    target_tcp = lerp(probe_pull_w, probe_grasp_lift, u)
                else:
                    target_tcp = last_target_tcp
            elif step < t13:
                phase = "ST4_HOME"
                # Drive the arm back to its home joint config (handled in the
                # control section); target_tcp is unused this phase.
                target_tcp = last_target_tcp
            elif step < t14:
                phase = "ST4_APPROACH"
                # Reconfigure at the canonical pose, then hover above the feature.
                u = (step - t13) / max(1, D_ST4_APPROACH)
                if engage_hover_tcp is not None:
                    if u < 0.5:
                        target_tcp = ST4_CANON_TCP
                    else:
                        target_tcp = lerp(ST4_CANON_TCP, engage_hover_tcp, (u - 0.5) / 0.5)
                else:
                    target_tcp = last_target_tcp
            elif step < t15:
                phase = "ST4_INSERT"
                # Lower the probe tip onto the cover's free edge.
                u = (step - t14) / max(1, D_ST4_INSERT)
                if engage_tcp is not None:
                    target_tcp = lerp(engage_hover_tcp, engage_tcp, u)
                else:
                    target_tcp = last_target_tcp
            elif step < t16:
                phase = "ST4_ENGAGE"
                # Hold the tip on the feature; the control section attaches on
                # real proximity.
                target_tcp = engage_tcp if engage_tcp is not None else last_target_tcp
            elif step < t17:
                phase = "ST4_LIFT"
                # Only lift if attached: rotate the arm rigidly about the hinge so
                # the attached cover follows.  The hinge is never commanded.
                if door is not None and st4_engaged and st4_hand_pose0 is not None:
                    u = float(np.clip((step - t16) / max(1, D_ST4_LIFT), 0.0, 1.0))
                    st4_lift_theta = u * DOOR_OPEN_DEG
                    th = math.radians(st4_lift_theta)
                    hand_pos = rotate_about_axis(
                        st4_hand_pose0, door.hinge_world, door.axis_unit, th)
                    st4_lift_orient = quat_mul(quat_about_axis(door.axis_unit, th), down_q)
                    target_tcp = hand_pos - np.array([0.0, 0.0, TCP_BELOW_HAND])
                else:
                    target_tcp = last_target_tcp   # not attached -> hold (FAILED)
            elif step < t18:
                phase = "ST4_RELEASE"
                # Remove the attachment (handled in control section); hold the pose.
                if door is not None and st4_hand_pose0 is not None:
                    th = math.radians(st4_lift_theta)
                    hand_pos = rotate_about_axis(
                        st4_hand_pose0, door.hinge_world, door.axis_unit, th)
                    st4_lift_orient = quat_mul(quat_about_axis(door.axis_unit, th), down_q)
                    target_tcp = hand_pos - np.array([0.0, 0.0, TCP_BELOW_HAND])
                else:
                    target_tcp = last_target_tcp
            elif step < t19:
                phase = "ST4_RETREAT"
                # Lift the probe clear while gravity settles the (now open) cover.
                u = (step - t18) / max(1, D_ST4_RETREAT)
                if door is not None and st4_hand_pose0 is not None:
                    th = math.radians(st4_lift_theta)
                    a = rotate_about_axis(st4_hand_pose0, door.hinge_world, door.axis_unit, th)
                    target_tcp = lerp(a, a + np.array([0.0, 0.0, 0.16]),
                                      u) - np.array([0.0, 0.0, TCP_BELOW_HAND])
                    st4_lift_orient = quat_mul(quat_about_axis(door.axis_unit, th), down_q)
                else:
                    target_tcp = last_target_tcp
            else:
                phase = "DONE"
                slider.set_progress(1.0)
                target_tcp = last_target_tcp

            state["step"] = step
            state["phase"] = phase

            if phase != last_phase:
                if phase == "ST1_PRESS":
                    diag_button("after-ST1-approach")
                    log("ST1  -> PRESS : lowering the held pin onto the blue button")
                elif phase == "ST1_RELEASE":
                    diag_button("end-of-ST1-press")
                    if measure_button:
                        ok = max_button_sink >= BUTTON_SUCCESS_SINK_M
                        log(
                            f"ST1  RESULT: {'SUCCESS' if ok else 'FAIL'} "
                            f"(max depression {max_button_sink * 1000:.1f} mm / "
                            f"{BUTTON_SUCCESS_SINK_M * 1000:.1f} mm)"
                        )
                    log("ST1  -> RELEASE : retracting from the blue button")
                    if measure_button:
                        task_results["ST1"] = ("SUCCESS" if max_button_sink >= BUTTON_SUCCESS_SINK_M
                                               else "FAIL")
                    else:
                        task_results["ST1"] = "UNMEASURED"
                    milestone("st1_complete")
                elif phase == "ST2_TRANSIT":
                    log("ST2  Match Slider to Screen : START")
                    log(
                        f"ST2  -> TRANSIT : moving from button to slider '{slider.label}' "
                        f"at {np.round(slider.start_top, 4)}"
                    )
                elif phase == "ST2_DESCEND":
                    log("ST2  -> DESCEND : lowering the pin onto the slider handle")
                elif phase == "ST2_DRAG":
                    log(
                        f"ST2  -> DRAG : moving slider by {np.round(slider.move_vector, 4)} m "
                        "while keeping pin contact"
                    )
                elif phase == "ST2_RELEASE":
                    log("ST2  RESULT: slider moved to target position")
                    log("ST2  -> RELEASE : retracting from slider")
                    task_results["ST2"] = "COMPLETED"
                    milestone("st2_complete")
                elif phase == "ST3_TRANSIT":
                    log("ST3  Acquire Probe : START")
                    for pp in pin_paths:
                        pr2 = stage.GetPrimAtPath(pp)
                        if pr2 and pr2.IsValid():
                            UsdGeom.Imageable(pr2).MakeInvisible()
                    log("ST3  -> TRANSIT : dropped the blunt pin; moving to the probe")
                elif phase == "ST3_DESCEND":
                    log("ST3  -> DESCEND : lowering the open, rotated gripper onto the probe body")
                elif phase == "ST3_GRASP":
                    if probe_tool is not None:
                        log("ST3  -> GRASP : closing the gripper around the probe")
                    else:
                        log("ST3  -> GRASP : (no probe prim found; nothing to grab)")
                elif phase == "ST3_PULL_RELEASE":
                    log(f"ST3  -> PULL : pulling the probe by {np.round(PROBE_PULL_VECTOR, 3)} m to release it")
                elif phase == "ST3_LIFT":
                    log("ST3  RESULT: probe released from holder")
                    log("ST3  -> LIFT : lifting the released probe clear of the board")
                elif phase == "ST4_HOME":
                    log("ST4  Open Door : START (tool-assisted lever with the retrieved probe)")
                    task_results["ST3"] = ("COMPLETED" if probe_grabbed
                                           else ("SKIPPED" if probe_tool is None else "FAIL"))
                    milestone("st3_complete")   # end of ST3 (probe lifted), before the ST4 camera cut
                    # The ST3-retrieved probe stays held and visible -- it is the
                    # lever.  (The ST1/ST2 pressing pin remains dropped from ST3.)
                    log("ST4  -> HOME : returning the arm to its home configuration "
                        "(clears ST1-ST3 null-space drift); probe stays held")
                    # Switch to a close ST4 view that shows the probe, the
                    # engagement point and the cover rotation without hiding the
                    # contact point.
                    st4_cam_api = apply_camera_view(ST4_CAMERA_EYE, ST4_CAMERA_TARGET)
                    if capture is not None:
                        capture.set_view(ST4_CAMERA_EYE, ST4_CAMERA_TARGET)
                    log(f"[ST4] camera -> door close-up (api={st4_cam_api}, "
                        f"eye={ST4_CAMERA_EYE.tolist()}, target={ST4_CAMERA_TARGET.tolist()})")
                    if door is not None:
                        log(f"[ST4] door angle before engagement: {door.door_angle_deg():.2f} deg")
                elif phase == "ST4_APPROACH":
                    log("[ST4] approaching cover with probe")
                    log("ST4  -> APPROACH : reconfigure, then hover the probe tip above the "
                        f"cover free edge at {np.round(engage_tip, 4) if engage_tip is not None else None}")
                elif phase == "ST4_INSERT":
                    log("ST4  -> INSERT : sliding the probe tip under the cover free edge")
                elif phase == "ST4_ENGAGE":
                    log("ST4  -> ENGAGE : holding the probe tip on the edge; attach on proximity")
                elif phase == "ST4_LIFT":
                    if st4_engaged:
                        log("[ST4] lifting cover with probe along hinge arc")
                        log(f"ST4  -> LIFT : rotating the arm about the hinge to {DOOR_OPEN_DEG:.0f} "
                            "deg (past vertical); the attached cover follows physically")
                    else:
                        log("[ST4] probe never reached the engagement threshold; ST4 will FAIL")
                        log("ST4  -> LIFT : no attachment -> holding (door will NOT be opened)")
                elif phase == "ST4_RELEASE":
                    if door is not None:
                        final_angle = door.door_angle_deg()
                        ok = (st4_engaged and not st4_preengage_violation
                              and final_angle >= DOOR_OPEN_SUCCESS_DEG)
                        st4_result = "SUCCESS" if ok else "FAILED"
                        if final_angle >= DOOR_OPEN_SUCCESS_DEG:
                            log(f"[ST4] target door angle reached ({final_angle:.1f} deg > 90; "
                                "gravity will hold the cover open)")
                        # Remove the temporary attachment; keep the door hinge.
                        if st4_engaged:
                            door.remove_attachment()
                            log("[ST4] temporary probe-door attachment removed")
                        log(f"ST4  RESULT: {st4_result} "
                            f"(door angle {final_angle:.1f} deg / need {DOOR_OPEN_SUCCESS_DEG:.0f}; "
                            f"engaged={st4_engaged}, preengage_ok={not st4_preengage_violation}, "
                            f"min_engage_dist={st4_min_engage_dist*1000:.1f}mm)")
                    else:
                        st4_result = "SKIPPED"
                        log("ST4  RESULT: SKIPPED (no Door prim)")
                    log("ST4  -> RELEASE : detaching from the cover")
                    task_results["ST4"] = st4_result or "UNKNOWN"
                elif phase == "ST4_RETREAT":
                    log("ST4  -> RETREAT : lifting the probe clear of the open cover")
                    milestone("st4_complete")   # cover released; gravity holds it open
                elif phase == "DONE":
                    if door is not None:
                        log(f"ST1-ST4 DONE. ST4 result={st4_result}, "
                            f"final door angle={door.door_angle_deg():.1f} deg. "
                            "Holding final pose. Inspect collision CSV, then Ctrl-C to exit.")
                    else:
                        log("ST1-ST4 DONE. Holding final pose. Inspect collision CSV, then Ctrl-C to exit.")
                last_phase = phase

            if phase == "ST4_HOME":
                franka.drive_to_home()   # joint-space return; do not command IK
            elif phase in ("ST4_LIFT", "ST4_RELEASE", "ST4_RETREAT") and st4_lift_orient is not None:
                # Rigid hand rotation about the hinge (tilts as the cover opens).
                franka.command_tcp(target_tcp, st4_lift_orient)
            else:
                franka.command_tcp(target_tcp, orientation_for_phase(phase))
            last_target_tcp = target_tcp

            # Phase-dependent gripper command: closed on the pin for ST1/ST2,
            # open while approaching the probe, closed around the probe, then
            # opened/closed around the handle nut in ST4.
            set_gripper_half_opening(franka, gripper_opening_for_phase(phase, door))

            # Attach the probe only after the gripper has had time to close.
            if (phase == "ST3_GRASP" and probe_tool is not None and not probe_grabbed
                    and (step - t9) > D_ST3_GRASP * 0.55):
                probe_tool.grab()
                probe_grabbed = True
                log("ST3  -> GRASP : probe attached after finger closure")

            # Carry the probe with the gripper until it is stowed at ST4 start.
            if probe_tool is not None and not probe_released:
                probe_tool.update()

            world.step(render=RENDER_EACH_STEP)
            RUN_STATE["step"] = step + 1
            RUN_STATE["sim_time"] = (step + 1) * physics_dt
            if capture is not None:
                # Interval screenshots and video frames due at this simulated time.
                capture.on_step(step, RUN_STATE["sim_time"])

            if measure_button and phase == "ST1_PRESS":
                sink = button_rest_z - float(btn_view.get_world_poses()[0][0][2])
                max_button_sink = max(max_button_sink, sink)
                if (step - t1) % 100 == 0:
                    diag_button("ST1-press")

            # ---- ST4 engagement / safety monitoring ----
            if door is not None and phase.startswith("ST4"):
                angle_now = door.door_angle_deg()
                # panda_hand world position and probe tip (the held probe points
                # straight down; its tip sits ~PIN_LEN below panda_hand).
                try:
                    hand_pos_now = np.asarray(hand_view.get_world_poses()[0][0], float) \
                        if hand_view else None
                except Exception:
                    hand_pos_now = None
                probe_tip_now = (hand_pos_now - np.array([0.0, 0.0, PIN_LEN])
                                 if hand_pos_now is not None else None)

                # Proximity engagement: attach only when the probe tip is close.
                if phase in ("ST4_INSERT", "ST4_ENGAGE") and not st4_engaged \
                        and probe_tip_now is not None:
                    dist = float(np.linalg.norm(probe_tip_now - engage_tip))
                    st4_min_engage_dist = min(st4_min_engage_dist, dist)
                    if (step - t14) % 60 == 0 or dist <= ENGAGE_DISTANCE:
                        log(f"[ST4] probe engagement distance: {dist*1000:.1f} mm")
                    if dist <= ENGAGE_DISTANCE:
                        if door.create_attachment():
                            st4_engaged = True
                            st4_hand_pose0 = hand_pos_now.copy()
                            log("[ST4] probe engaged with cover")
                            log("[ST4] temporary probe-door attachment created")
                            log(f"[ST4] attach at door angle {angle_now:.2f} deg, "
                                f"probe_tip={np.round(probe_tip_now,4).tolist()}")

                # Safety: the cover must stay closed until the attachment exists.
                if not st4_engaged and not st4_preengage_violation:
                    if abs(angle_now - door_initial_angle) > DOOR_ANGLE_PREENGAGE_TOL_DEG:
                        st4_preengage_violation = True
                        log(f"[ST4] SAFETY VIOLATION: door moved to {angle_now:.2f} deg "
                            f"before engagement (tol {DOOR_ANGLE_PREENGAGE_TOL_DEG:.1f}). "
                            "This indicates autonomous motion -- ST4 will not be a success.")

                if phase == "ST4_LIFT" and st4_engaged and (step - t16) % 60 == 0:
                    log(f"[ST4] lifting: hand_rot={st4_lift_theta:.1f} deg, "
                        f"door_angle={angle_now:.1f} deg")

            # Optional validation screenshots at key ST4 moments.
            if phase != last_phase_shot and phase in (
                    "ST4_INSERT", "ST4_ENGAGE", "ST4_LIFT", "ST4_RELEASE",
                    "ST4_RETREAT", "DONE"):
                capture_viewport(f"st4_{phase.lower()}")
                last_phase_shot = phase

            step += 1

            if interrupt_requested():
                run_status = "interrupted"
                log("interrupted by user (Ctrl-C); finalising outputs")
                break

            # Deterministic termination, expressed in simulation steps.
            if ARGS.max_steps is not None and step >= ARGS.max_steps:
                log(f"reached --max-steps {ARGS.max_steps}; stopping (phase={phase})")
                break
            if CONFIG["headless"] and phase == "DONE" and step >= t19 + ARGS.done_hold_steps:
                log(f"headless run complete after {step} steps; stopping")
                break

        if run_status != "interrupted":
            run_status = "completed"
    except KeyboardInterrupt:
        # Ctrl-C is the documented way to leave the "holding final pose" state in
        # graphical mode; outputs (CSV, video) are still finalised below.
        run_status = "interrupted"
        log("interrupted by user (Ctrl-C); finalising outputs")
    finally:
        if contact_file is not None:
            contact_file.flush()
            contact_file.close()
            log(f"collision log saved: {CONTACT_CSV}")
        # Keep subscription referenced until shutdown.
        _ = contact_sub
        if METADATA is not None:
            for key, value in task_results.items():
                METADATA.set_result(key, value)
            METADATA.set_result("final_phase", state["phase"])
            if door is not None:
                METADATA.set_result("final_door_angle_deg", round(door.door_angle_deg(), 2))
            METADATA.set_output("contacts_csv", OUTPUT.relative(CONTACT_CSV))

    # Finalise capture after the simulation block so an encoding failure is
    # reported as an OUTPUT failure (exit code 3), distinct from a sim failure.
    if capture is not None:
        summary = capture.finish()
        RUN_STATE["capture"] = None
        if METADATA is not None:
            METADATA.set_output("images", summary["images"])
            METADATA.set_output("video", summary["video"])
    return run_status


def _abort_capture():
    """Discard a partial video / release render products on the error path."""
    cap = RUN_STATE.get("capture")
    if cap is not None:
        try:
            cap.abort()
        except Exception as exc:
            log(f"(capture abort failed: {exc})")
        RUN_STATE["capture"] = None


if __name__ == "__main__":
    # Lifecycle: run main(), record the outcome in metadata.json, close the
    # console tee, then close Kit.  With Kit's fast shutdown the process ends
    # inside close(); the exit code is passed through so a failed run is still
    # visible to callers (python.sh reports 0 on success, 1 otherwise).
    import traceback as _traceback

    exit_code = EXIT_OK
    status = "failed"
    try:
        status = main()
        if status == "interrupted":
            exit_code = EXIT_INTERRUPTED
    except KeyboardInterrupt:
        print("[task] interrupted by user (Ctrl-C); shutting down cleanly", flush=True)
        status, exit_code = "interrupted", EXIT_INTERRUPTED
        _abort_capture()
    except CaptureError as exc:
        print(f"[task] OUTPUT FAILURE: {exc}", flush=True)
        status, exit_code = "output_failed", EXIT_OUTPUT_FAILED
        if METADATA is not None:
            METADATA.add_error(str(exc))
        _abort_capture()
    except Exception:
        print("[task] FATAL: unhandled exception during application lifecycle:",
              flush=True)
        _traceback.print_exc()
        status, exit_code = "failed", EXIT_ERROR
        if METADATA is not None:
            METADATA.add_error(_traceback.format_exc())
        _abort_capture()
    finally:
        if METADATA is not None:
            METADATA.finish(status, exit_code, steps=RUN_STATE["step"],
                            sim_time=RUN_STATE["sim_time"])
            print(f"[task] metadata written: {OUTPUT.metadata_json}", flush=True)
        print(f"[task] status={status} exit_code={exit_code} steps={RUN_STATE['step']}",
              flush=True)
        if CONSOLE_TEE is not None:
            CONSOLE_TEE.close()
        if simulation_app.is_running():
            simulation_app.close(exit_code=exit_code)
    sys.exit(exit_code)
