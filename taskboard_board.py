#!/usr/bin/env python3
"""Kinematic task-board model shared by the digital-twin front ends.

Import this module only AFTER ``SimulationApp`` has been created (it uses
``pxr``).  It contains everything that turns sensor values into poses of the
board parts, so the keyboard/ROS 2 twin (``taskboard_twin_keyboard.py``) and
the web interface (``taskboard_web_server.py``) render exactly the same board.

A digital twin reflects external truth, so the parts are posed directly (no
physics) from the incoming sensor state -- deterministic and never explodes.
"""
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux

REPO_DIR = Path(__file__).resolve().parent
SENSORS = ("red_button", "blue_button", "slider", "door")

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

# Startup camera framing (board only -- no robot in the twin demos).
CAMERA_EYE_OFFSET = np.array([-0.28, -0.40, 0.34])   # relative to the board centre
CAMERA_TARGET = np.array([0.45, 0.0, 0.09])


def default_camera():
    """(eye, target) of the default board framing."""
    return BOARD_POS + CAMERA_EYE_OFFSET, CAMERA_TARGET.copy()


def resolve_board_usd(log=print):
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
    log(f"[board] board USD ({source}): {path}")
    return str(path)


def find_child(root, name):
    for prim in Usd.PrimRange(root):
        if prim.GetName() == name:
            return prim
    return None


def bbox_range(prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    return cache.ComputeWorldBound(prim).ComputeAlignedRange()


def normalise_sensor_value(sensor, value):
    """Coerce an incoming sensor value: buttons -> 0/1, slider/door -> [0, 1]."""
    if sensor not in SENSORS:
        raise ValueError(f"unknown sensor {sensor!r}; expected one of {SENSORS}")
    if sensor in ("red_button", "blue_button"):
        if isinstance(value, str):
            return 1 if value.strip().lower() in ("1", "true", "pressed", "on") else 0
        return 1 if value else 0
    return float(np.clip(float(value), 0.0, 1.0))


# --------------------------------------------------------------------------- #
# Kinematic part: mirror one board part by overwriting one transform op/frame.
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
# The whole board
# --------------------------------------------------------------------------- #
class TaskBoardModel:
    """Loads the task board into ``stage`` and poses its parts from sensor values.

    ``state`` holds what the (physical) board reports (``*_target``) and the
    smoothed value that is rendered (``*_actual``).  Buttons are momentary so
    they snap.  Call :meth:`update` once per simulation step.
    Create the model BEFORE ``world.reset()`` so the rest poses are captured
    from the authored asset.
    """

    def __init__(self, stage, log=print, lights=True):
        self.stage = stage
        self.log = log
        if lights:
            UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(1000.0)
            UsdLux.DistantLight.Define(stage, "/World/KeyLight").CreateIntensityAttr(300.0)

        from isaacsim.core.utils.stage import add_reference_to_stage

        wrapper = UsdGeom.Xform.Define(stage, BOARD_PRIM)
        UsdGeom.Xformable(wrapper.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*BOARD_POS.tolist()))
        add_reference_to_stage(usd_path=resolve_board_usd(log), prim_path=BOARD_GEOM)
        root = stage.GetPrimAtPath(BOARD_GEOM)

        def need(name):
            p = find_child(root, name)
            if not (p and p.IsValid()):
                raise RuntimeError(f"part '{name}' not found under {BOARD_GEOM}")
            return p

        self.red = KinematicPart(need(RED_BUTTON_NAME), "red_button")
        self.blue = KinematicPart(need(BLUE_BUTTON_NAME), "blue_button")
        self.slider = KinematicPart(need(SLIDER_NAME), "slider")
        door_prim = need(DOOR_NAME)
        self.door = KinematicPart(door_prim, "door")

        # Door hinge: board X axis at the door's -Y edge (the door swings up).
        dr = bbox_range(door_prim)
        dmn, dmx = dr.GetMin(), dr.GetMax()
        self.hinge_world = np.array([(dmn[0] + dmx[0]) / 2.0, dmn[1], (dmn[2] + dmx[2]) / 2.0])
        log(f"[board] door hinge at world {np.round(self.hinge_world, 4)}")

        self.state = {
            "red_button": 0, "blue_button": 0,
            "slider_target": 0.5, "slider_actual": 0.5,   # 0..1, 0.5 = centred
            "door_target": 0.0, "door_actual": 0.0,        # 0 closed .. 1 open
        }
        self.pose()

    # -- sensor ingestion --------------------------------------------------- #
    def set_sensor(self, sensor, value):
        """Store a reported sensor value.  Returns (normalised value, changed)."""
        value = normalise_sensor_value(sensor, value)
        if sensor in ("red_button", "blue_button"):
            changed = self.state[sensor] != value
            self.state[sensor] = value
        else:
            key = f"{sensor}_target"
            changed = abs(self.state[key] - value) > 1e-9
            self.state[key] = value
        return value, changed

    def reset(self):
        self.state["red_button"] = 0
        self.state["blue_button"] = 0
        self.state["slider_target"] = 0.5
        self.state["door_target"] = 0.0

    # -- per-step update ---------------------------------------------------- #
    def update(self):
        """Smooth the slowly-moving sensors toward their reported value and pose
        every part.  Returns True when a part is still moving."""
        moving = False
        for key, ramp in (("slider", SLIDER_RAMP), ("door", DOOR_RAMP)):
            a, t = self.state[f"{key}_actual"], self.state[f"{key}_target"]
            if a != t:
                moving = True
            self.state[f"{key}_actual"] = a + float(np.clip(t - a, -ramp, ramp))
        self.pose()
        return moving

    def pose(self):
        s = self.state
        self.red.translate((0.0, 0.0, -PRESS_DEPTH * s["red_button"]))
        self.blue.translate((0.0, 0.0, -PRESS_DEPTH * s["blue_button"]))
        self.slider.translate((0.0, (s["slider_actual"] - 0.5) * SLIDER_TRAVEL, 0.0))
        self.door.rotate_about(self.hinge_world, (1.0, 0.0, 0.0),
                               s["door_actual"] * DOOR_OPEN_DEG)

    def snapshot(self):
        s = self.state
        return {
            "red_button": int(s["red_button"]),
            "blue_button": int(s["blue_button"]),
            "slider": round(float(s["slider_actual"]), 3),
            "slider_target": round(float(s["slider_target"]), 3),
            "door": round(float(s["door_actual"]), 3),
            "door_target": round(float(s["door_target"]), 3),
        }
