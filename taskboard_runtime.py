#!/usr/bin/env python3
"""Shared runtime helpers for the NEXT-FORGE task-board demos.

This module is deliberately free of Isaac Sim imports so that it can be used
BEFORE ``SimulationApp`` is created (the ``--headless`` flag must be known at
that point).  It provides:

* the common command-line interface (headless / capture / video options);
* the per-run output directory layout (``logs/``, ``images/``, ``videos/``,
  ``metadata.json``);
* a stdout/stderr tee that mirrors the console into ``logs/simulation.log``;
* a small ``RunMetadata`` writer.

All paths are resolved from command-line arguments or the current user's home
directory -- never from a hard-coded user or the Isaac Sim installation -- so
several students can run the demos concurrently on one machine.
"""
import argparse
import getpass
import json
import os
import socket
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent

# Process exit codes (documented in README).
EXIT_OK = 0
EXIT_ERROR = 1          # unhandled exception / simulation failure
EXIT_OUTPUT_FAILED = 3  # simulation ran, but image/video output failed
EXIT_INTERRUPTED = 130  # Ctrl-C / SIGINT


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def parse_vec3(text):
    """Parse ``"x,y,z"`` into a list of three floats (argparse type)."""
    try:
        parts = [float(x) for x in str(text).replace(" ", "").split(",")]
    except ValueError:
        parts = []
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"expected 'x,y,z', got {text!r}")
    return parts


def add_common_arguments(parser, default_video_fps=30):
    """Add the headless / output / capture / video options to ``parser``."""
    g = parser.add_argument_group("execution")
    g.add_argument("--headless", action="store_true",
                   help="run without a window or viewport (no X11/VNC needed); "
                        "rendering is only performed when images or video are requested")
    g.add_argument("--max-steps", type=int, default=None, metavar="N",
                   help="stop after N simulation steps (default: run the full demo; "
                        "in graphical mode the final pose is held until Ctrl-C)")
    g.add_argument("--output-dir", type=str, default=None, metavar="DIR",
                   help="directory for logs/, images/, videos/ and metadata.json "
                        "(default: ~/sim_output/<demo>_<timestamp> whenever --headless "
                        "or any capture option is used; otherwise legacy behaviour: "
                        "CSV files next to the current directory / TASKBOARD_LOG_DIR)")
    g.add_argument("--renderer", type=str, default=None,
                   choices=["RealTimePathTracing", "RaytracedLighting", "PathTracing"],
                   help="RTX renderer passed to SimulationApp (default: Isaac Sim default)")

    c = parser.add_argument_group("camera")
    c.add_argument("--camera-eye", type=parse_vec3, default=None, metavar="X,Y,Z",
                   help="absolute camera eye position (overrides TASKBOARD_CAMERA_EYE)")
    c.add_argument("--camera-target", type=parse_vec3, default=None, metavar="X,Y,Z",
                   help="camera look-at target (overrides TASKBOARD_CAMERA_TARGET)")
    c.add_argument("--capture-fixed-camera", action="store_true",
                   help="keep the startup framing for all captures instead of following "
                        "the viewport camera changes (e.g. the ST4 close-up)")

    i = parser.add_argument_group("image capture")
    i.add_argument("--capture-images", action="store_true",
                   help="save PNG screenshots (initial/final state, stage milestones, and "
                        "optionally every --capture-interval steps) using offscreen RTX rendering")
    i.add_argument("--image-width", type=int, default=1280)
    i.add_argument("--image-height", type=int, default=720)
    i.add_argument("--capture-interval", type=int, default=0, metavar="STEPS",
                   help="additionally save images/frame_NNNNNN.png every STEPS simulation "
                        "steps (0 = milestones only)")

    v = parser.add_argument_group("video recording")
    v.add_argument("--record-video", action="store_true",
                   help="record videos/simulation.mp4 (H.264 via FFmpeg) from the offscreen camera")
    v.add_argument("--video-fps", type=float, default=default_video_fps,
                   help="video frame rate; frames are scheduled from SIMULATION time, so the "
                        "physics never depends on this value")
    v.add_argument("--video-width", type=int, default=1280)
    v.add_argument("--video-height", type=int, default=720)
    v.add_argument("--video-codec", type=str, default="libx264",
                   help="FFmpeg video encoder (libx264 default; h264_nvenc uses the GPU encoder)")
    v.add_argument("--video-crf", type=int, default=18,
                   help="libx264 quality (lower = better, 18 is visually lossless)")
    v.add_argument("--rt-subframes", type=int, default=1,
                   help="RTX sub-frames rendered per captured frame (higher = cleaner image, slower)")
    return parser


def parse_common_args(description, add_extra=None, argv=None):
    """Parse the CLI; unknown args are tolerated (Kit may receive its own flags)."""
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_common_arguments(parser)
    if add_extra is not None:
        add_extra(parser)
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        print(f"[runtime] ignoring unrecognised arguments: {unknown}", flush=True)
    validate_common_args(parser, args)
    return args


def validate_common_args(parser, args):
    for name in ("image_width", "image_height", "video_width", "video_height"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.video_fps <= 0:
        parser.error("--video-fps must be positive")
    if args.capture_interval < 0:
        parser.error("--capture-interval must be >= 0")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.rt_subframes <= 0:
        parser.error("--rt-subframes must be positive")
    if args.capture_interval > 0 and not args.capture_images:
        print("[runtime] --capture-interval given without --capture-images; enabling image capture",
              flush=True)
        args.capture_images = True


def wants_capture(args):
    return bool(args.capture_images or args.record_video)


def simulation_app_config(args):
    """Build the ``SimulationApp`` launch config from the parsed arguments."""
    config = {"headless": bool(args.headless)}
    if args.renderer:
        config["renderer"] = args.renderer
    return config


# --------------------------------------------------------------------------- #
# Output directory layout
# --------------------------------------------------------------------------- #
def default_output_dir(run_name):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path.home() / "sim_output" / f"{run_name}_{stamp}"


class RunOutput:
    """Per-run output directory::

        <root>/
          logs/      simulation.log, contacts.csv, events.csv, ffmpeg.log
          images/    initial.png, st1_complete.png, ..., frame_000001.png
          videos/    simulation.mp4
          metadata.json
    """

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.logs = self.root / "logs"
        self.images = self.root / "images"
        self.videos = self.root / "videos"
        for d in (self.root, self.logs, self.images, self.videos):
            d.mkdir(parents=True, exist_ok=True)
        probe = self.root / ".write_test"
        try:
            probe.write_text("ok")
            probe.unlink()
        except OSError as exc:
            raise PermissionError(f"output directory is not writable: {self.root} ({exc})") from exc

    @property
    def simulation_log(self):
        return self.logs / "simulation.log"

    @property
    def contacts_csv(self):
        return self.logs / "contacts.csv"

    @property
    def events_csv(self):
        return self.logs / "events.csv"

    @property
    def ffmpeg_log(self):
        return self.logs / "ffmpeg.log"

    @property
    def video_file(self):
        return self.videos / "simulation.mp4"

    @property
    def metadata_json(self):
        return self.root / "metadata.json"

    def relative(self, path):
        try:
            return str(Path(path).resolve().relative_to(self.root))
        except ValueError:
            return str(path)


def resolve_output(args, run_name):
    """Return a RunOutput when an output directory is implied, else None.

    Legacy (graphical, no capture, no --output-dir) runs keep writing their
    CSV files exactly where they used to.
    """
    if args.output_dir:
        return RunOutput(args.output_dir)
    if args.headless or wants_capture(args):
        return RunOutput(default_output_dir(run_name))
    return None


# --------------------------------------------------------------------------- #
# Ctrl-C handling
# --------------------------------------------------------------------------- #
_INTERRUPT = {"count": 0}


def install_interrupt_handler(log=print):
    """Turn the first Ctrl-C into a flag that the simulation loops poll.

    ``SimulationApp`` installs its own SIGINT handler that shuts Kit down and
    calls ``sys.exit(0)`` immediately, which would skip CSV/video finalisation
    and report success.  Raising ``KeyboardInterrupt`` asynchronously is not
    safe either (the signal may land inside a Kit event callback and wedge the
    app), so the handler only records the request; the demos check
    ``interrupt_requested()`` between simulation steps and finish their outputs.
    A second Ctrl-C falls through to Kit's handler for a forced exit.
    Must be called from the main thread."""
    import signal

    previous = signal.getsignal(signal.SIGINT)
    _INTERRUPT["count"] = 0

    def handler(signum, frame):
        _INTERRUPT["count"] += 1
        if _INTERRUPT["count"] == 1:
            log("[runtime] Ctrl-C received; finishing the current step and finalising outputs "
                "(press again to force quit)")
            return
        if callable(previous):
            previous(signum, frame)
        else:
            raise SystemExit(130)

    signal.signal(signal.SIGINT, handler)
    return previous


def interrupt_requested():
    """True once Ctrl-C has been pressed (see install_interrupt_handler)."""
    return _INTERRUPT["count"] > 0


# --------------------------------------------------------------------------- #
# Console tee
# --------------------------------------------------------------------------- #
class _TeeStream:
    def __init__(self, primary, mirror):
        self._primary = primary
        self._mirror = mirror

    def write(self, data):
        self._primary.write(data)
        if data.endswith("\n"):
            try:
                self._primary.flush()   # keep redirected console output line-buffered
            except Exception:
                pass
        try:
            self._mirror.write(data)
            self._mirror.flush()
        except Exception:
            pass
        return len(data)

    def flush(self):
        self._primary.flush()
        try:
            self._mirror.flush()
        except Exception:
            pass

    def fileno(self):
        return self._primary.fileno()

    def isatty(self):
        return self._primary.isatty()

    def __getattr__(self, name):
        return getattr(self._primary, name)


class ConsoleTee:
    """Mirror Python-level stdout/stderr into ``logs/simulation.log``.

    Kit's own C++ logging keeps going to its usual per-user log file
    (``~/.nvidia-omniverse/logs/Kit/Isaac-Sim/``); this captures everything the
    demo scripts print, which is what students need for post-mortems.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._file = open(self.path, "a", buffering=1)
        self._orig_out = self._orig_err = None
        self._file.write(f"# simulation log started {now_iso()} user={getpass.getuser()} "
                         f"host={socket.gethostname()} pid={os.getpid()}\n")
        self.attach()

    def attach(self):
        """Wrap the CURRENT sys.stdout/sys.stderr.

        Kit replaces both streams with its own ``StreamInterceptor`` while
        ``SimulationApp`` starts, so the demos call ``reattach()`` right after
        creating the app; otherwise everything printed afterwards would bypass
        the log file."""
        if isinstance(sys.stdout, _TeeStream) and isinstance(sys.stderr, _TeeStream):
            return
        self._orig_out, self._orig_err = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(self._orig_out, self._file)
        sys.stderr = _TeeStream(self._orig_err, self._file)

    reattach = attach

    def close(self):
        if self._orig_out is not None and isinstance(sys.stdout, _TeeStream):
            sys.stdout = self._orig_out
        if self._orig_err is not None and isinstance(sys.stderr, _TeeStream):
            sys.stderr = self._orig_err
        try:
            self._file.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def isaac_sim_version():
    """Best-effort Isaac Sim version string (VERSION file next to python.sh)."""
    for root in (os.environ.get("ISAAC_PATH"), os.environ.get("CARB_APP_PATH")):
        if not root:
            continue
        for candidate in (Path(root) / "VERSION", Path(root).parent / "VERSION"):
            try:
                return candidate.read_text().strip()
            except OSError:
                continue
    try:  # Only valid once Kit is up; harmless otherwise.
        import omni.kit.app
        return str(omni.kit.app.get_app().get_build_version())
    except Exception:
        return "unknown"


class RunMetadata:
    """Collects run parameters/results and writes ``metadata.json`` atomically."""

    def __init__(self, output, demo, args, extra_parameters=None):
        self.output = output
        self.data = {
            "demo": demo,
            "status": "running",
            "exit_code": None,
            "isaac_sim_version": isaac_sim_version(),
            "python_version": sys.version.split()[0],
            "user": getpass.getuser(),
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
            "start_time": now_iso(),
            "end_time": None,
            "simulation_steps": 0,
            "simulation_time_s": 0.0,
            "physics_dt": None,
            "command_line": sys.argv,
            "parameters": {
                "headless": bool(args.headless),
                "max_steps": args.max_steps,
                "renderer": args.renderer,
                "camera_eye": args.camera_eye,
                "camera_target": args.camera_target,
                "capture_fixed_camera": bool(args.capture_fixed_camera),
                "board_usd": os.environ.get("TASKBOARD_USD"),
            },
            "capture": {
                "images": bool(args.capture_images),
                "image_width": args.image_width,
                "image_height": args.image_height,
                "capture_interval": args.capture_interval,
                "video": bool(args.record_video),
                "video_fps": args.video_fps,
                "video_width": args.video_width,
                "video_height": args.video_height,
                "video_codec": args.video_codec,
                "rt_subframes": args.rt_subframes,
            },
            "results": {},
            "outputs": {
                "root": str(output.root),
                "simulation_log": output.relative(output.simulation_log),
                "images": [],
                "video": None,
            },
            "errors": [],
        }
        if extra_parameters:
            self.data["parameters"].update(extra_parameters)
        self.write()

    def set(self, key, value):
        self.data[key] = value

    def set_parameter(self, key, value):
        self.data["parameters"][key] = value

    def set_result(self, key, value):
        self.data["results"][key] = value

    def set_output(self, key, value):
        self.data["outputs"][key] = value

    def add_error(self, message):
        self.data["errors"].append(str(message))

    def finish(self, status, exit_code, steps=None, sim_time=None):
        self.data["status"] = status
        self.data["exit_code"] = exit_code
        self.data["end_time"] = now_iso()
        if steps is not None:
            self.data["simulation_steps"] = int(steps)
        if sim_time is not None:
            self.data["simulation_time_s"] = float(sim_time)
        self.write()

    def write(self):
        path = self.output.metadata_json
        fd, tmp = tempfile.mkstemp(prefix=".metadata-", suffix=".json", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(self.data, fh, indent=2, default=_json_default)
                fh.write("\n")
            # mkstemp creates 0600 files; honour the user's umask like a normal file.
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(tmp, 0o666 & ~umask)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


def _json_default(value):
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
    except Exception:
        pass
    if isinstance(value, Path):
        return str(value)
    return str(value)
