#!/usr/bin/env python3
"""Offscreen image / video capture for the task-board demos (Isaac Sim 6.0.1).

Import this module only AFTER ``SimulationApp`` has been created: it uses the
Kit extensions ``omni.replicator.core`` (render products + RGB annotator) and
``isaacsim.core.rendering_manager`` (camera look-at helper).

Design
------
* A dedicated ``UsdGeom.Camera`` (``/World/CaptureCamera``) is framed with the
  same eye/target convention as the viewport (``TASKBOARD_CAMERA_EYE`` /
  ``TASKBOARD_CAMERA_TARGET`` or ``--camera-eye`` / ``--camera-target``).
* One Replicator render product is created per distinct resolution (images and
  video share a single product when their sizes match), so no unnecessary RTX
  rendering contexts are allocated.
* Frames are produced on demand with ``rep.orchestrator.step(delta_time=0.0)``:
  the renderer draws the current state WITHOUT advancing the timeline, so
  physics stepping is fully decoupled from capture scheduling.  When neither
  images nor video are requested nothing is rendered at all in headless mode.
* Video frames are streamed to an FFmpeg subprocess (``rawvideo`` on stdin) and
  encoded to H.264 ``yuv420p`` MP4.  Frames are scheduled from SIMULATION time
  (``step * physics_dt``), so the MP4 duration equals simulated time
  regardless of wall-clock speed, and the physics never depends on ``--video-fps``.
* The MP4 is written to ``simulation.mp4.part`` and only renamed to
  ``simulation.mp4`` after FFmpeg exits successfully with at least one frame;
  failures raise ``CaptureError`` and leave no corrupt file behind.
"""
import json
import math
import os
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np


class CaptureError(RuntimeError):
    """Raised when offscreen rendering or video encoding fails."""


# --------------------------------------------------------------------------- #
# PNG output
# --------------------------------------------------------------------------- #
def write_png(path, rgb):
    """Write an (H, W, 3) uint8 array as PNG.  Uses PIL when available (bundled
    with Isaac Sim); falls back to a dependency-free zlib encoder."""
    rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image
        Image.fromarray(rgb, mode="RGB").save(str(path), format="PNG")
        return
    except ImportError:
        pass
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(png)
    os.replace(tmp, path)


def image_is_blank(rgb, min_std=0.5):
    """True when the frame is uniform (uninitialised / not yet rendered)."""
    if rgb is None or rgb.size == 0:
        return True
    return float(np.asarray(rgb[..., :3], dtype=np.float32).std()) < min_std


# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #
def _look_at_matrix(eye, target, up=(0.0, 0.0, 1.0)):
    """Row-vector (USD) camera matrix looking from ``eye`` to ``target``."""
    from pxr import Gf

    eye = np.asarray(eye, dtype=float)
    fwd = np.asarray(target, dtype=float) - eye
    fwd /= max(np.linalg.norm(fwd), 1e-9)
    up = np.asarray(up, dtype=float)
    if abs(float(np.dot(fwd, up / max(np.linalg.norm(up), 1e-9)))) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    right /= max(np.linalg.norm(right), 1e-9)
    cam_up = np.cross(right, fwd)
    m = Gf.Matrix4d(1.0)
    # USD cameras look down their local -Z with +Y up.
    m.SetRow(0, Gf.Vec4d(right[0], right[1], right[2], 0.0))
    m.SetRow(1, Gf.Vec4d(cam_up[0], cam_up[1], cam_up[2], 0.0))
    m.SetRow(2, Gf.Vec4d(-fwd[0], -fwd[1], -fwd[2], 0.0))
    m.SetRow(3, Gf.Vec4d(eye[0], eye[1], eye[2], 1.0))
    return m


class OffscreenCamera:
    """A USD camera prim used purely for offscreen capture.

    The intrinsics match Kit's default perspective viewport camera so that the
    ``TASKBOARD_CAMERA_EYE`` / ``TASKBOARD_CAMERA_TARGET`` framing produces the
    same picture a student sees in the GUI.
    """

    def __init__(self, stage, path="/World/CaptureCamera", focal_length=18.147562,
                 horizontal_aperture=20.955, clipping=(0.01, 100.0)):
        from pxr import UsdGeom

        self.stage = stage
        self.path = path
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateFocalLengthAttr(float(focal_length))
        cam.CreateHorizontalApertureAttr(float(horizontal_aperture))
        cam.CreateClippingRangeAttr((float(clipping[0]), float(clipping[1])))
        self.prim = cam.GetPrim()
        self.eye = None
        self.target = None

    def set_view(self, eye, target):
        """Aim the camera (Isaac Sim 6 ViewportManager API, manual fallback)."""
        self.eye = [float(v) for v in eye]
        self.target = [float(v) for v in target]
        try:
            from isaacsim.core.rendering_manager import ViewportManager

            ViewportManager.set_camera_view(self.prim, eye=self.eye, target=self.target)
            return "ViewportManager"
        except Exception:
            from pxr import UsdGeom

            xf = UsdGeom.Xformable(self.prim)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(_look_at_matrix(self.eye, self.target))
            return "look_at_matrix"


# --------------------------------------------------------------------------- #
# Render product + annotator
# --------------------------------------------------------------------------- #
class RenderTarget:
    """One Replicator render product with an RGB annotator at a fixed size."""

    def __init__(self, camera_path, width, height, name="TaskBoardCapture"):
        import omni.replicator.core as rep

        self.width, self.height = int(width), int(height)
        rep.orchestrator.set_capture_on_play(False)
        self.product = rep.create.render_product(
            camera_path, (self.width, self.height), name=f"{name}_{self.width}x{self.height}")
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach(self.product)

    def read(self):
        """Return the most recently rendered frame as (H, W, 3) uint8, or None."""
        data = self.annotator.get_data()
        if data is None:
            return None
        arr = np.asarray(data)
        if arr.ndim != 3 or arr.shape[0] != self.height or arr.shape[1] != self.width:
            return None
        return np.ascontiguousarray(arr[..., :3], dtype=np.uint8)

    def close(self):
        try:
            self.annotator.detach()
        except Exception:
            pass
        try:
            self.product.destroy()
        except Exception:
            pass


def render_now(rt_subframes=1):
    """Render the current scene state into all render products WITHOUT advancing
    simulation time (``delta_time=0.0`` keeps physics untouched)."""
    import omni.replicator.core as rep

    rep.orchestrator.step(rt_subframes=int(max(1, rt_subframes)), delta_time=0.0,
                          pause_timeline=False)


# --------------------------------------------------------------------------- #
# FFmpeg video
# --------------------------------------------------------------------------- #
def ffprobe_info(path):
    """Return {codec, width, height, fps, nb_frames, duration} via ffprobe (or None)."""
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
             "-show_entries", "format=duration,size", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60, check=True).stdout
        info = json.loads(out)
        stream = (info.get("streams") or [{}])[0]
        fmt = info.get("format") or {}

        def ratio(text):
            try:
                n, d = text.split("/")
                return float(n) / float(d) if float(d) else None
            except Exception:
                return None

        return {
            "codec": stream.get("codec_name"),
            "width": stream.get("width"),
            "height": stream.get("height"),
            "fps": ratio(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or ""),
            "nb_frames": int(stream["nb_frames"]) if stream.get("nb_frames") else None,
            "duration_s": float(fmt.get("duration") or stream.get("duration") or 0.0),
            "size_bytes": int(fmt.get("size") or 0),
        }
    except Exception:
        return None


class VideoRecorder:
    """Stream RGB frames to FFmpeg and finalise an H.264 MP4.

    Frames are written to FFmpeg's stdin as they are produced, so memory use is
    bounded by the OS pipe buffer -- frames are never accumulated in RAM.
    """

    def __init__(self, path, width, height, fps, codec="libx264", crf=18, log_path=None):
        self.path = Path(path)
        self.part = self.path.with_name(self.path.name + ".part")
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self.codec = codec
        self.frames = 0
        self.closed = False
        self.log_path = Path(log_path) if log_path else None
        exe = shutil.which("ffmpeg")
        if not exe:
            raise CaptureError(
                "FFmpeg is required for --record-video but was not found on PATH. "
                "Install it with 'sudo apt install ffmpeg' (ask the administrator) or add "
                "a static ffmpeg binary to your PATH.")
        if self.width % 2 or self.height % 2:
            raise CaptureError(
                f"H.264 yuv420p needs even dimensions; got {self.width}x{self.height}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for stale in (self.part,):
            if stale.exists():
                stale.unlink()
        cmd = [exe, "-y", "-hide_banner", "-nostdin", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{self.width}x{self.height}", "-framerate", f"{self.fps:g}",
               "-i", "pipe:0", "-an", "-c:v", codec]
        if codec in ("libx264", "libx264rgb"):
            cmd += ["-preset", "medium", "-crf", str(int(crf))]
        elif codec.endswith("_nvenc"):
            cmd += ["-preset", "p4", "-rc", "vbr", "-cq", str(int(crf))]
        # The temporary ".part" name hides the container type, so name it explicitly.
        cmd += ["-pix_fmt", "yuv420p", "-r", f"{self.fps:g}", "-movflags", "+faststart",
                "-f", "mp4", str(self.part)]
        self.command = cmd
        self._log = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        if self.log_path:
            self._log.write((" ".join(cmd) + "\n").encode())
            self._log.flush()
        # Run FFmpeg with Isaac Sim's LD_PRELOAD (libcarb) removed: the system
        # binary must not pick up Kit's preloaded runtime.
        env = dict(os.environ)
        env.pop("LD_PRELOAD", None)
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=self._log,
                                         stderr=subprocess.STDOUT, env=env)
        except OSError as exc:
            raise CaptureError(f"could not start ffmpeg: {exc}") from exc

    def write(self, rgb, repeat=1):
        if self.closed:
            raise CaptureError("video recorder already closed")
        if rgb.shape[0] != self.height or rgb.shape[1] != self.width or rgb.shape[2] < 3:
            raise CaptureError(
                f"frame size {rgb.shape[1]}x{rgb.shape[0]} does not match video "
                f"{self.width}x{self.height}")
        payload = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8).tobytes()
        rc = self.proc.poll()
        if rc is not None:
            self._fail(f"ffmpeg exited early with code {rc}: {self._log_tail()}")
        try:
            for _ in range(int(max(1, repeat))):
                self.proc.stdin.write(payload)
                self.frames += 1
        except (BrokenPipeError, OSError) as exc:
            self._fail(f"ffmpeg stopped accepting frames ({exc}): {self._log_tail()}")

    def _log_hint(self):
        return str(self.log_path) if self.log_path else "ffmpeg stderr"

    def _log_tail(self, lines=4):
        """Last few FFmpeg log lines plus the log path (for error messages)."""
        if not self.log_path:
            return "(ffmpeg output not captured)"
        try:
            self._log.flush()
            tail = self.log_path.read_text(errors="replace").strip().splitlines()[-lines:]
            return " | ".join(tail) + f" [see {self.log_path}]"
        except Exception:
            return f"see {self.log_path}"

    def _fail(self, message):
        self.abort()
        raise CaptureError(message)

    def abort(self):
        """Kill FFmpeg and remove the partial file (used on errors)."""
        if self.closed:
            return
        self.closed = True
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.kill()
            self.proc.wait(timeout=10)
        except Exception:
            pass
        self._close_log()
        if self.part.exists():
            try:
                self.part.unlink()
            except OSError:
                pass

    def _close_log(self):
        if self.log_path and self._log not in (None, subprocess.DEVNULL):
            try:
                self._log.close()
            except Exception:
                pass

    def close(self):
        """Finish encoding; returns ffprobe info.  Raises CaptureError on failure."""
        if self.closed:
            return None
        self.closed = True
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            rc = self.proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self._close_log()
            raise CaptureError("ffmpeg did not finish within 600 s; output discarded")
        self._close_log()
        if self.frames == 0:
            if self.part.exists():
                self.part.unlink()
            raise CaptureError("no video frames were captured; no MP4 written")
        if rc != 0 or not self.part.exists() or self.part.stat().st_size == 0:
            if self.part.exists():
                self.part.unlink()
            raise CaptureError(
                f"ffmpeg exited with code {rc} after {self.frames} frames: {self._log_tail()}")
        os.replace(self.part, self.path)
        info = ffprobe_info(self.path)
        if info is not None and (info.get("nb_frames") in (0, None) and info.get("duration_s", 0) <= 0):
            self.path.unlink(missing_ok=True)
            raise CaptureError(f"ffprobe reports an empty video stream; {self.path} removed")
        return info


# --------------------------------------------------------------------------- #
# Capture manager
# --------------------------------------------------------------------------- #
class CaptureManager:
    """Schedules screenshots and video frames for a demo run.

    Usage (after ``SimulationApp`` and ``World`` exist)::

        capture = CaptureManager(args, output, stage, physics_dt, log=log)
        capture.set_view(eye, target)      # startup framing
        capture.start()                    # allocate render products, open ffmpeg
        capture.milestone("initial")
        for step in ...:
            world.step(render=...)
            capture.on_step(step, sim_time)   # interval PNGs + due video frames
            ...
            capture.milestone("st1_complete")
        summary = capture.finish()         # final.png + MP4 finalisation
    """

    def __init__(self, args, output, stage, physics_dt, log=print):
        self.args = args
        self.output = output
        self.stage = stage
        self.physics_dt = float(physics_dt)
        self.log = log
        self.images_enabled = bool(args.capture_images)
        self.video_enabled = bool(args.record_video)
        self.enabled = self.images_enabled or self.video_enabled
        self.follow_camera = not bool(args.capture_fixed_camera)
        self.rt_subframes = int(max(1, args.rt_subframes))
        self.camera = None
        self.targets = {}
        self.video = None
        self.video_frames = 0
        self.image_files = []
        self.interval_frames = 0
        self.uniform_frames = 0
        self.started = False
        self._view_set = False
        self.image_size = (int(args.image_width), int(args.image_height))
        vw, vh = int(args.video_width), int(args.video_height)
        if self.video_enabled and (vw % 2 or vh % 2):
            vw, vh = vw - (vw % 2), vh - (vh % 2)
            self.log(f"[capture] video size rounded to even dimensions {vw}x{vh} (H.264 yuv420p)")
        self.video_size = (vw, vh)
        self.video_fps = float(args.video_fps)
        if self.enabled:
            self.camera = OffscreenCamera(stage)

    # -- camera ------------------------------------------------------------- #
    def set_view(self, eye, target, force=False):
        """Frame the capture camera.  Subsequent calls are honoured only when the
        capture camera follows the viewport (default); ``force`` overrides."""
        if self.camera is None:
            return None
        if self._view_set and not (self.follow_camera or force):
            return None
        api = self.camera.set_view(eye, target)
        self._view_set = True
        return api

    # -- lifecycle ---------------------------------------------------------- #
    def start(self):
        if not self.enabled or self.started:
            return
        if self.camera is not None and not self._view_set:
            raise CaptureError("capture camera framing was never set (call set_view first)")
        if self.images_enabled:
            self._target(self.image_size)
        if self.video_enabled:
            self._target(self.video_size)
            self.video = VideoRecorder(
                self.output.video_file, self.video_size[0], self.video_size[1], self.video_fps,
                codec=self.args.video_codec, crf=self.args.video_crf,
                log_path=self.output.ffmpeg_log)
            self.log(f"[capture] recording {self.video_size[0]}x{self.video_size[1]} @ "
                     f"{self.video_fps:g} fps ({self.args.video_codec}) -> {self.output.video_file}")
        self.started = True
        self.log(f"[capture] offscreen capture ready: images={self.images_enabled} "
                 f"({self.image_size[0]}x{self.image_size[1]}, interval={self.args.capture_interval}) "
                 f"video={self.video_enabled}; render products={len(self.targets)}; "
                 f"camera eye={self.camera.eye} target={self.camera.target}")

    def _target(self, size):
        key = (int(size[0]), int(size[1]))
        if key not in self.targets:
            self.targets[key] = RenderTarget(self.camera.path, key[0], key[1])
        return self.targets[key]

    def _render(self, sizes, first_frame_subframes=None, strict=False):
        """Render once and return {size: rgb} for the requested sizes.

        * No data from the annotator (the first frames after a render product
          is created may not be ready yet) -> re-render, up to 12 times, then
          raise ``CaptureError``.
        * A uniform frame -> re-render a few times with extra sub-frames.  If it
          stays uniform it IS the rendered scene (typically the camera is
          occluded by geometry, e.g. the Franka arm sweeping through the ST4
          close-up); it is accepted with a warning unless ``strict`` is set
          (used for the very first capture, where a uniform frame means the
          renderer never produced an image).
        """
        subframes = self.rt_subframes if first_frame_subframes is None else first_frame_subframes
        frames = {}
        uniform_retries = 0
        for attempt in range(12):
            render_now(rt_subframes=subframes if attempt == 0 else max(subframes, 4))
            frames = {}
            missing = uniform = False
            for size in sizes:
                rgb = self.targets[size].read()
                if rgb is None:
                    missing = True
                    break
                if image_is_blank(rgb):
                    uniform = True
                frames[size] = rgb
            if missing:
                continue
            if uniform and uniform_retries < 3:
                uniform_retries += 1
                continue
            if uniform:
                if strict:
                    raise CaptureError(
                        "the first captured frame is uniform after retries; the RTX renderer "
                        "did not produce an image (check GPU memory / Vulkan errors in the log)")
                self.uniform_frames += 1
                if self.uniform_frames in (1, 10, 100, 1000):
                    self.log(f"[capture] warning: uniform frame accepted (x{self.uniform_frames}); "
                             "the capture camera is probably occluded by geometry at this moment")
            return frames
        raise CaptureError(
            "offscreen rendering returned no image data after 12 attempts; "
            "check the RTX renderer startup messages in the log (GPU memory, Vulkan).")

    # -- capture ------------------------------------------------------------ #
    def milestone(self, name):
        """Save images/<name>.png (if images are enabled)."""
        if not (self.started and self.images_enabled):
            return None
        rgb = self._render([self.image_size], first_frame_subframes=max(self.rt_subframes, 4),
                           strict=(not self.image_files))[self.image_size]
        path = self.output.images / f"{name}.png"
        write_png(path, rgb)
        self.image_files.append(self.output.relative(path))
        self.log(f"[capture] image saved: {path}")
        return path

    def on_step(self, step, sim_time):
        """Called after every simulation step with the simulated time (s)."""
        if not self.started:
            return
        sizes = []
        want_image = (self.images_enabled and self.args.capture_interval > 0
                      and step > 0 and step % self.args.capture_interval == 0)
        due = 0
        if self.video_enabled:
            due = int(math.floor(sim_time * self.video_fps + 1e-9)) + 1 - self.video_frames
        if want_image:
            sizes.append(self.image_size)
        if due > 0 and self.video_size not in sizes:
            sizes.append(self.video_size)
        if not sizes:
            return
        frames = self._render(sizes)
        if want_image:
            self.interval_frames += 1
            path = self.output.images / f"frame_{self.interval_frames:06d}.png"
            write_png(path, frames[self.image_size])
            self.image_files.append(self.output.relative(path))
        if due > 0:
            # ``due`` > 1 happens when the video fps exceeds the physics rate:
            # the frame is repeated so timestamps stay aligned with sim time.
            self.video.write(frames[self.video_size], repeat=due)
            self.video_frames += due

    def finish(self):
        """Capture the final state and finalise the video.  Returns a summary."""
        summary = {"images": list(self.image_files), "video": None,
                   "uniform_frames": self.uniform_frames}
        if not self.started:
            return summary
        if self.images_enabled:
            self.milestone("final")
            summary["images"] = list(self.image_files)
        if self.video is not None:
            info = self.video.close()
            self.video = None
            summary["video"] = {
                "file": self.output.relative(self.output.video_file),
                "frames_written": self.video_frames,
                "expected_duration_s": self.video_frames / self.video_fps,
                "uniform_frames": self.uniform_frames,
                "ffprobe": info,
            }
            self.log(f"[capture] video finalised: {self.output.video_file} "
                     f"({self.video_frames} frames, {self.video_frames / self.video_fps:.2f} s"
                     f"{'' if info is None else ', ffprobe ' + json.dumps(info)})")
        self.close()
        return summary

    def abort(self):
        """Discard any partial video and release render resources (error path)."""
        if self.video is not None:
            self.video.abort()
            self.video = None
        self.close()

    def close(self):
        for target in self.targets.values():
            target.close()
        self.targets = {}
