#!/usr/bin/env python3
r"""
Task Board WEB INTERFACE -- live camera view + board controls for headless Isaac Sim.

Runs the task-board digital twin headless (no window, no X11) and serves a small
web page that shows the main camera as an MJPEG stream and offers buttons for
the red/blue buttons, the slider, the door, the camera and the simulation
itself.  Everything is rendered offscreen with the same RTX capture pipeline as
``--record-video`` (``taskboard_capture.py``), so it works on a shared GPU
server over SSH.

Start the server:

    /data/isaac-sim/isaac-sim-6.0.1/python.sh taskboard_web_server.py --port 8080

    # or, from the repository:  ./run_headless.sh web --port 8080

Then open  http://localhost:8080/  in a browser.  The server binds to
127.0.0.1 by default; from a laptop forward the port through SSH:

    ssh -L 8080:localhost:8080 student3@gpu-server

or start with ``--host 0.0.0.0`` to expose it on the network.

HTTP API (all JSON; the page uses the same calls)
    GET  /                    web page
    GET  /stream.mjpg         multipart MJPEG stream of the main camera
    GET  /frame.jpg           latest camera frame as a single JPEG
    GET  /api/state           simulation + sensor + camera + stream state
    GET  /api/events?since=N  event log entries after sequence N
    GET  /api/scenarios       scenario files available for replay
    POST /api/sensor          {"sensor": "slider", "value": 0.8}
    POST /api/pulse           {"sensor": "red_button", "steps": 15}   press + auto-release
    POST /api/reset           all sensors to rest
    POST /api/scenario        {"name": "demo"}  (or {"stop": true})   replay scenarios/<name>.json
    POST /api/camera          {"yaw": 15} | {"pitch": -10} | {"zoom": 0.85} | {"preset": "door"}
                              | {"eye": [x,y,z], "target": [x,y,z]}
    POST /api/pause           {"paused": true|false}  (omit to toggle)
    POST /api/snapshot        save images/snapshot_NNN.png in the output directory
    POST /api/shutdown        stop the simulation and exit

ROS 2: when the Isaac ROS 2 bridge loads, web events are also published on
/task_board/{red_button,blue_button,slider,door} and messages received on those
topics move the board (same topics as ``taskboard_twin_keyboard.py``).  Use
``--no-ros`` to disable, and give every user a unique ``ROS_DOMAIN_ID``.

Outputs (``--output-dir``, default ~/sim_output/web_<timestamp>): logs/events.csv,
logs/simulation.log, images/snapshot_*.png, metadata.json and -- with
``--record-video`` / ``--capture-images`` -- the usual video / image capture.
"""
import builtins
import csv
import functools
import io
import json
import math
import os
import queue
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

# --------------------------------------------------------------------------- #
# Command line + output layout (parsed BEFORE SimulationApp; no Isaac imports).
# --------------------------------------------------------------------------- #
from taskboard_runtime import (
    EXIT_ERROR, EXIT_INTERRUPTED, EXIT_OK, EXIT_OUTPUT_FAILED,
    ConsoleTee, RunMetadata, install_interrupt_handler, interrupt_requested,
    parse_common_args, resolve_output, simulation_app_config, wants_capture,
)

REPO_DIR = Path(__file__).resolve().parent
SCENARIO_DIR = REPO_DIR / "scenarios"
SENSORS = ("red_button", "blue_button", "slider", "door")

print = functools.partial(builtins.print, flush=True)  # noqa: A001


def _add_web_arguments(parser):
    g = parser.add_argument_group("web interface")
    g.add_argument("--host", type=str, default="127.0.0.1",
                   help="interface to listen on (0.0.0.0 exposes the page on the network)")
    g.add_argument("--port", type=int, default=8080, help="TCP port of the web server")
    g.add_argument("--stream-fps", type=float, default=15.0,
                   help="camera stream frame rate (frames are rendered only while a "
                        "browser is connected; 1 fps otherwise)")
    g.add_argument("--stream-width", type=int, default=960, help="camera stream width")
    g.add_argument("--stream-height", type=int, default=540, help="camera stream height")
    g.add_argument("--jpeg-quality", type=int, default=80, help="MJPEG quality (1-95)")
    g.add_argument("--no-ros", action="store_true",
                   help="do not load the ROS 2 bridge (web control only)")


ARGS = parse_common_args(
    "Task-board web interface: live camera stream + board controls (headless Isaac Sim).",
    add_extra=_add_web_arguments)
ARGS.headless = True   # this front end IS the window
if not (1 <= ARGS.jpeg_quality <= 95):
    sys.exit("taskboard_web_server.py: --jpeg-quality must be in 1..95")
if ARGS.stream_fps <= 0 or ARGS.stream_width <= 0 or ARGS.stream_height <= 0:
    sys.exit("taskboard_web_server.py: --stream-fps/--stream-width/--stream-height must be positive")
OUTPUT = resolve_output(ARGS, "web")
CONSOLE_TEE = ConsoleTee(OUTPUT.simulation_log)


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


# --------------------------------------------------------------------------- #
# Shared state between the HTTP threads and the simulation (main) thread.
# Kit/USD are NOT thread-safe: HTTP handlers only enqueue commands and read
# plain Python snapshots; the simulation thread applies everything.
# --------------------------------------------------------------------------- #
class FrameHub:
    """Latest JPEG frame + a condition variable for the MJPEG streams."""

    def __init__(self):
        self._cond = threading.Condition()
        self.jpeg = None
        self.rgb = None
        self.seq = 0
        self.clients = 0
        self.closed = False
        self._stamps = deque(maxlen=60)

    def publish(self, jpeg, rgb):
        with self._cond:
            self.jpeg, self.rgb = jpeg, rgb
            self.seq += 1
            self._stamps.append(time.monotonic())
            self._cond.notify_all()

    def wait_next(self, seen_seq, timeout=1.0):
        """Block until a frame newer than ``seen_seq`` exists; (jpeg, seq) or (None, seen_seq)."""
        with self._cond:
            if self.seq <= seen_seq and not self.closed:
                self._cond.wait(timeout)
            if self.seq > seen_seq and self.jpeg is not None:
                return self.jpeg, self.seq
            return None, seen_seq

    def latest(self):
        with self._cond:
            return self.jpeg, self.rgb

    def fps(self):
        with self._cond:
            if len(self._stamps) < 2:
                return 0.0
            span = self._stamps[-1] - self._stamps[0]
            return (len(self._stamps) - 1) / span if span > 0 else 0.0

    def add_client(self, delta):
        with self._cond:
            self.clients += delta
            self._cond.notify_all()

    def close(self):
        with self._cond:
            self.closed = True
            self._cond.notify_all()


class Bridge:
    """Command queue + read-only snapshots for the web handlers."""

    def __init__(self):
        self.commands = queue.Queue()
        self.frames = FrameHub()
        self._lock = threading.Lock()
        self._state = {"ready": False, "running": True, "message": "Isaac Sim is starting ..."}
        self._events = deque(maxlen=500)
        self._event_seq = 0
        self.stop_requested = False
        self.replies = {}

    def set_state(self, state):
        with self._lock:
            self._state = state

    def state(self):
        with self._lock:
            return dict(self._state)

    def add_event(self, sensor, value, note):
        with self._lock:
            self._event_seq += 1
            self._events.append({"seq": self._event_seq, "time": now_iso(),
                                 "sensor": sensor, "value": value, "note": note})

    def events_since(self, seq):
        with self._lock:
            return [e for e in self._events if e["seq"] > seq], self._event_seq

    def submit(self, command, wait=0.0):
        """Queue a command for the simulation thread; optionally wait for its reply."""
        if wait <= 0:
            self.commands.put((command, None))
            return None
        done = threading.Event()
        box = {}
        self.commands.put((command, (done, box)))
        done.wait(wait)
        return box.get("reply")


BRIDGE = Bridge()


# --------------------------------------------------------------------------- #
# Web page
# --------------------------------------------------------------------------- #
INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Task Board Twin</title>
<style>
  :root { --bg:#111418; --panel:#1b2026; --panel2:#232a32; --text:#e8ecf1; --muted:#8b96a5;
          --accent:#3b82f6; --red:#dc2626; --blue:#2563eb; --green:#16a34a; --amber:#d97706; --border:#2e3741; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }
  header { display:flex; align-items:center; gap:14px; padding:10px 16px; background:var(--panel); border-bottom:1px solid var(--border); }
  header h1 { font-size:16px; margin:0; font-weight:600; }
  header .status { color:var(--muted); font-size:13px; }
  header .dot { display:inline-block; width:9px; height:9px; border-radius:50%; background:var(--amber); margin-right:6px; vertical-align:middle; }
  header .dot.ok { background:var(--green); } header .dot.bad { background:var(--red); }
  main { display:grid; grid-template-columns: minmax(0,1fr) 360px; gap:16px; padding:16px; }
  @media (max-width: 980px) { main { grid-template-columns: 1fr; } }
  .view { background:#000; border:1px solid var(--border); border-radius:8px; overflow:hidden; position:relative; }
  .view img { display:block; width:100%; height:auto; aspect-ratio:16/9; object-fit:contain; background:#000; }
  .view .overlay { position:absolute; left:10px; bottom:8px; font:12px ui-monospace,SFMono-Regular,Menlo,monospace; color:#cfd6df; background:rgba(0,0,0,.55); padding:3px 8px; border-radius:4px; }
  .view .cam { position:absolute; right:10px; bottom:8px; display:flex; gap:4px; flex-wrap:wrap; justify-content:flex-end; }
  .view .cam button { padding:4px 8px; font-size:12px; background:rgba(0,0,0,.6); }
  aside { display:flex; flex-direction:column; gap:12px; }
  section { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:12px 14px; }
  section h2 { margin:0 0 10px; font-size:12px; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); font-weight:600; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:8px; }
  .row:last-child { margin-bottom:0; }
  .row label { min-width:62px; color:var(--muted); }
  .row .val { min-width:46px; text-align:right; font-variant-numeric:tabular-nums; }
  button { cursor:pointer; border:1px solid var(--border); background:var(--panel2); color:var(--text); border-radius:6px; padding:7px 12px; font:inherit; }
  button:hover { border-color:#4b5563; } button:active { transform:translateY(1px); }
  button:disabled { opacity:.45; cursor:default; }
  button.red { background:var(--red); border-color:#b91c1c; font-weight:600; }
  button.blue { background:var(--blue); border-color:#1d4ed8; font-weight:600; }
  button.red.down, button.blue.down { filter:brightness(.7); box-shadow:inset 0 2px 6px rgba(0,0,0,.6); }
  button.primary { background:var(--accent); border-color:#2563eb; }
  button.danger { color:#fca5a5; }
  button.wide { flex:1; }
  input[type=range] { flex:1; min-width:120px; accent-color:var(--accent); }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  td { padding:3px 0; } td:last-child { text-align:right; font-variant-numeric:tabular-nums; color:#cfd6df; }
  .pill { display:inline-block; padding:1px 8px; border-radius:10px; font-size:12px; background:var(--panel2); }
  .pill.on { background:var(--green); color:#fff; }
  #log { font:12px ui-monospace,SFMono-Regular,Menlo,monospace; max-height:180px; overflow:auto; margin:0; padding:0; list-style:none; }
  #log li { padding:2px 0; border-bottom:1px solid #1f262e; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  #log .t { color:var(--muted); } #log .n { color:var(--muted); }
  .hint { color:var(--muted); font-size:12px; }
  kbd { font:11px ui-monospace,monospace; background:var(--panel2); border:1px solid var(--border); border-radius:3px; padding:0 4px; }
</style>
</head>
<body>
<header>
  <h1>Task Board Digital Twin</h1>
  <span class="status"><span class="dot" id="dot"></span><span id="status">connecting ...</span></span>
</header>
<main>
  <div>
    <div class="view">
      <img id="stream" alt="main camera" src="/stream.mjpg">
      <div class="overlay" id="overlay">waiting for the first frame ...</div>
      <div class="cam">
        <button data-cam='{"yaw":-15}' title="orbit left">&#8634;</button>
        <button data-cam='{"yaw":15}' title="orbit right">&#8635;</button>
        <button data-cam='{"pitch":10}' title="higher">&#9650;</button>
        <button data-cam='{"pitch":-10}' title="lower">&#9660;</button>
        <button data-cam='{"zoom":0.85}' title="zoom in">+</button>
        <button data-cam='{"zoom":1.18}' title="zoom out">&minus;</button>
        <button data-cam='{"preset":"default"}'>Default</button>
        <button data-cam='{"preset":"top"}'>Top</button>
        <button data-cam='{"preset":"front"}'>Front</button>
        <button data-cam='{"preset":"buttons"}'>Buttons</button>
        <button data-cam='{"preset":"slider"}'>Slider</button>
        <button data-cam='{"preset":"door"}'>Door</button>
      </div>
    </div>
    <p class="hint">Keyboard (page focused): hold <kbd>1</kbd>/<kbd>2</kbd> red/blue button,
      <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> slider, <kbd>&uarr;</kbd>/<kbd>&darr;</kbd> door open/close,
      <kbd>R</kbd> reset, <kbd>Space</kbd> pause.</p>
  </div>
  <aside>
    <section>
      <h2>Buttons</h2>
      <div class="row">
        <button class="red wide hold" data-sensor="red_button">RED &mdash; hold</button>
        <button data-pulse="red_button">tap</button>
      </div>
      <div class="row">
        <button class="blue wide hold" data-sensor="blue_button">BLUE &mdash; hold</button>
        <button data-pulse="blue_button">tap</button>
      </div>
    </section>
    <section>
      <h2>Slider</h2>
      <div class="row">
        <button data-slider-delta="-0.12">&larr;</button>
        <input type="range" id="slider" min="0" max="100" value="50">
        <button data-slider-delta="0.12">&rarr;</button>
        <span class="val" id="sliderVal">50%</span>
      </div>
      <div class="row">
        <button data-sensor-set="slider:0">Min</button>
        <button data-sensor-set="slider:0.5">Centre</button>
        <button data-sensor-set="slider:1">Max</button>
      </div>
    </section>
    <section>
      <h2>Door</h2>
      <div class="row">
        <button class="wide primary" data-sensor-set="door:1">Open</button>
        <button class="wide" data-sensor-set="door:0">Close</button>
      </div>
      <div class="row">
        <label>angle</label>
        <input type="range" id="door" min="0" max="100" value="0">
        <span class="val" id="doorVal">0%</span>
      </div>
    </section>
    <section>
      <h2>Simulation</h2>
      <div class="row">
        <button id="pause" class="wide">Pause</button>
        <button id="reset" class="wide">Reset board</button>
      </div>
      <div class="row">
        <select id="scenario" style="flex:1;padding:6px;background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:6px"></select>
        <button id="runScenario">Run</button>
        <button id="stopScenario" disabled>Stop</button>
      </div>
      <div class="row">
        <button id="snapshot" class="wide">Save snapshot</button>
        <button id="shutdown" class="danger">Shut down server</button>
      </div>
    </section>
    <section>
      <h2>State</h2>
      <table>
        <tr><td>Red button</td><td><span class="pill" id="sRed">up</span></td></tr>
        <tr><td>Blue button</td><td><span class="pill" id="sBlue">up</span></td></tr>
        <tr><td>Slider (reported / shown)</td><td id="sSlider">&ndash;</td></tr>
        <tr><td>Door (reported / shown)</td><td id="sDoor">&ndash;</td></tr>
        <tr><td>Simulation step / time</td><td id="sStep">&ndash;</td></tr>
        <tr><td>Stream</td><td id="sStream">&ndash;</td></tr>
        <tr><td>ROS 2</td><td id="sRos">&ndash;</td></tr>
        <tr><td>Camera eye</td><td id="sCam">&ndash;</td></tr>
        <tr><td>Output</td><td id="sOut" style="font-size:11px;word-break:break-all">&ndash;</td></tr>
      </table>
    </section>
    <section>
      <h2>Events</h2>
      <ul id="log"></ul>
    </section>
  </aside>
</main>
<script>
(function () {
  const $ = (id) => document.getElementById(id);
  let lastEventSeq = 0, dragging = {slider: false, door: false}, pending = {};

  async function post(path, body) {
    try {
      const r = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"},
                                   body: JSON.stringify(body || {})});
      return await r.json();
    } catch (e) { setStatus("request failed: " + e, "bad"); return null; }
  }
  function setStatus(text, cls) { $("status").textContent = text; $("dot").className = "dot " + (cls || ""); }

  // Throttled sensor updates for the range inputs (at most one in flight per sensor).
  function sendSensor(sensor, value) {
    pending[sensor] = value;
    if (pending["_busy_" + sensor]) return;
    pending["_busy_" + sensor] = true;
    (async () => {
      while (pending[sensor] !== undefined) {
        const v = pending[sensor]; delete pending[sensor];
        await post("/api/sensor", {sensor, value: v});
        await new Promise(r => setTimeout(r, 40));
      }
      pending["_busy_" + sensor] = false;
    })();
  }

  // Hold buttons (pointer capture so a release outside the button still releases).
  document.querySelectorAll("button.hold").forEach(btn => {
    const sensor = btn.dataset.sensor;
    const down = (e) => { e.preventDefault(); btn.setPointerCapture(e.pointerId); btn.classList.add("down"); sendSensor(sensor, 1); };
    const up = () => { if (!btn.classList.contains("down")) return; btn.classList.remove("down"); sendSensor(sensor, 0); };
    btn.addEventListener("pointerdown", down);
    btn.addEventListener("pointerup", up); btn.addEventListener("pointercancel", up); btn.addEventListener("lostpointercapture", up);
    btn.addEventListener("contextmenu", e => e.preventDefault());
  });
  document.querySelectorAll("[data-pulse]").forEach(b => b.onclick = () => post("/api/pulse", {sensor: b.dataset.pulse, steps: 15}));
  document.querySelectorAll("[data-sensor-set]").forEach(b => b.onclick = () => {
    const [sensor, v] = b.dataset.sensorSet.split(":"); sendSensor(sensor, parseFloat(v));
  });
  document.querySelectorAll("[data-slider-delta]").forEach(b => b.onclick = () => {
    const v = Math.min(1, Math.max(0, $("slider").value / 100 + parseFloat(b.dataset.sliderDelta)));
    $("slider").value = Math.round(v * 100); $("sliderVal").textContent = Math.round(v * 100) + "%"; sendSensor("slider", v);
  });
  for (const name of ["slider", "door"]) {
    const el = $(name), lab = $(name + "Val");
    el.addEventListener("input", () => { dragging[name] = true; lab.textContent = el.value + "%"; sendSensor(name, el.value / 100); });
    el.addEventListener("change", () => { dragging[name] = false; });
    el.addEventListener("pointerup", () => { dragging[name] = false; });
  }
  document.querySelectorAll("[data-cam]").forEach(b => b.onclick = () => post("/api/camera", JSON.parse(b.dataset.cam)));

  $("pause").onclick = () => post("/api/pause", {});
  $("reset").onclick = () => post("/api/reset", {});
  $("snapshot").onclick = async () => { const r = await post("/api/snapshot", {}); if (r && r.file) setStatus("snapshot saved: " + r.file, "ok"); };
  $("runScenario").onclick = () => post("/api/scenario", {name: $("scenario").value});
  $("stopScenario").onclick = () => post("/api/scenario", {stop: true});
  $("shutdown").onclick = () => { if (confirm("Stop the simulation and shut down the server?")) post("/api/shutdown", {}); };

  // Keyboard, mirroring taskboard_twin_keyboard.py.
  const held = {};
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    const k = e.key;
    if (k === "1" || k === "2") { const s = k === "1" ? "red_button" : "blue_button"; if (!held[s]) { held[s] = true; sendSensor(s, 1); } e.preventDefault(); }
    else if (k === "ArrowLeft" || k === "ArrowRight") { document.querySelector(`[data-slider-delta="${k === "ArrowLeft" ? "-0.12" : "0.12"}"]`).click(); e.preventDefault(); }
    else if (k === "ArrowUp") { sendSensor("door", 1); e.preventDefault(); }
    else if (k === "ArrowDown") { sendSensor("door", 0); e.preventDefault(); }
    else if (k === "r" || k === "R") { post("/api/reset", {}); }
    else if (k === " ") { post("/api/pause", {}); e.preventDefault(); }
  });
  window.addEventListener("keyup", (e) => {
    if (e.key === "1" || e.key === "2") { const s = e.key === "1" ? "red_button" : "blue_button"; held[s] = false; sendSensor(s, 0); }
  });

  // Stream recovery: if the MJPEG connection drops (server restart), reconnect.
  const img = $("stream");
  img.onerror = () => setTimeout(() => { img.src = "/stream.mjpg?t=" + Date.now(); }, 1500);

  async function loadScenarios() {
    try {
      const r = await fetch("/api/scenarios"); const d = await r.json();
      const sel = $("scenario"); sel.innerHTML = "";
      for (const s of d.scenarios) { const o = document.createElement("option"); o.value = s.name; o.textContent = `${s.name} (${s.events} events)`; sel.appendChild(o); }
    } catch (e) {}
  }

  function fmt(v, d) { return (typeof v === "number") ? v.toFixed(d === undefined ? 2 : d) : "–"; }
  async function poll() {
    try {
      const r = await fetch("/api/state"); const s = await r.json();
      if (!s.ready) { setStatus(s.message || "starting ...", ""); return; }
      if (!s.running) { setStatus("simulation stopped", "bad"); return; }
      setStatus((s.paused ? "paused" : "running") + (s.scenario ? ` · scenario '${s.scenario.name}' (${s.scenario.remaining} events left)` : ""), s.paused ? "" : "ok");
      const sn = s.sensors;
      $("sRed").textContent = sn.red_button ? "PRESSED" : "up"; $("sRed").className = "pill" + (sn.red_button ? " on" : "");
      $("sBlue").textContent = sn.blue_button ? "PRESSED" : "up"; $("sBlue").className = "pill" + (sn.blue_button ? " on" : "");
      $("sSlider").textContent = `${Math.round(sn.slider_target * 100)}% / ${Math.round(sn.slider * 100)}%`;
      $("sDoor").textContent = `${Math.round(sn.door_target * 100)}% / ${Math.round(sn.door * 100)}% (${fmt(sn.door_deg, 1)}°)`;
      $("sStep").textContent = `${s.step} / ${fmt(s.sim_time, 2)} s`;
      $("sStream").textContent = `${s.stream.width}x${s.stream.height} · ${fmt(s.stream.fps, 1)} fps · ${s.stream.clients} viewer${s.stream.clients === 1 ? "" : "s"}`;
      $("sRos").textContent = s.ros2 ? `active (domain ${s.ros_domain_id})` : "off";
      $("sCam").textContent = s.camera.eye.map(v => v.toFixed(2)).join(", ") + (s.camera.preset ? ` (${s.camera.preset})` : "");
      $("sOut").textContent = s.output_dir + (s.recording ? " · recording video" : "");
      $("overlay").textContent = `step ${s.step} · t=${fmt(s.sim_time, 1)} s · ${fmt(s.stream.fps, 1)} fps` + (s.paused ? " · PAUSED" : "");
      $("pause").textContent = s.paused ? "Resume" : "Pause";
      $("runScenario").disabled = !!s.scenario; $("stopScenario").disabled = !s.scenario;
      if (!dragging.slider) { $("slider").value = Math.round(sn.slider_target * 100); $("sliderVal").textContent = Math.round(sn.slider_target * 100) + "%"; }
      if (!dragging.door) { $("door").value = Math.round(sn.door_target * 100); $("doorVal").textContent = Math.round(sn.door_target * 100) + "%"; }
      const ev = await (await fetch("/api/events?since=" + lastEventSeq)).json();
      if (ev.events.length) {
        const log = $("log");
        for (const e of ev.events) {
          const li = document.createElement("li");
          li.innerHTML = `<span class="t">${e.time.slice(11, 23)}</span> ${e.sensor} &rarr; <b>${e.value}</b> <span class="n">${e.note}</span>`;
          log.prepend(li);
        }
        while (log.children.length > 60) log.removeChild(log.lastChild);
        lastEventSeq = ev.seq;
      }
    } catch (e) { setStatus("server unreachable", "bad"); }
  }
  loadScenarios();
  poll(); setInterval(poll, 500);
})();
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
# HTTP server (stdlib only; one thread per connection, streams included)
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "TaskBoardTwin/1.0"

    # -- helpers ------------------------------------------------------------ #
    def log_message(self, fmt, *args):  # keep the console quiet (polling every 0.5 s)
        pass

    def log_error(self, fmt, *args):
        print(f"[web] {self.address_string()} {fmt % args}")

    def _send(self, status, body, content_type="application/json; charset=utf-8", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload, status=HTTPStatus.OK):
        self._send(status, json.dumps(payload))

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > 65536:
            raise ValueError("request body too large")
        raw = self.rfile.read(length) if length else b""
        if not raw.strip():
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON object expected")
        return data

    # -- GET ---------------------------------------------------------------- #
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        if path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, INDEX_HTML, "text/html; charset=utf-8")
        elif path == "/stream.mjpg":
            self._stream()
        elif path == "/frame.jpg":
            jpeg, _ = BRIDGE.frames.latest()
            if jpeg is None:
                self._json({"error": "no frame rendered yet"}, HTTPStatus.SERVICE_UNAVAILABLE)
            else:
                self._send(HTTPStatus.OK, jpeg, "image/jpeg")
        elif path == "/api/state":
            state = BRIDGE.state()
            state["stream_fps_measured"] = round(BRIDGE.frames.fps(), 1)
            if "stream" in state:
                state["stream"]["fps"] = state["stream_fps_measured"]
                state["stream"]["clients"] = BRIDGE.frames.clients
            self._json(state)
        elif path == "/api/events":
            since = int((parse_qs(url.query).get("since") or ["0"])[0])
            events, seq = BRIDGE.events_since(since)
            self._json({"events": events, "seq": seq})
        elif path == "/api/scenarios":
            self._json({"scenarios": list_scenarios()})
        else:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _stream(self):
        hub = BRIDGE.frames
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        hub.add_client(+1)
        seq = 0
        try:
            # Send whatever we have immediately so the page shows a picture at once.
            jpeg, _ = hub.latest()
            if jpeg is not None:
                self._write_part(jpeg)
                seq = hub.seq
            while not hub.closed:
                jpeg, seq = hub.wait_next(seq, timeout=1.0)
                if jpeg is None:
                    continue
                self._write_part(jpeg)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, socket.timeout, OSError):
            pass
        finally:
            hub.add_client(-1)

    def _write_part(self, jpeg):
        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                         + str(len(jpeg)).encode() + b"\r\n\r\n")
        self.wfile.write(jpeg)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    # -- POST --------------------------------------------------------------- #
    def do_POST(self):
        path = urlsplit(self.path).path
        try:
            body = self._read_json()
        except (ValueError, json.JSONDecodeError) as exc:
            self._json({"error": f"bad request: {exc}"}, HTTPStatus.BAD_REQUEST)
            return
        if not BRIDGE.state().get("ready"):
            self._json({"error": "simulation not ready yet"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return
        try:
            if path == "/api/sensor":
                sensor, value = body.get("sensor"), body.get("value")
                if sensor not in SENSORS or value is None:
                    raise ValueError(f"need 'sensor' (one of {SENSORS}) and 'value'")
                float(value) if not isinstance(value, bool) else None  # type check
                reply = BRIDGE.submit(("sensor", sensor, value, "web"), wait=2.0)
            elif path == "/api/pulse":
                sensor = body.get("sensor")
                if sensor not in ("red_button", "blue_button"):
                    raise ValueError("'sensor' must be red_button or blue_button")
                steps = max(1, min(600, int(body.get("steps", 15))))
                reply = BRIDGE.submit(("pulse", sensor, steps), wait=2.0)
            elif path == "/api/reset":
                reply = BRIDGE.submit(("reset",), wait=2.0)
            elif path == "/api/scenario":
                if body.get("stop"):
                    reply = BRIDGE.submit(("scenario_stop",), wait=2.0)
                else:
                    name = str(body.get("name", "demo"))
                    scenario = load_scenario_by_name(name)   # validated here (HTTP thread)
                    reply = BRIDGE.submit(("scenario", scenario), wait=2.0)
            elif path == "/api/camera":
                allowed = {"yaw", "pitch", "zoom", "preset", "eye", "target"}
                cmd = {k: body[k] for k in allowed if k in body}
                if not cmd:
                    raise ValueError(f"camera command needs one of {sorted(allowed)}")
                for k in ("eye", "target"):
                    if k in cmd:
                        cmd[k] = [float(v) for v in cmd[k]]
                        if len(cmd[k]) != 3:
                            raise ValueError(f"'{k}' must be [x, y, z]")
                for k in ("yaw", "pitch", "zoom"):
                    if k in cmd:
                        cmd[k] = float(cmd[k])
                reply = BRIDGE.submit(("camera", cmd), wait=2.0)
            elif path == "/api/pause":
                reply = BRIDGE.submit(("pause", body.get("paused")), wait=2.0)
            elif path == "/api/snapshot":
                reply = BRIDGE.submit(("snapshot", str(body.get("name", ""))), wait=5.0)
            elif path == "/api/shutdown":
                BRIDGE.stop_requested = True
                reply = {"ok": True, "message": "shutting down"}
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
        except (ValueError, TypeError, FileNotFoundError) as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        if reply is None:
            self._json({"error": "simulation thread did not answer in time"},
                       HTTPStatus.GATEWAY_TIMEOUT)
        elif reply.get("error"):
            self._json(reply, HTTPStatus.BAD_REQUEST)
        else:
            self._json(reply)


# --------------------------------------------------------------------------- #
# Scenario files (restricted to <repo>/scenarios/*.json; validated like the twin)
# --------------------------------------------------------------------------- #
def list_scenarios():
    out = []
    for path in sorted(SCENARIO_DIR.glob("*.json")):
        try:
            sc = load_scenario_by_name(path.stem)
            out.append({"name": path.stem, "events": len(sc["events"]),
                        "description": sc.get("description", "")})
        except Exception as exc:
            out.append({"name": path.stem, "events": 0, "error": str(exc)})
    return out


def load_scenario_by_name(name):
    if not name or any(ch in name for ch in "/\\") or name.startswith("."):
        raise ValueError(f"invalid scenario name {name!r}")
    path = SCENARIO_DIR / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"scenario '{name}' not found in {SCENARIO_DIR}")
    with open(path) as fh:
        raw = json.load(fh)
    events = []
    for i, ev in enumerate(raw.get("events", [])):
        try:
            step, sensor, value = int(ev["step"]), str(ev["sensor"]), ev["value"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{name}: event #{i} malformed ({exc}): {ev!r}") from exc
        if sensor not in SENSORS:
            raise ValueError(f"{name}: event #{i} unknown sensor {sensor!r}")
        if step < 0:
            raise ValueError(f"{name}: event #{i} has negative step")
        if sensor in ("red_button", "blue_button"):
            value = 1 if value in (True, 1, "1", "true", "pressed") else 0
        else:
            value = min(1.0, max(0.0, float(value)))
        events.append({"step": step, "sensor": sensor, "value": value})
    events.sort(key=lambda e: e["step"])
    return {"name": name, "events": events, "description": str(raw.get("description", "")),
            "settle_steps": int(raw.get("settle_steps", 0))}


# --------------------------------------------------------------------------- #
# Bind the port BEFORE the (slow) Isaac Sim start so a busy port fails fast,
# and so a browser can already show "starting ..." while Kit boots.
# --------------------------------------------------------------------------- #
ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer.allow_reuse_address = True
try:
    HTTP_SERVER = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
except OSError as exc:
    print(f"[web] cannot listen on {ARGS.host}:{ARGS.port}: {exc}")
    CONSOLE_TEE.close()
    sys.exit(EXIT_ERROR)
HTTP_THREAD = threading.Thread(target=HTTP_SERVER.serve_forever, kwargs={"poll_interval": 0.25},
                               name="http", daemon=True)
HTTP_THREAD.start()
print(f"[web] listening on http://{ARGS.host}:{ARGS.port}/  "
      f"(output: {OUTPUT.root})")
if ARGS.host not in ("127.0.0.1", "localhost", "::1"):
    print(f"[web] note: bound to {ARGS.host}; anyone who can reach this port can drive the board")
else:
    print("[web] remote access: ssh -L {0}:localhost:{0} <user>@{1}".format(
        ARGS.port, socket.gethostname()))

# --------------------------------------------------------------------------- #
# Isaac Sim
# --------------------------------------------------------------------------- #
from isaacsim import SimulationApp  # noqa: E402

CONFIG = simulation_app_config(ARGS)
simulation_app = SimulationApp(CONFIG)
CONSOLE_TEE.reattach()       # Kit swapped sys.stdout/err during startup
install_interrupt_handler()  # first Ctrl-C sets a flag checked between steps
METADATA = RunMetadata(OUTPUT, "web", ARGS, {
    "host": ARGS.host, "port": ARGS.port, "stream_fps": ARGS.stream_fps,
    "stream_width": ARGS.stream_width, "stream_height": ARGS.stream_height,
    "jpeg_quality": ARGS.jpeg_quality, "ros2_requested": not ARGS.no_ros})
RUN_STATE = {"step": 0, "sim_time": 0.0, "capture": None}

# ---- ROS 2 (optional, same topics as the keyboard twin) ------------------- #
os.environ.setdefault("ROS_DISTRO", "jazzy")
os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
_HAVE_ROS2 = False
if not ARGS.no_ros:
    try:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("isaacsim.ros2.bridge")
        simulation_app.update()
        import rclpy
        from std_msgs.msg import Bool, Float32
        _HAVE_ROS2 = True
        print("[web] ROS 2 enabled via Isaac internal libraries")
    except Exception as exc:
        print(f"[web] ROS 2 unavailable ({type(exc).__name__}: {exc}); web control only")

import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402

from taskboard_board import (  # noqa: E402
    DOOR_OPEN_DEG, TaskBoardModel, bbox_range, default_camera,
)
from taskboard_capture import (  # noqa: E402
    CaptureError, CaptureManager, OffscreenCamera, RenderTarget, image_is_blank,
    render_now, write_png,
)


# --------------------------------------------------------------------------- #
# Camera rig: orbit / zoom / presets around a look-at target
# --------------------------------------------------------------------------- #
class CameraRig:
    def __init__(self, camera, eye, target, presets):
        self.camera = camera
        self.presets = presets            # name -> (eye, target)
        self.preset = "default"
        self.eye = np.asarray(eye, dtype=float)
        self.target = np.asarray(target, dtype=float)
        self.apply()

    def apply(self):
        return self.camera.set_view(self.eye, self.target)

    def orbit(self, yaw_deg=0.0, pitch_deg=0.0, zoom=1.0):
        v = self.eye - self.target
        r = max(float(np.linalg.norm(v)), 1e-6)
        az = math.atan2(v[1], v[0]) + math.radians(yaw_deg)
        el = math.asin(max(-1.0, min(1.0, v[2] / r))) + math.radians(pitch_deg)
        el = max(math.radians(2.0), min(math.radians(88.0), el))
        r = max(0.08, min(5.0, r * float(zoom)))
        self.eye = self.target + r * np.array([math.cos(el) * math.cos(az),
                                               math.cos(el) * math.sin(az), math.sin(el)])
        self.preset = None
        self.apply()

    def set_preset(self, name):
        if name not in self.presets:
            raise ValueError(f"unknown camera preset {name!r}; choose from {sorted(self.presets)}")
        eye, target = self.presets[name]
        self.eye, self.target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
        self.preset = name
        self.apply()

    def set_view(self, eye=None, target=None):
        if eye is not None:
            self.eye = np.asarray(eye, dtype=float)
        if target is not None:
            self.target = np.asarray(target, dtype=float)
        self.preset = None
        self.apply()

    def snapshot(self):
        return {"eye": [round(float(v), 4) for v in self.eye],
                "target": [round(float(v), 4) for v in self.target],
                "preset": self.preset}


def camera_presets(board, home_eye, home_target):
    """Named framings: the startup view plus close-ups computed from the asset."""
    def centre(prim):
        r = bbox_range(prim)
        return (np.array(r.GetMin()) + np.array(r.GetMax())) / 2.0

    btn = (centre(board.red.prim) + centre(board.blue.prim)) / 2.0
    sld = centre(board.slider.prim)
    door = board.hinge_world + np.array([0.0, 0.03, 0.01])
    return {
        "default": (home_eye, home_target),
        "top": (home_target + np.array([-0.01, 0.0, 0.62]), home_target),
        "front": (home_target + np.array([0.0, -0.55, 0.22]), home_target),
        "buttons": (btn + np.array([-0.10, -0.14, 0.14]), btn),
        "slider": (sld + np.array([-0.10, -0.14, 0.14]), sld),
        "door": (door + np.array([-0.12, -0.20, 0.16]), door),
    }


# --------------------------------------------------------------------------- #
def encode_jpeg(rgb, quality):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)).save(
        buf, format="JPEG", quality=int(quality), optimize=False)
    return buf.getvalue()


def main():
    print("=" * 64)
    print("Task Board DIGITAL TWIN -- web interface (headless Isaac Sim)")
    print("=" * 64)

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    stage = world.stage
    physics_dt = float(world.get_physics_dt())
    METADATA.set("physics_dt", physics_dt)

    board = TaskBoardModel(stage, log=print)
    world.reset()

    # ---- cameras: optional video/image capture + the stream render product -- #
    capture = None
    if wants_capture(ARGS):
        capture = CaptureManager(ARGS, OUTPUT, stage, physics_dt, log=print)
        RUN_STATE["capture"] = capture
        camera = capture.camera          # shared prim: the stream shows what is recorded
    else:
        camera = OffscreenCamera(stage)
    home_eye, home_target = default_camera()
    if ARGS.camera_eye:
        home_eye = np.asarray(ARGS.camera_eye, dtype=float)
    if ARGS.camera_target:
        home_target = np.asarray(ARGS.camera_target, dtype=float)
    rig = CameraRig(camera, home_eye, home_target, camera_presets(board, home_eye, home_target))
    print(f"[web] camera eye={rig.eye.round(3).tolist()} target={rig.target.round(3).tolist()}")
    if capture is not None:
        capture.set_view(rig.eye, rig.target)
        capture.start()
        capture.milestone("initial")

    for _ in range(2):          # let the stage settle before the first render
        world.step(render=False)
    stream_size = (int(ARGS.stream_width), int(ARGS.stream_height))
    stream = RenderTarget(camera.path, stream_size[0], stream_size[1], name="TaskBoardStream")

    def render_frame(strict=False):
        """Render the current state and return an RGB frame (None if not ready)."""
        for attempt in range(12 if strict else 2):
            render_now(rt_subframes=ARGS.rt_subframes if attempt == 0 else 4)
            rgb = stream.read()
            if rgb is None:
                continue
            if strict and image_is_blank(rgb) and attempt < 4:
                continue
            return rgb
        if strict:
            raise CaptureError("offscreen rendering produced no image for the web stream; "
                               "check the RTX renderer messages in the log (GPU memory, Vulkan)")
        return None

    first = render_frame(strict=True)
    BRIDGE.frames.publish(encode_jpeg(first, ARGS.jpeg_quality), first)
    print(f"[web] stream ready: {stream_size[0]}x{stream_size[1]} @ {ARGS.stream_fps:g} fps "
          f"(JPEG q{ARGS.jpeg_quality}); first frame {len(BRIDGE.frames.jpeg)} bytes")

    # ---- event log ------------------------------------------------------- #
    try:
        csv_file = open(OUTPUT.events_csv, "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["timestamp", "sensor", "value", "note"])
        csv_file.flush()
    except Exception as exc:
        csv_file, writer = None, None
        print(f"[web] could not open {OUTPUT.events_csv}: {exc}")
    counters = {"events": 0, "snapshots": 0}

    def log_event(sensor, value, note=""):
        stamp = now_iso()
        print(f"[event] {stamp}  {sensor:12s} -> {value}   {note}")
        counters["events"] += 1
        BRIDGE.add_event(sensor, value, note)
        if writer is not None:
            writer.writerow([stamp, sensor, value, note])
            csv_file.flush()

    def emit(sensor, value, note=""):
        """Single ingestion point for board events (simulation thread only)."""
        value, changed = board.set_sensor(sensor, value)
        if not changed:
            return value
        if sensor in ("red_button", "blue_button"):
            log_event(sensor, "PRESSED" if value else "RELEASED", note)
        elif sensor == "slider":
            log_event("slider", round(value, 3), note)
        else:
            log_event("door", "OPEN" if value >= 0.5 else "CLOSED", note)
        return value

    # ---- ROS 2 ----------------------------------------------------------- #
    ros_node = ros_thread = None
    pubs = {}
    ros_events = queue.Queue()
    if _HAVE_ROS2:
        if not rclpy.ok():
            rclpy.init()
        ros_node = rclpy.create_node("taskboard_web")
        pubs = {
            "red_button": ros_node.create_publisher(Bool, "/task_board/red_button", 10),
            "blue_button": ros_node.create_publisher(Bool, "/task_board/blue_button", 10),
            "slider": ros_node.create_publisher(Float32, "/task_board/slider", 10),
            "door": ros_node.create_publisher(Float32, "/task_board/door", 10),
        }
        ros_node.create_subscription(Bool, "/task_board/red_button",
                                     lambda m: ros_events.put(("red_button", int(m.data))), 10)
        ros_node.create_subscription(Bool, "/task_board/blue_button",
                                     lambda m: ros_events.put(("blue_button", int(m.data))), 10)
        ros_node.create_subscription(Float32, "/task_board/slider",
                                     lambda m: ros_events.put(("slider", float(m.data))), 10)
        ros_node.create_subscription(Float32, "/task_board/door",
                                     lambda m: ros_events.put(("door", float(m.data))), 10)
        ros_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
        ros_thread.start()
        print("[web] ROS 2 node 'taskboard_web' active on /task_board/{red_button,blue_button,"
              "slider,door} (ROS_DOMAIN_ID=" + os.environ.get("ROS_DOMAIN_ID", "0 (default)") + ")")

    def publish_ros(sensor, value):
        if not pubs:
            return
        if sensor in ("red_button", "blue_button"):
            m = Bool(); m.data = bool(value)
        else:
            m = Float32(); m.data = float(value)
        pubs[sensor].publish(m)

    def apply_event(sensor, value, note):
        """Web / scenario / pulse events: apply locally, then echo to ROS 2."""
        value = emit(sensor, value, note)
        publish_ros(sensor, value)

    # ---- scheduled events (button pulses, scenario replay) ---------------- #
    sim = {"paused": False, "scenario": None, "scenario_events": [], "next_event": 0,
           "pending": []}   # pending: [(due_step, sensor, value, note)]

    def state_snapshot():
        sensors = board.snapshot()
        sensors["door_deg"] = round(sensors["door"] * DOOR_OPEN_DEG, 1)
        scenario = None
        if sim["scenario"] is not None:
            scenario = {"name": sim["scenario"]["name"],
                        "remaining": len(sim["scenario_events"]) - sim["next_event"]}
        return {
            "ready": True, "running": True, "paused": sim["paused"],
            "step": RUN_STATE["step"], "sim_time": round(RUN_STATE["sim_time"], 4),
            "physics_dt": physics_dt, "sensors": sensors, "camera": rig.snapshot(),
            "stream": {"width": stream_size[0], "height": stream_size[1],
                       "target_fps": ARGS.stream_fps, "frames": BRIDGE.frames.seq},
            "ros2": bool(ros_node is not None), "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", "0"),
            "scenario": scenario, "output_dir": str(OUTPUT.root),
            "recording": bool(capture is not None and capture.video is not None),
            "events_total": counters["events"], "snapshots": counters["snapshots"],
            "pending_events": len(sim["pending"]),
        }

    def handle(command):
        kind = command[0]
        if kind == "sensor":
            _, sensor, value, note = command
            apply_event(sensor, value, note)
            return {"ok": True, "sensor": sensor, "value": board.snapshot()[sensor if sensor.endswith("button") else sensor + "_target"]}
        if kind == "pulse":
            _, sensor, steps = command
            apply_event(sensor, 1, "web-tap")
            sim["pending"].append((RUN_STATE["step"] + steps, sensor, 0, "web-tap"))
            return {"ok": True, "release_at_step": RUN_STATE["step"] + steps}
        if kind == "reset":
            for sensor, value in (("red_button", 0), ("blue_button", 0), ("slider", 0.5), ("door", 0.0)):
                apply_event(sensor, value, "reset")
            sim["pending"].clear()
            log_event("system", "RESET", "web")
            return {"ok": True}
        if kind == "scenario":
            sc = command[1]
            base = RUN_STATE["step"]
            sim["scenario"] = sc
            sim["scenario_events"] = [dict(e, step=base + e["step"]) for e in sc["events"]]
            sim["next_event"] = 0
            log_event("system", f"SCENARIO {sc['name']} ({len(sc['events'])} events)", "web")
            return {"ok": True, "events": len(sc["events"]), "starts_at_step": base}
        if kind == "scenario_stop":
            if sim["scenario"] is not None:
                log_event("system", f"SCENARIO {sim['scenario']['name']} stopped", "web")
            sim["scenario"], sim["scenario_events"], sim["next_event"] = None, [], 0
            return {"ok": True}
        if kind == "camera":
            cmd = command[1]
            if "preset" in cmd:
                rig.set_preset(str(cmd["preset"]))
            if "eye" in cmd or "target" in cmd:
                rig.set_view(cmd.get("eye"), cmd.get("target"))
            if any(k in cmd for k in ("yaw", "pitch", "zoom")):
                rig.orbit(cmd.get("yaw", 0.0), cmd.get("pitch", 0.0), cmd.get("zoom", 1.0))
            sim["render_now"] = True
            return {"ok": True, "camera": rig.snapshot()}
        if kind == "pause":
            want = command[1]
            sim["paused"] = (not sim["paused"]) if want is None else bool(want)
            log_event("system", "PAUSED" if sim["paused"] else "RESUMED", "web")
            return {"ok": True, "paused": sim["paused"]}
        if kind == "snapshot":
            rgb = render_frame() if sim["paused"] else BRIDGE.frames.latest()[1]
            if rgb is None:
                return {"error": "no frame available"}
            counters["snapshots"] += 1
            name = command[1].strip() or f"snapshot_{counters['snapshots']:03d}"
            name = "".join(ch for ch in name if ch.isalnum() or ch in "-_") or "snapshot"
            path = OUTPUT.images / f"{name}.png"
            write_png(path, rgb)
            print(f"[web] snapshot saved: {path}")
            return {"ok": True, "file": OUTPUT.relative(path), "path": str(path)}
        return {"error": f"unknown command {kind!r}"}

    def drain_commands():
        handled = 0
        while True:
            try:
                command, reply_to = BRIDGE.commands.get_nowait()
            except queue.Empty:
                if handled:
                    BRIDGE.set_state(state_snapshot())   # reply readers see the new state at once
                return handled
            handled += 1
            try:
                reply = handle(command)
            except Exception as exc:
                reply = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"[web] command {command[0]} failed: {exc}")
            if reply_to is not None:
                done, box = reply_to
                box["reply"] = reply
                done.set()

    def do_step():
        step = RUN_STATE["step"]
        # Scenario events due at this step, then pulse releases, then ROS messages.
        events = sim["scenario_events"]
        while sim["next_event"] < len(events) and events[sim["next_event"]]["step"] <= step:
            ev = events[sim["next_event"]]
            apply_event(ev["sensor"], ev["value"], f"scenario:{sim['scenario']['name']}")
            sim["next_event"] += 1
        if sim["scenario"] is not None and sim["next_event"] >= len(events):
            log_event("system", f"SCENARIO {sim['scenario']['name']} finished", "web")
            sim["scenario"], sim["scenario_events"], sim["next_event"] = None, [], 0
        if sim["pending"]:
            due = [p for p in sim["pending"] if p[0] <= step]
            if due:
                sim["pending"] = [p for p in sim["pending"] if p[0] > step]
                for _, sensor, value, note in due:
                    apply_event(sensor, value, note)
        while True:
            try:
                sensor, value = ros_events.get_nowait()
            except queue.Empty:
                break
            emit(sensor, value, "ros")     # external message: apply, do not re-publish
        board.update()
        world.step(render=False)
        RUN_STATE["step"] = step + 1
        RUN_STATE["sim_time"] = RUN_STATE["step"] * physics_dt
        if capture is not None:
            capture.on_step(step, RUN_STATE["sim_time"])

    # ---- main loop ------------------------------------------------------- #
    BRIDGE.set_state(state_snapshot())
    print(f"[web] ready -- open http://{'localhost' if ARGS.host in ('127.0.0.1', '0.0.0.0') else ARGS.host}:{ARGS.port}/")
    run_status = "failed"
    next_step_at = time.monotonic()
    next_frame_at = next_step_at
    last_state_at = 0.0
    max_steps = ARGS.max_steps
    try:
        while simulation_app.is_running():
            now = time.monotonic()
            drain_commands()
            if interrupt_requested():
                run_status = "interrupted"
                print("[web] interrupted by user (Ctrl-C); finalising outputs")
                break
            if BRIDGE.stop_requested:
                print("[web] shutdown requested from the web interface")
                break

            if sim["paused"]:
                next_step_at = now + physics_dt
            else:
                # Real-time pacing with bounded catch-up (renders take longer than one step).
                n = 0
                while now >= next_step_at and n < 4:
                    if max_steps is not None and RUN_STATE["step"] >= max_steps:
                        break
                    do_step()
                    next_step_at += physics_dt
                    n += 1
                if now - next_step_at > 0.5:
                    next_step_at = now
                if max_steps is not None and RUN_STATE["step"] >= max_steps:
                    print(f"[web] reached {max_steps} steps; stopping")
                    break

            # Camera stream: full rate while someone watches, 1 fps otherwise.
            interval = 1.0 / ARGS.stream_fps if BRIDGE.frames.clients > 0 else 1.0
            force = sim.pop("render_now", False)
            if force or now >= next_frame_at:
                rgb = render_frame()
                if rgb is not None:
                    BRIDGE.frames.publish(encode_jpeg(rgb, ARGS.jpeg_quality), rgb)
                next_frame_at = max(now, next_frame_at) + interval
                if next_frame_at < now:
                    next_frame_at = now + interval

            if now - last_state_at >= 0.1:
                BRIDGE.set_state(state_snapshot())
                last_state_at = now

            wait = min(next_step_at, next_frame_at) - time.monotonic()
            if wait > 0:
                time.sleep(min(wait, 0.05))
        if run_status != "interrupted":
            run_status = "completed"
    except KeyboardInterrupt:
        run_status = "interrupted"
        print("[web] interrupted by user (Ctrl-C); finalising outputs")
    finally:
        BRIDGE.set_state({"ready": True, "running": False, "message": "simulation stopped"})
        BRIDGE.frames.close()
        if ros_node is not None:
            ros_node.destroy_node()
        if _HAVE_ROS2 and rclpy.ok():
            rclpy.shutdown()
        if ros_thread is not None:
            ros_thread.join(timeout=2.0)
        if csv_file is not None:
            csv_file.flush()
            csv_file.close()
            print(f"[web] event log saved: {OUTPUT.events_csv}")
        stream.close()
        METADATA.set_result("events_logged", counters["events"])
        METADATA.set_result("snapshots", counters["snapshots"])
        METADATA.set_result("stream_frames", BRIDGE.frames.seq)
        METADATA.set_result("final_state", board.snapshot())
        METADATA.set_output("events_csv", OUTPUT.relative(OUTPUT.events_csv))

    if capture is not None:
        summary = capture.finish()
        RUN_STATE["capture"] = None
        METADATA.set_output("images", summary["images"])
        METADATA.set_output("video", summary["video"])
    return run_status


def _abort_capture():
    cap = RUN_STATE.get("capture")
    if cap is not None:
        try:
            cap.abort()
        except Exception as exc:
            print(f"[web] (capture abort failed: {exc})")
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
        print("[web] interrupted by user (Ctrl-C); shutting down cleanly")
        status, exit_code = "interrupted", EXIT_INTERRUPTED
        _abort_capture()
    except CaptureError as exc:
        print(f"[web] OUTPUT FAILURE: {exc}")
        status, exit_code = "output_failed", EXIT_OUTPUT_FAILED
        METADATA.add_error(str(exc))
        _abort_capture()
    except Exception:
        print("[web] FATAL: unhandled exception during application lifecycle:")
        _traceback.print_exc()
        status, exit_code = "failed", EXIT_ERROR
        METADATA.add_error(_traceback.format_exc())
        _abort_capture()
    finally:
        BRIDGE.frames.close()
        try:
            HTTP_SERVER.shutdown()
            HTTP_SERVER.server_close()
        except Exception:
            pass
        METADATA.finish(status, exit_code, steps=RUN_STATE["step"], sim_time=RUN_STATE["sim_time"])
        print(f"[web] metadata written: {OUTPUT.metadata_json}")
        print(f"[web] status={status} exit_code={exit_code} steps={RUN_STATE['step']}")
        CONSOLE_TEE.close()
        if simulation_app.is_running():
            simulation_app.close(exit_code=exit_code)
    sys.exit(exit_code)
