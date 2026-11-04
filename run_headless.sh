#!/usr/bin/env bash
# Convenience launcher for headless task-board simulations on a shared GPU server.
#
#   ./run_headless.sh franka [extra args...]      # Franka ST1-ST4 demo
#   ./run_headless.sh twin   [extra args...]      # scripted digital twin (scenarios/demo.json)
#   ./run_headless.sh web    [extra args...]      # web interface: camera stream + board controls
#   ./run_headless.sh <script.py> [extra args...] # any repository script
#
# Examples:
#   ./run_headless.sh franka --capture-images --record-video --output-dir ~/sim_output/run1
#   ./run_headless.sh twin --scenario scenarios/demo.json --record-video
#   ./run_headless.sh web --port 8080            # then: ssh -L 8080:localhost:8080 <user>@gpu-server
#
# Environment:
#   ISAAC_SIM_ROOT   Isaac Sim installation (default: /data/isaac-sim/isaac-sim-6.0.1)
#   ROS_DOMAIN_ID    DDS domain; pick a unique value per student (see README)
#   SIM_OUTPUT_ROOT  default parent for output directories (default: ~/sim_output)
#
# Exit status: python.sh only distinguishes success (0) from failure (1); this
# launcher re-reads metadata.json and exits with the detailed code recorded
# there (0 ok, 1 error, 3 output/capture failure, 130 interrupted).
set -u

ISAAC_SIM_ROOT="${ISAAC_SIM_ROOT:-/data/isaac-sim/isaac-sim-6.0.1}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_OUTPUT_ROOT="${SIM_OUTPUT_ROOT:-$HOME/sim_output}"

if [[ ! -x "$ISAAC_SIM_ROOT/python.sh" ]]; then
    echo "run_headless.sh: Isaac Sim not found at $ISAAC_SIM_ROOT (set ISAAC_SIM_ROOT)" >&2
    exit 1
fi

if [[ $# -lt 1 ]]; then
    sed -n '2,20p' "$0"
    exit 1
fi

target="$1"; shift
case "$target" in
    franka) script="taskboard_franka_press.py"; name="franka" ;;
    twin)   script="taskboard_twin_keyboard.py"; name="twin" ;;
    web)    script="taskboard_web_server.py"; name="web" ;;
    *.py)   script="$target"; name="$(basename "${target%.py}")" ;;
    *) echo "run_headless.sh: unknown target '$target' (use franka, twin, web, or a .py file)" >&2; exit 1 ;;
esac

# Default scenario for the twin unless the caller chose one (or asked for pure ROS control).
extra=()
if [[ "$name" == "twin" ]] && ! printf '%s\n' "$@" | grep -qE -- '^--(scenario|no-demo)$'; then
    extra+=(--scenario "$REPO_DIR/scenarios/demo.json")
fi

# Default per-run output directory unless --output-dir was given.
output_dir=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    if [[ "${args[$i]}" == "--output-dir" && $((i + 1)) -lt ${#args[@]} ]]; then
        output_dir="${args[$((i + 1))]}"
    elif [[ "${args[$i]}" == --output-dir=* ]]; then
        output_dir="${args[$i]#--output-dir=}"
    fi
done
if [[ -z "$output_dir" ]]; then
    output_dir="$SIM_OUTPUT_ROOT/${name}_$(date +%Y%m%d_%H%M%S)"
    extra+=(--output-dir "$output_dir")
fi
output_dir="${output_dir/#\~/$HOME}"

if [[ -z "${ROS_DOMAIN_ID:-}" ]]; then
    echo "run_headless.sh: note: ROS_DOMAIN_ID is not set; ROS 2 traffic uses domain 0 and may" >&2
    echo "                 be shared with other users. Export a unique ROS_DOMAIN_ID (see README)." >&2
fi

echo "run_headless.sh: $script --headless ${extra[*]} $*"
echo "run_headless.sh: output -> $output_dir"
cd "$REPO_DIR" || exit 1
"$ISAAC_SIM_ROOT/python.sh" "$script" --headless "${extra[@]}" "$@"
status=$?

meta="$output_dir/metadata.json"
if [[ -f "$meta" ]]; then
    code="$(python3 - "$meta" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print(d.get("exit_code") if d.get("exit_code") is not None else "")
except Exception:
    print("")
PY
)"
    summary="$(python3 - "$meta" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print(f"status={d.get('status')} steps={d.get('simulation_steps')} results={d.get('results')} "
          f"images={len(d.get('outputs', {}).get('images') or [])} video={(d.get('outputs', {}).get('video') or {}).get('file')}")
except Exception as exc:
    print(f"(could not read metadata: {exc})")
PY
)"
    echo "run_headless.sh: $summary"
    if [[ -n "$code" ]]; then
        status="$code"
    fi
fi
echo "run_headless.sh: exit status $status"
exit "$status"
