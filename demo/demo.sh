#!/usr/bin/env bash
# Scripted terminal demo for the README cast. Real commands, real output.
#   asciinema rec demo/demo.cast --cols 100 --rows 30 -c "bash demo/demo.sh"
set -uo pipefail
cd "$(dirname "$0")/.."
export UV_NO_PROGRESS=1 PYTHONWARNINGS=ignore

type_cmd() {  # print a prompt and "type" the command, then run it
  printf '\033[1;32m$\033[0m '
  local s="$1"; for ((i = 0; i < ${#s}; i++)); do printf '%s' "${s:i:1}"; sleep 0.02; done
  printf '\n'; sleep 0.3
  eval "$1" 2>/dev/null
  local code=$?; sleep 1.2; return $code
}
say() { printf '\n\033[1;36m# %s\033[0m\n' "$1"; sleep 1.5; }

SUMMARY='python3 -c "import json,sys; r=json.load(sys.stdin); print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items() if k in (\"success\", \"sim_time\", \"collisions\", \"distance_travelled\")})"'

say "One episode: a differential-drive robot crosses a 3-room facility under MuJoCo rigid-body physics."
type_cmd "uv run embodied-lab run --environment facility --agent explorer --seed 3 | $SUMMARY"

say "Same seed, same physics, same trajectory. Run it twice and hash the output."
type_cmd "for i in 1 2; do uv run embodied-lab run --environment facility --agent explorer --seed 3 | sha256sum; done"

say "Baselines on identical seeds, evaluated in parallel (results identical to a serial run)."
type_cmd "uv run embodied-lab evaluate --environment facility --agent reactive --agent explorer --episodes 10 --workers 4 | python3 -c 'import json,sys; [print(f\"{r[\"agent\"]:<9} success {r[\"success_rate\"]:.0%}  collisions/episode {r[\"mean_collisions\"]:.2f}\") for r in json.load(sys.stdin)[\"results\"]]'"

say "Committed benchmark (30 seeds, CI re-runs it): what happens when localisation gets noisy?"
type_cmd "python3 -c 'import json; [print(f\"pose noise {r[\"pose_noise_std_m\"]:<4} m  {r[\"agent\"]:<9} {r[\"successes\"]:>2}/30 reached goal  {r[\"collisions_per_episode\"]:>6} collisions/ep\") for r in json.load(open(\"benchmarks/results/b3_localisation_robustness.json\"))[\"results\"]]'"

say "The map-building explorer is the best agent until its pose estimate is 0.5 m off. Then it is not."
sleep 2
