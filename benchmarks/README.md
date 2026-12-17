# Benchmarks

Three seeded benchmarks. Each script writes a JSON file to [`results/`](results/); the committed
files are the numbers quoted in the project README. CI (`benchmarks-reproduce` in
[`ci.yml`](../.github/workflows/ci.yml)) re-runs all three on every push and pull request and fails
if the results drift (see [Drift check](#drift-check)).

```bash
uv sync
uv run python benchmarks/b1_gridworld_baselines.py   # ~10 s
uv run python benchmarks/b2_lab_navigation.py        # B2 + B3, ~7.5 min on 4 cores
```

Committed results were produced on Linux x86_64, Python 3.12.3, MuJoCo 3.17.0, the same platform
CI uses. All intervals are 95% Wilson score intervals on the success rate.

## B1: GridWorld baselines (pure Python, 200 seeds)

**Actuation noise.** 10×10 maps, 25% obstacles, every map checked solvable. With probability
`slip` the agent's action is replaced by a random one.

| slip | random | greedy | planner (BFS, replans every step) |
|---|---|---|---|
| 0.0 | 43.0% (36–50) | **30.5% (25–37)** | 100% (98–100), 7.5 steps |
| 0.1 | 42.5% (36–49) | 53.0% (46–60) | 100% (98–100), 8.8 steps |
| 0.2 | 48.5% (42–55) | 60.0% (53–67) | 100% (98–100), 10.4 steps |
| 0.3 | 47.0% (40–54) | 69.0% (62–75) | 100% (98–100), 12.7 steps |

Without noise the greedy agent is *worse than random*. Paired on the same 200 maps, only random
solves 51 and only greedy solves 26 (exact McNemar p = 0.006). Greedy heads straight for the goal,
so on any map where a wall is in the way it pins itself against that wall until the time limit.
Noise knocks it loose: its success rate rises monotonically with noise and it overtakes random
from slip 0.1 on (p = 0.026 at 0.1, p < 10⁻⁶ at 0.3). The replanning
agent is unaffected in success and pays for noise only in path length (+70% steps at slip 0.3).

**Partial observability.** Memory-based explorer, 12×12 maps, 25% obstacles; the goal is hidden
until seen.

| Perception | Success | Mean steps |
|---|---|---|
| full | 100% | 8.9 |
| radius 4 | 100% | 10.7 |
| radius 2 | 100% | 18.1 |
| radius 1 | 100% | 31.6 |

Shrinking the view from full to radius 1 costs 3.6× the steps, never success. Key/door layouts
(optimal = full-information planner): `two_rooms` 8 steps optimal, explorer 8 at radius 2 and 18
at radius 1 (it has to search for the key); `maze` 16 optimal, 20 and 26.

## B2: navigation in the MuJoCo 3-D lab (30 seeds per cell)

Point-to-point navigation, default `LabConfig` (2 ms physics step, 20 Hz control, 4 kg chassis,
120 s limit, 12 rangefinders with 1 cm noise, ground-truth pose). Spawn and goal are seeded and at
least 8 m apart. A collision is a new contact between the chassis and anything but the floor.

| Environment | Agent | Success (95% CI) | Mean time (successes) | Collisions / episode | Path efficiency |
|---|---|---|---|---|---|
| facility | random | 0/30 (0–11%) | — | 7.7 | — |
| facility | reactive | 17/30 (39–73%) | 43.9 s | 1.33 | 0.93 |
| facility | explorer | **30/30 (89–100%)** | 35.0 s | **0.00** | 0.87 |
| open_arena | random | 0/30 (0–11%) | — | 5.7 | — |
| open_arena | reactive | 30/30 (89–100%) | 27.3 s | 0.40 | 0.98 |
| open_arena | explorer | 30/30 (89–100%) | 24.5 s | 0.00 | 0.99 |

Path efficiency = straight-line distance / distance travelled, over successful episodes. The
memoryless reactive controller is enough in the open arena but gets trapped in the facility's
concave rooms; memory and planning fix that. 30 seeds is enough to separate the agents in the
facility (the intervals do not overlap) but not to rank them finely in the open arena.

**Determinism.** The script re-runs the facility/explorer cell serially and requires it to equal
the 4-worker parallel run field for field, including the SHA-256 fingerprint of all 30
trajectories. It does.

## B3: robustness to localisation error (facility, 30 seeds per cell)

The agents receive the robot's position plus independent Gaussian noise of standard deviation σ
each control step (`pose_noise_std`; heading stays exact). Everything else is as in B2.

| σ (m) | reactive: success | reactive: collisions/ep | explorer: success | explorer: collisions/ep |
|---|---|---|---|---|
| 0.00 | 17/30 | 1.33 | 30/30 | 0.00 |
| 0.10 | 17/30 | 1.57 | 30/30 | 0.00 |
| 0.25 | 16/30 | 1.30 | 30/30 | 0.53 |
| 0.50 | 17/30 | 1.27 | **21/30 (52–83%)** | **13.4** |

The explorer is the best agent until its position estimate is off by about half a metre: at
σ = 0.25 m it still always arrives but starts to touch obstacles (8 of 30 episodes), and at
σ = 0.5 m success falls to 70% and collisions go from zero to 13 per episode. The reactive agent
does not move. This is consistent with where each agent uses the pose: the reactive agent avoids
obstacles in the robot frame and uses the pose only for the bearing to a goal at least 8 m away,
while the explorer writes every scan into a world-frame occupancy map at the noisy pose and
tracks a planned path through it. We have not isolated the mechanism further.

## Drift check

`check_drift.py EXPECTED ACTUAL` compares a fresh run with the committed files.

- **B1** is pure Python and seeded: every value must match exactly.
- **B2/B3**: MuJoCo is deterministic for a given build and CPU architecture, not across them. The
  check reports how many cells are bit-identical to the committed run (fingerprints), and fails if
  any cell differs by more than one success out of 30, 0.5 collisions per episode, or 5% in mean
  time or path efficiency, or if parallel and serial evaluation disagree.

An upgrade of MuJoCo (for example the pending 3.17 → 4.x bump) is expected to trip the check; the
results are then regenerated and the diff reviewed like any other change.

## Limitations

- **Small samples.** 30 seeds per 3-D cell gives intervals roughly ±15–20 points wide at
  mid-range success rates. Enough for the differences claimed above, not for fine ranking.
- **Simulator numbers, not a benchmark claim.** These describe hand-written baselines in this
  simulator. No learned agent is evaluated yet, and nothing here transfers to a real robot.
- **Simplified noise.** Localisation error is white, unbiased and position-only. Real
  localisation drifts and is correlated over time, which would likely hurt both agents more.
- **Cross-platform.** On macOS arm64 the same B2 run gives the same success counts but, for
  example, 7.8 instead of 7.7 collisions per episode for the random agent in the facility.
- **Throughput** is not recorded because it is machine-dependent. On the 4-core machine that
  produced these files, B2 simulated 12,110 s of robot time in 146 s (about 83× real time).
