# ADR 0004 — 3-D agents are perceive → decide → actuate pipelines that cannot touch the simulator

- Status: Accepted
- Date: 2026-11-30

## Context
In the 3-D lab it is easy for an agent to "cheat": read `MjData`, teleport the robot, or use the
true map. Results from such agents say nothing about embodied behaviour.

## Decision
- Agents receive a `LabObservation` (localised pose, odometry, range scan, goal position, drive
  geometry) and return a `WheelCommand` (normalised wheel speed targets). They hold no reference to
  the environment or the physics engine.
- The built-in agents are `ModularAgent`s with three explicit stages: `perceive` (interpret sensors,
  update memory), `decide` (choose a body velocity) and actuation (`velocity_to_wheel_command`,
  shared, curvature-preserving saturation).
- The environment applies wheel commands to velocity-servo actuators with torque limits; motion
  results only from MuJoCo contact dynamics. Doors are environment machinery, not agent actions.
- The memory explorer's map is built only from its own range scans.

## Consequences
- Swapping perception (e.g. adding pose noise) or actuation (e.g. a different drive) does not
  touch decision code.
- The localisation pose is ground truth plus optional Gaussian noise. A real SLAM stack is future
  work; the interface already separates "pose estimate" from "true pose" (telemetry).
