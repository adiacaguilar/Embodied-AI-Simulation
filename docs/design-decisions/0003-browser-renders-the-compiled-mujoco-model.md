# ADR 0003 — The browser renders the compiled MuJoCo model; only body poses are streamed

- Status: Accepted
- Date: 2026-11-30

## Context
The 3-D lab needs a browser view that cannot drift from the physics. Two common shortcuts were
rejected: a hand-built Three.js scene that is "kept in sync" with the MJCF by convention (it drifts
the first time someone edits a model file), and streaming rendered frames (bandwidth-heavy, loses
the interactive camera).

## Decision
- On connect (and on every environment change) the server sends a **scene description** extracted
  from the compiled `MjModel`: every geom's type, size, local pose, colour and owning body.
- At `stream_hz` (default 30 Hz) the server sends one **state frame**: the world pose
  `[x, y, z, qw, qx, qy, qz]` of every body, plus telemetry. The client parents each geom mesh to a
  per-body group and applies those poses. Nothing else moves objects in the browser.
- The planned path and the agent's memory map are versioned per episode and sent to a client only
  when they change, so state frames stay around 2–3 kB.
- The simulation runs in its own session, independent of connections; slow clients drop state
  frames (never events) instead of back-pressuring the physics loop.

## Consequences
- Editing an MJCF file changes the browser view with no frontend change; a test asserts that the
  streamed robot body pose equals the robot telemetry.
- MuJoCo features without a geom-level visual counterpart (meshes, height fields, textures) render
  as "other" and are skipped. Supporting them means extending the scene description, not the
  physics.
- One session is shared by all connected browsers. Multi-user isolation would need a session per
  connection (or per room) and is not implemented.
