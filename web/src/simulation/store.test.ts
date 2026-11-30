import { describe, expect, it } from "vitest";
import type { StateMessage } from "../types/messages";
import { LabStore } from "./store";

function state(over: Partial<{ episode: number; x: number; collisions: number; path: [number, number][] | null }> = {}): StateMessage {
  return {
    type: "state",
    seq: 1,
    sim_time: 1,
    real_time_factor: 1,
    running: true,
    bodies: [],
    robot: {
      x: over.x ?? 0, y: 0, z: 0.09, yaw: 0, tilt: 0, speed: 0, yaw_rate: 0,
      wheel_speed: [0, 0], wheel_target: [0, 0], wheel_torque: [0, 0], encoders: [0, 0],
      gyro: [0, 0, 0], accel: [0, 0, 9.8], command: [0, 0],
    },
    ranges: [1, 2, 0.5],
    collision: { in_contact: false, count: over.collisions ?? 0, last: "wall_east" },
    agent: { name: "explorer", mode: "follow_path", v: 0, omega: 0, path_version: 1, path: over.path === undefined ? null : over.path, map_version: 1, map: null, details: {} },
    episode: {
      id: over.episode ?? 1, seed: 0, step: 1, time: 1, reward: 0, goal: "target_ne", goal_x: 8, goal_y: 8,
      goal_radius: 0.6, goal_distance: 10, initial_goal_distance: 11, distance_travelled: 0, collisions: 0, status: "running",
    },
    doors: [],
  };
}

describe("LabStore", () => {
  it("accumulates the trajectory and resets it on a new episode", () => {
    const store = new LabStore();
    store.apply(state({ x: 0 }));
    store.apply(state({ x: 1 }));
    store.apply(state({ x: 1.001 })); // below the 2 cm resolution: not appended
    expect(store.trajectory).toEqual([[0, 0], [1, 0]]);
    store.apply(state({ episode: 2, x: 5 }));
    expect(store.trajectory).toEqual([[5, 0]]);
  });

  it("keeps the last path when frames omit it", () => {
    const store = new LabStore();
    store.apply(state({ path: [[1, 2], [3, 4]] }));
    store.apply(state({ path: null }));
    expect(store.path).toEqual([[1, 2], [3, 4]]);
  });

  it("records collision events once per new collision", () => {
    const store = new LabStore();
    store.apply(state({ collisions: 0 }));
    store.apply(state({ collisions: 1 }));
    store.apply(state({ collisions: 1 }));
    expect(store.collisions).toHaveLength(1);
    expect(store.collisions[0]?.with).toBe("wall_east");
  });

  it("notifies subscribers and frame listeners", () => {
    const store = new LabStore();
    let changes = 0;
    let frames = 0;
    store.subscribe(() => changes++);
    store.onFrame(() => frames++);
    store.apply(state());
    store.apply({ type: "error", message: "bad" });
    expect(changes).toBe(2);
    expect(frames).toBe(1);
    expect(store.log[0]?.level).toBe("error");
  });

  it("tracks episode history", () => {
    const store = new LabStore();
    const summary = { id: 1, seed: 0, agent: "explorer", environment: "facility", mode: "autonomous" as const, status: "success", time: 20, steps: 400, reward: 15, distance_travelled: 12, collisions: 0, path_efficiency: 0.9 };
    store.apply({ type: "episode_end", summary, history: [summary] });
    expect(store.history).toHaveLength(1);
    expect(store.log[0]?.level).toBe("success");
  });
});
