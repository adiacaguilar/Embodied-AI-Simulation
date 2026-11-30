// Mirrors src/embodied_sim/api/schemas.py (protocol version 1). Keep the two in sync.

export type Mode = "autonomous" | "manual";

export interface CatalogEntry {
  name: string;
  description: string;
}

export interface Settings {
  running: boolean;
  speed: number;
  mode: Mode;
  agent: string;
  environment: string;
  seed: number;
  auto_reset: boolean;
  stream_hz: number;
  control_hz: number;
  timestep: number;
}

export type GeomType = "plane" | "sphere" | "capsule" | "ellipsoid" | "cylinder" | "box" | "other";
export type GeomRole = "floor" | "static" | "robot" | "door" | "movable" | "target";

export interface GeomDescription {
  name: string;
  body: number;
  type: GeomType;
  size: number[];
  pos: number[];
  quat: number[]; // (w, x, y, z), local to body
  rgba: number[];
  role: GeomRole;
}

export interface TargetDescription {
  name: string;
  x: number;
  y: number;
  radius: number;
}

export interface SceneDescription {
  environment: string;
  model_name: string;
  bodies: string[];
  geoms: GeomDescription[];
  targets: TargetDescription[];
  sensors: { angles: number[]; origin_height: number; max_range: number };
  robot_body: number;
  timestep: number;
  control_dt: number;
  bounds: [number, number, number, number];
}

export interface RobotTelemetry {
  x: number;
  y: number;
  z: number;
  yaw: number;
  tilt: number;
  speed: number;
  yaw_rate: number;
  wheel_speed: [number, number];
  wheel_target: [number, number];
  wheel_torque: [number, number];
  encoders: [number, number];
  gyro: [number, number, number];
  accel: [number, number, number];
  command: [number, number];
}

export interface AgentTelemetry {
  name: string;
  mode: string;
  v: number;
  omega: number;
  path_version: number;
  path: [number, number][] | null;
  map_version: number;
  map: [number, number][] | null;
  details: Record<string, number | string>;
}

export interface EpisodeTelemetry {
  id: number;
  seed: number;
  step: number;
  time: number;
  reward: number;
  goal: string;
  goal_x: number;
  goal_y: number;
  goal_radius: number;
  goal_distance: number;
  initial_goal_distance: number;
  distance_travelled: number;
  collisions: number;
  status: "running" | "success" | "timeout";
}

export interface StateMessage {
  type: "state";
  seq: number;
  sim_time: number;
  real_time_factor: number;
  running: boolean;
  bodies: number[]; // [x, y, z, qw, qx, qy, qz] per body, starting at body 1
  robot: RobotTelemetry;
  ranges: number[];
  collision: { in_contact: boolean; count: number; last: string | null };
  agent: AgentTelemetry;
  episode: EpisodeTelemetry;
  doors: { name: string; opening: number; open: boolean }[];
}

export interface EpisodeSummary {
  id: number;
  seed: number;
  agent: string;
  environment: string;
  mode: Mode;
  status: string;
  time: number;
  steps: number;
  reward: number;
  distance_travelled: number;
  collisions: number;
  path_efficiency: number | null;
}

export type ServerMessage =
  | { type: "hello"; protocol: number; agents: CatalogEntry[]; environments: CatalogEntry[]; settings: Settings }
  | { type: "settings"; settings: Settings }
  | { type: "scene"; scene: SceneDescription }
  | StateMessage
  | { type: "episode_end"; summary: EpisodeSummary; history: EpisodeSummary[] }
  | { type: "error"; message: string };

export type ClientCommand =
  | { type: "start" }
  | { type: "pause" }
  | { type: "step" }
  | { type: "reset"; seed?: number | null }
  | { type: "set_speed"; speed: number }
  | { type: "set_mode"; mode: Mode }
  | { type: "set_agent"; agent: string }
  | { type: "set_environment"; environment: string }
  | { type: "set_auto_reset"; enabled: boolean }
  | { type: "manual"; linear: number; angular: number };
