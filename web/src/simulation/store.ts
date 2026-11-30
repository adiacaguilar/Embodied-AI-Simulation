// Client-side state: the latest frame plus what accumulates across frames (trajectory, plan,
// memory map, logs). Pure logic, no DOM, so it is unit-testable.
import type {
  CatalogEntry,
  EpisodeSummary,
  SceneDescription,
  ServerMessage,
  Settings,
  StateMessage,
} from "../types/messages";

export type ConnectionStatus = "connecting" | "open" | "closed";

export interface LogEntry {
  id: number;
  time: string;
  level: "info" | "success" | "warn" | "error";
  text: string;
}

export interface CollisionEvent {
  simTime: number;
  episode: number;
  with: string;
}

const MAX_TRAJECTORY = 20000;
const MAX_LOG = 200;

export class LabStore {
  connection: ConnectionStatus = "connecting";
  agents: CatalogEntry[] = [];
  environments: CatalogEntry[] = [];
  settings: Settings | null = null;
  scene: SceneDescription | null = null;
  sceneVersion = 0;
  latest: StateMessage | null = null;
  trajectory: [number, number][] = [];
  trajectoryEpisode = -1;
  path: [number, number][] = [];
  memoryMap: [number, number][] = [];
  history: EpisodeSummary[] = [];
  collisions: CollisionEvent[] = [];
  telemetry: { t: number; speed: number; yawRate: number; minRange: number }[] = [];
  log: LogEntry[] = [];
  private logId = 0;
  private lastCollisionCount = 0;
  private listeners = new Set<() => void>();
  private frameListeners = new Set<(s: StateMessage) => void>();
  version = 0;

  subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  onFrame(fn: (s: StateMessage) => void): () => void {
    this.frameListeners.add(fn);
    return () => this.frameListeners.delete(fn);
  }

  getVersion = (): number => this.version;

  private changed(): void {
    this.version++;
    for (const fn of this.listeners) fn();
  }

  setConnection(status: ConnectionStatus): void {
    if (status === this.connection) return;
    this.connection = status;
    this.addLog(status === "open" ? "info" : "warn", `connection ${status}`);
    this.changed();
  }

  addLog(level: LogEntry["level"], text: string): void {
    this.log = [
      { id: ++this.logId, time: new Date().toLocaleTimeString(), level, text },
      ...this.log,
    ].slice(0, MAX_LOG);
  }

  apply(msg: ServerMessage): void {
    switch (msg.type) {
      case "hello":
        this.agents = msg.agents;
        this.environments = msg.environments;
        this.settings = msg.settings;
        break;
      case "settings":
        this.settings = msg.settings;
        break;
      case "scene":
        this.scene = msg.scene;
        this.sceneVersion++;
        this.resetEpisodeData(-1);
        this.addLog("info", `environment loaded: ${msg.scene.environment} (${msg.scene.geoms.length} geoms)`);
        break;
      case "state":
        this.applyState(msg);
        for (const fn of this.frameListeners) fn(msg);
        break;
      case "episode_end": {
        const s = msg.summary;
        this.history = msg.history;
        this.addLog(
          s.status === "success" ? "success" : "warn",
          `episode ${s.id} (seed ${s.seed}, ${s.agent}): ${s.status} in ${s.time.toFixed(1)} s, ` +
            `${s.collisions} collisions`,
        );
        break;
      }
      case "error":
        this.addLog("error", msg.message);
        break;
    }
    this.changed();
  }

  private resetEpisodeData(episode: number): void {
    this.trajectory = [];
    this.trajectoryEpisode = episode;
    this.path = [];
    this.memoryMap = [];
    this.telemetry = [];
    this.lastCollisionCount = 0;
  }

  private applyState(s: StateMessage): void {
    if (s.episode.id !== this.trajectoryEpisode) {
      this.resetEpisodeData(s.episode.id);
      this.addLog("info", `episode ${s.episode.id} started (seed ${s.episode.seed}, goal ${s.episode.goal})`);
    }
    const last = this.trajectory[this.trajectory.length - 1];
    if (!last || Math.hypot(last[0] - s.robot.x, last[1] - s.robot.y) > 0.02) {
      this.trajectory.push([s.robot.x, s.robot.y]);
      if (this.trajectory.length > MAX_TRAJECTORY) this.trajectory.shift();
    }
    if (s.agent.path !== null) this.path = s.agent.path;
    if (s.agent.map !== null) this.memoryMap = s.agent.map;
    if (s.collision.count > this.lastCollisionCount) {
      const event = { simTime: s.sim_time, episode: s.episode.id, with: s.collision.last ?? "?" };
      this.collisions = [event, ...this.collisions].slice(0, 50);
      this.addLog("warn", `collision with ${event.with} at t=${s.sim_time.toFixed(1)} s`);
    }
    this.lastCollisionCount = s.collision.count;
    const minRange = s.ranges.length ? Math.min(...s.ranges) : 0;
    this.telemetry.push({ t: s.sim_time, speed: s.robot.speed, yawRate: s.robot.yaw_rate, minRange });
    if (this.telemetry.length > 300) this.telemetry.shift();
    this.latest = s;
  }
}
