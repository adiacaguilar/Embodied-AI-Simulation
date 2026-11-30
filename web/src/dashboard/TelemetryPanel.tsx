import { Panel, Sparkline, Stat, fmt } from "../components/Panel";
import { useLabState } from "../hooks/useLab";

const deg = (rad: number) => (rad * 180) / Math.PI;

function WheelBar({ label, speed, target, torque, max }: { label: string; speed: number; target: number; torque: number; max: number }) {
  const pct = (v: number) => `${50 + (50 * Math.max(-max, Math.min(max, v))) / max}%`;
  return (
    <div className="wheel">
      <div className="wheel-head">
        <span>{label}</span>
        <span className="mono">{fmt(speed, 1)} / {fmt(target, 1)} rad/s · {fmt(torque, 2)} N·m</span>
      </div>
      <div className="bar">
        <div className="bar-mid" />
        <div className="bar-fill" style={{ left: speed >= 0 ? "50%" : pct(speed), right: speed >= 0 ? `calc(100% - ${pct(speed)})` : "50%" }} />
        <div className="bar-target" style={{ left: pct(target) }} />
      </div>
    </div>
  );
}

export function TelemetryPanel() {
  const store = useLabState(100);
  const f = store.latest;
  const r = f?.robot;
  const series = store.telemetry;
  return (
    <Panel title="Robot telemetry" extra={<span className="tag">MuJoCo ground truth</span>}>
      <div className="stat-grid">
        <Stat label="x" value={fmt(r?.x)} unit="m" />
        <Stat label="y" value={fmt(r?.y)} unit="m" />
        <Stat label="heading" value={r ? fmt(deg(r.yaw), 0) : "—"} unit="°" />
        <Stat label="speed" value={fmt(r?.speed)} unit="m/s" />
        <Stat label="yaw rate" value={fmt(r?.yaw_rate)} unit="rad/s" />
        <Stat label="tilt" value={r ? fmt(deg(r.tilt), 1) : "—"} unit="°" />
      </div>
      <h3>Wheel actuators</h3>
      <WheelBar label="Left" speed={r?.wheel_speed[0] ?? 0} target={r?.wheel_target[0] ?? 0} torque={r?.wheel_torque[0] ?? 0} max={12} />
      <WheelBar label="Right" speed={r?.wheel_speed[1] ?? 0} target={r?.wheel_target[1] ?? 0} torque={r?.wheel_torque[1] ?? 0} max={12} />
      <div className="kv mono">
        <span>encoders</span>
        <span>{r ? `${fmt(r.encoders[0], 1)} / ${fmt(r.encoders[1], 1)} rad` : "—"}</span>
        <span>gyro</span>
        <span>{r ? r.gyro.map((v) => fmt(v, 2)).join(", ") : "—"} rad/s</span>
        <span>accel</span>
        <span>{r ? r.accel.map((v) => fmt(v, 1)).join(", ") : "—"} m/s²</span>
      </div>
      <h3>Forward speed</h3>
      <Sparkline values={series.map((p) => p.speed)} min={-0.3} max={0.8} />
      <h3>Agent</h3>
      <div className="kv mono">
        <span>controller</span>
        <span>{f?.agent.name ?? "—"} · {f?.agent.mode ?? "—"}</span>
        <span>command</span>
        <span>v {fmt(f?.agent.v)} m/s · ω {fmt(f?.agent.omega)} rad/s</span>
        {f &&
          Object.entries(f.agent.details).map(([k, v]) => [
            <span key={`${k}k`}>{k.replace("_", " ")}</span>,
            <span key={`${k}v`}>{typeof v === "number" ? fmt(v, 3) : v}</span>,
          ])}
      </div>
    </Panel>
  );
}
