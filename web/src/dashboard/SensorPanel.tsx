import { useEffect, useRef } from "react";
import { Panel, Sparkline, fmt } from "../components/Panel";
import { useLabState } from "../hooks/useLab";

/** Polar plot of the proximity sensors in the robot frame (forward = up). */
export function SensorPanel() {
  const store = useLabState(80);
  const canvas = useRef<HTMLCanvasElement>(null);
  const scene = store.scene;
  const ranges = store.latest?.ranges;

  useEffect(() => {
    const c = canvas.current;
    if (!c || !scene) return;
    const ctx = c.getContext("2d")!;
    const dpr = window.devicePixelRatio || 1;
    const size = c.clientWidth;
    c.width = c.height = size * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const cx = size / 2;
    const cy = size / 2;
    const max = scene.sensors.max_range;
    const scale = (size / 2 - 10) / max;
    ctx.clearRect(0, 0, size, size);
    ctx.strokeStyle = "rgba(140,160,190,0.25)";
    ctx.fillStyle = "rgba(140,160,190,0.7)";
    ctx.font = "10px ui-monospace, monospace";
    for (let m = 1; m <= max; m++) {
      ctx.beginPath();
      ctx.arc(cx, cy, m * scale, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.fillText(`${m}m`, cx + 3, cy - m * scale + 10);
    }
    // Robot footprint (0.4 x 0.3 m), facing up.
    ctx.fillStyle = "#f58c1f";
    ctx.fillRect(cx - 0.15 * scale, cy - 0.2 * scale, 0.3 * scale, 0.4 * scale);
    scene.sensors.angles.forEach((a, i) => {
      const d = ranges?.[i] ?? max;
      // robot frame: x forward (screen up), y left (screen left)
      const x = cx - Math.sin(a) * d * scale;
      const y = cy - Math.cos(a) * d * scale;
      const t = Math.min(1, d / max);
      ctx.strokeStyle = `hsl(${180 * t}, 90%, 55%)`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(x, y);
      ctx.stroke();
      if (d < max * 0.999) {
        ctx.fillStyle = "#ff5050";
        ctx.beginPath();
        ctx.arc(x, y, 3.5, 0, 2 * Math.PI);
        ctx.fill();
      }
    });
  }, [scene, ranges]);

  const min = ranges?.length ? Math.min(...ranges) : undefined;
  return (
    <Panel title="Proximity sensors" extra={<span className="tag">{scene?.sensors.angles.length ?? 0} rangefinders</span>}>
      <canvas ref={canvas} className="polar" />
      <div className="kv mono">
        <span>nearest obstacle</span>
        <span className={min !== undefined && min < 0.5 ? "danger" : ""}>{fmt(min)} m</span>
        <span>max range</span>
        <span>{fmt(scene?.sensors.max_range, 1)} m</span>
      </div>
      <Sparkline values={store.telemetry.map((p) => p.minRange)} min={0} max={scene?.sensors.max_range ?? 5} color="#ff7a59" />
    </Panel>
  );
}
