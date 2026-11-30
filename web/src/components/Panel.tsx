import type { ReactNode } from "react";

export function Panel({ title, extra, children }: { title: string; extra?: ReactNode; children: ReactNode }) {
  return (
    <section className="panel">
      <header className="panel-header">
        <h2>{title}</h2>
        {extra}
      </header>
      <div className="panel-body">{children}</div>
    </section>
  );
}

export function Stat({ label, value, unit, tone }: { label: string; value: ReactNode; unit?: string; tone?: string }) {
  return (
    <div className={`stat ${tone ?? ""}`}>
      <span className="stat-label">{label}</span>
      <span className="stat-value">
        {value}
        {unit && <span className="stat-unit">{unit}</span>}
      </span>
    </div>
  );
}

export function Sparkline({ values, min, max, color = "#35d0ff", height = 34 }: {
  values: number[];
  min?: number;
  max?: number;
  color?: string;
  height?: number;
}) {
  const w = 240;
  if (values.length < 2) return <svg className="sparkline" viewBox={`0 0 ${w} ${height}`} />;
  const lo = min ?? Math.min(...values);
  const hi = max ?? Math.max(...values);
  const span = hi - lo || 1;
  const pts = values
    .map((v, i) => `${((i / (values.length - 1)) * w).toFixed(1)},${(height - ((v - lo) / span) * (height - 4) - 2).toFixed(1)}`)
    .join(" ");
  return (
    <svg className="sparkline" viewBox={`0 0 ${w} ${height}`} preserveAspectRatio="none">
      {lo < 0 && hi > 0 && (
        <line x1="0" x2={w} y1={height - ((0 - lo) / span) * (height - 4) - 2} y2={height - ((0 - lo) / span) * (height - 4) - 2} className="zero" />
      )}
      <polyline points={pts} fill="none" stroke={color} strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

export const fmt = (v: number | undefined | null, digits = 2) =>
  v === undefined || v === null || Number.isNaN(v) ? "—" : v.toFixed(digits);
