import { Panel, Stat, fmt } from "../components/Panel";
import { useLabState } from "../hooks/useLab";

export function EpisodePanel() {
  const store = useLabState(150);
  const f = store.latest;
  const e = f?.episode;
  const progress = e ? Math.max(0, Math.min(1, 1 - e.goal_distance / Math.max(e.initial_goal_distance, 1e-6))) : 0;
  const tone = e?.status === "success" ? "good" : e?.status === "timeout" ? "bad" : "";
  return (
    <Panel title="Episode" extra={e && <span className={`pill ${tone}`}>{e.status}</span>}>
      <div className="stat-grid">
        <Stat label="episode" value={e ? `#${e.id}` : "—"} />
        <Stat label="seed" value={e?.seed ?? "—"} />
        <Stat label="goal" value={e?.goal.replace("target_", "") ?? "—"} />
        <Stat label="sim time" value={fmt(e?.time, 1)} unit="s" />
        <Stat label="steps" value={e?.step ?? "—"} />
        <Stat label="reward" value={fmt(e?.reward, 2)} />
        <Stat label="to goal" value={fmt(e?.goal_distance)} unit="m" />
        <Stat label="travelled" value={fmt(e?.distance_travelled)} unit="m" />
        <Stat label="RTF" value={fmt(f?.real_time_factor, 2)} unit="×" />
      </div>
      <div className="progress" title="progress towards the goal">
        <div className="progress-fill" style={{ width: `${(progress * 100).toFixed(1)}%` }} />
      </div>
    </Panel>
  );
}

export function CollisionPanel() {
  const store = useLabState(120);
  const c = store.latest?.collision;
  return (
    <Panel title="Collision monitor" extra={<span className={`pill ${c?.in_contact ? "bad" : "good"}`}>{c?.in_contact ? "CONTACT" : "clear"}</span>}>
      <div className="stat-grid two">
        <Stat label="this episode" value={c?.count ?? 0} tone={c && c.count > 0 ? "warn" : ""} />
        <Stat label="last contact" value={c?.last?.replace(/_/g, " ") ?? "—"} />
      </div>
      <ul className="events">
        {store.collisions.slice(0, 5).map((ev, i) => (
          <li key={i}>
            <span className="mono">ep {ev.episode} · t={ev.simTime.toFixed(1)}s</span> {ev.with.replace(/_/g, " ")}
          </li>
        ))}
        {store.collisions.length === 0 && <li className="muted">no collisions recorded</li>}
      </ul>
      {store.latest && store.latest.doors.length > 0 && (
        <>
          <h3>Facility doors</h3>
          {store.latest.doors.map((d) => (
            <div key={d.name} className="door">
              <span>{d.name.replace("door_", "door ")}</span>
              <div className="bar small"><div className="bar-fill plain" style={{ width: `${d.opening * 100}%` }} /></div>
              <span className="mono">{d.open ? "open" : "closed"}</span>
            </div>
          ))}
        </>
      )}
    </Panel>
  );
}

export function HistoryPanel() {
  const store = useLabState(300);
  const h = store.history;
  const wins = h.filter((x) => x.status === "success").length;
  return (
    <Panel title="Episode statistics" extra={<span className="tag">{h.length ? `${Math.round((100 * wins) / h.length)}% success · ${h.length} ep` : "no episodes yet"}</span>}>
      <table className="history">
        <thead>
          <tr><th>#</th><th>seed</th><th>agent</th><th>result</th><th>time</th><th>coll.</th><th>eff.</th></tr>
        </thead>
        <tbody>
          {[...h].reverse().slice(0, 12).map((x) => (
            <tr key={x.id}>
              <td>{x.id}</td>
              <td>{x.seed}</td>
              <td>{x.agent}</td>
              <td className={x.status === "success" ? "good" : "bad"}>{x.status}</td>
              <td>{x.time.toFixed(1)}s</td>
              <td>{x.collisions}</td>
              <td>{x.path_efficiency === null ? "—" : `${Math.round(x.path_efficiency * 100)}%`}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  );
}

export function EventLog() {
  const store = useLabState(250);
  return (
    <Panel title="Event log">
      <ul className="log">
        {store.log.slice(0, 60).map((l) => (
          <li key={l.id} className={l.level}>
            <span className="mono muted">{l.time}</span> {l.text}
          </li>
        ))}
      </ul>
    </Panel>
  );
}
