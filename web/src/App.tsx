import { useState } from "react";
import { Viewport } from "./components/Viewport";
import { ControlPanel } from "./dashboard/ControlPanel";
import { CollisionPanel, EpisodePanel, EventLog, HistoryPanel } from "./dashboard/EpisodePanel";
import { SensorPanel } from "./dashboard/SensorPanel";
import { TelemetryPanel } from "./dashboard/TelemetryPanel";
import { LabContext, useLabConnection, useLabState } from "./hooks/useLab";
import type { Overlays } from "./simulation/labRenderer";

function Header() {
  const store = useLabState(200);
  const f = store.latest;
  const s = store.settings;
  return (
    <header className="topbar">
      <div className="brand">
        <span className="logo" />
        <div>
          <h1>Embodied AI Lab</h1>
          <span className="subtitle">MuJoCo rigid-body simulation · differential-drive robot</span>
        </div>
      </div>
      <div className="topbar-status">
        <span className={`pill ${store.connection === "open" ? "good" : "bad"}`}>
          {store.connection === "open" ? "● live" : store.connection}
        </span>
        <span className="pill">{s?.environment ?? "—"}</span>
        <span className="pill">{s?.mode === "manual" ? "manual" : s?.agent ?? "—"}</span>
        <span className="pill mono">t = {f ? f.sim_time.toFixed(1) : "—"} s</span>
        <span className="pill mono">{f ? `${f.real_time_factor.toFixed(2)}× real time` : "—"}</span>
        <span className={`pill ${s?.running ? "good" : ""}`}>{s?.running ? "running" : "paused"}</span>
      </div>
    </header>
  );
}

export function App() {
  const lab = useLabConnection();
  const [overlays, setOverlays] = useState<Overlays>({ rays: true, trajectory: true, path: true, memory: false });
  return (
    <LabContext.Provider value={lab}>
      <div className="app">
        <Header />
        <aside className="sidebar left">
          <ControlPanel overlays={overlays} onOverlays={setOverlays} />
          <EventLog />
        </aside>
        <main className="center">
          <Viewport overlays={overlays} />
          <div className="below">
            <EpisodePanel />
            <HistoryPanel />
          </div>
        </main>
        <aside className="sidebar right">
          <TelemetryPanel />
          <SensorPanel />
          <CollisionPanel />
        </aside>
      </div>
    </LabContext.Provider>
  );
}
