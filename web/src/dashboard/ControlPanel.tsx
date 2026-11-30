import { useState } from "react";
import { Panel } from "../components/Panel";
import { useKeyboardDrive } from "../hooks/useKeyboardDrive";
import { useLab, useLabState } from "../hooks/useLab";
import type { Overlays } from "../simulation/labRenderer";

const SPEEDS = [0.25, 0.5, 1, 2, 4, 8];

interface Props {
  overlays: Overlays;
  onOverlays: (o: Overlays) => void;
}

export function ControlPanel({ overlays, onOverlays }: Props) {
  const { connection } = useLab();
  const store = useLabState(150);
  const s = store.settings;
  const [seed, setSeed] = useState("");
  const manual = s?.mode === "manual";
  const pad = useKeyboardDrive(connection, manual);
  const send = connection.send.bind(connection);
  const disabled = !s || store.connection !== "open";
  const agent = store.agents.find((a) => a.name === s?.agent);
  const env = store.environments.find((e) => e.name === s?.environment);

  return (
    <>
      <Panel title="Simulation">
        <div className="button-row">
          {s?.running ? (
            <button className="primary" disabled={disabled} onClick={() => send({ type: "pause" })}>
              ❚❚ Pause
            </button>
          ) : (
            <button className="primary" disabled={disabled} onClick={() => send({ type: "start" })}>
              ▶ Start
            </button>
          )}
          <button disabled={disabled || s?.running} onClick={() => send({ type: "step" })} title="advance one control step">
            Step
          </button>
          <button disabled={disabled} onClick={() => send({ type: "reset" })} title="restart the episode with the same seed">
            ↺ Reset
          </button>
        </div>
        <label className="field">
          <span>Seed</span>
          <div className="inline">
            <input
              type="number"
              min={0}
              placeholder={String(s?.seed ?? 0)}
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
            />
            <button
              disabled={disabled}
              onClick={() => {
                const v = seed === "" ? Math.floor(Math.random() * 100000) : Math.max(0, Math.floor(Number(seed)));
                send({ type: "reset", seed: v });
                setSeed("");
              }}
            >
              {seed === "" ? "Random seed" : "Apply"}
            </button>
          </div>
        </label>
        <label className="field">
          <span>Speed · {s?.speed ?? 1}×</span>
          <div className="segmented">
            {SPEEDS.map((v) => (
              <button key={v} className={s?.speed === v ? "active" : ""} disabled={disabled} onClick={() => send({ type: "set_speed", speed: v })}>
                {v}×
              </button>
            ))}
          </div>
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={s?.auto_reset ?? true}
            disabled={disabled}
            onChange={(e) => send({ type: "set_auto_reset", enabled: e.target.checked })}
          />
          Auto-advance to next seed when an episode ends
        </label>
        <div className="meta">
          physics dt {s ? (s.timestep * 1000).toFixed(1) : "—"} ms · control {s?.control_hz ?? "—"} Hz · stream {s?.stream_hz ?? "—"} Hz
        </div>
      </Panel>

      <Panel title="Control mode">
        <div className="segmented wide">
          <button className={!manual ? "active" : ""} disabled={disabled} onClick={() => send({ type: "set_mode", mode: "autonomous" })}>
            Autonomous
          </button>
          <button className={manual ? "active" : ""} disabled={disabled} onClick={() => send({ type: "set_mode", mode: "manual" })}>
            Manual
          </button>
        </div>
        {manual ? (
          <div className="teleop">
            <p>Drive with <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> or arrow keys.</p>
            <div className="dpad">
              {[
                ["", "KeyW", ""],
                ["KeyA", "KeyS", "KeyD"],
              ].map((row, i) => (
                <div key={i} className="dpad-row">
                  {row.map((code, j) =>
                    code ? (
                      <button
                        key={j}
                        onPointerDown={() => pad.press(code)}
                        onPointerUp={() => pad.release(code)}
                        onPointerLeave={() => pad.release(code)}
                      >
                        {{ KeyW: "▲", KeyA: "◀", KeyS: "▼", KeyD: "▶" }[code]}
                      </button>
                    ) : (
                      <span key={j} />
                    ),
                  )}
                </div>
              ))}
            </div>
          </div>
        ) : (
          <label className="field">
            <span>Agent</span>
            <select value={s?.agent ?? ""} disabled={disabled} onChange={(e) => send({ type: "set_agent", agent: e.target.value })}>
              {store.agents.map((a) => (
                <option key={a.name} value={a.name}>{a.name}</option>
              ))}
            </select>
            <small>{agent?.description}</small>
          </label>
        )}
      </Panel>

      <Panel title="Environment">
        <label className="field">
          <select value={s?.environment ?? ""} disabled={disabled} onChange={(e) => send({ type: "set_environment", environment: e.target.value })}>
            {store.environments.map((e) => (
              <option key={e.name} value={e.name}>{e.name}</option>
            ))}
          </select>
          <small>{env?.description}</small>
        </label>
      </Panel>

      <Panel title="Visualization">
        {(
          [
            ["rays", "Proximity sensor rays"],
            ["trajectory", "Trajectory"],
            ["path", "Planned path"],
            ["memory", "Agent memory map"],
          ] as const
        ).map(([key, label]) => (
          <label key={key} className="check">
            <input type="checkbox" checked={overlays[key]} onChange={(e) => onOverlays({ ...overlays, [key]: e.target.checked })} />
            {label}
          </label>
        ))}
      </Panel>
    </>
  );
}
