import { useEffect, useRef } from "react";
import type { LabConnection } from "../simulation/connection";

const KEYS: Record<string, [number, number]> = {
  KeyW: [1, 0],
  ArrowUp: [1, 0],
  KeyS: [-1, 0],
  ArrowDown: [-1, 0],
  KeyA: [0, 1],
  ArrowLeft: [0, 1],
  KeyD: [0, -1],
  ArrowRight: [0, -1],
};

/**
 * Tele-operation: while enabled, held WASD/arrow keys (or the on-screen pad, via `press`) are
 * sent as `manual` commands at 10 Hz. The backend stops the robot if commands stop arriving.
 */
export function useKeyboardDrive(connection: LabConnection, enabled: boolean) {
  const held = useRef(new Set<string>());

  useEffect(() => {
    if (!enabled) return;
    const target = (e: KeyboardEvent) =>
      e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement;
    const down = (e: KeyboardEvent) => {
      if (KEYS[e.code] && !target(e)) {
        held.current.add(e.code);
        e.preventDefault();
      }
    };
    const up = (e: KeyboardEvent) => held.current.delete(e.code);
    const blur = () => held.current.clear();
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", blur);
    const timer = setInterval(() => {
      let linear = 0;
      let angular = 0;
      for (const k of held.current) {
        const [l, a] = KEYS[k] ?? [0, 0];
        linear += l;
        angular += a;
      }
      linear = Math.max(-1, Math.min(1, linear)) * (linear < 0 ? 0.5 : 0.8);
      angular = Math.max(-1, Math.min(1, angular)) * 0.7;
      connection.send({ type: "manual", linear, angular });
    }, 100);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", blur);
      clearInterval(timer);
      held.current.clear();
    };
  }, [connection, enabled]);

  return {
    press: (code: string) => held.current.add(code),
    release: (code: string) => held.current.delete(code),
  };
}
