import { createContext, useContext, useEffect, useMemo, useReducer } from "react";
import { LabConnection } from "../simulation/connection";
import { LabStore } from "../simulation/store";

export interface Lab {
  store: LabStore;
  connection: LabConnection;
}

export const LabContext = createContext<Lab | null>(null);

/** Create the store + WebSocket connection once for the app's lifetime. */
export function useLabConnection(): Lab {
  const lab = useMemo(() => {
    const store = new LabStore();
    return { store, connection: new LabConnection(store) };
  }, []);
  useEffect(() => {
    lab.connection.connect();
    return () => lab.connection.close();
  }, [lab]);
  return lab;
}

export function useLab(): Lab {
  const lab = useContext(LabContext);
  if (!lab) throw new Error("useLab must be used inside <LabContext.Provider>");
  return lab;
}

/**
 * Re-render when the store changes, at most every `intervalMs`. State frames arrive at ~30 Hz;
 * dashboard panels do not need to repaint that often.
 */
export function useLabState(intervalMs = 100): Lab["store"] {
  const { store } = useLab();
  const [, bump] = useReducer((x: number) => x + 1, 0);
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    let last = 0;
    const unsubscribe = store.subscribe(() => {
      const now = performance.now();
      if (now - last >= intervalMs) {
        last = now;
        bump();
      } else if (!timer) {
        timer = setTimeout(() => {
          timer = null;
          last = performance.now();
          bump();
        }, intervalMs - (now - last));
      }
    });
    return () => {
      unsubscribe();
      if (timer) clearTimeout(timer);
    };
  }, [store, intervalMs]);
  return store;
}
