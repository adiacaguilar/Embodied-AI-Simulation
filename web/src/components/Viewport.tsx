import { useEffect, useRef, useState } from "react";
import { useLab } from "../hooks/useLab";
import { LabRenderer, type CameraMode, type Overlays } from "../simulation/labRenderer";

interface Props {
  overlays: Overlays;
}

/** The interactive 3-D view. Updated imperatively from streamed physics frames. */
export function Viewport({ overlays }: Props) {
  const { store } = useLab();
  const host = useRef<HTMLDivElement>(null);
  const renderer = useRef<LabRenderer | null>(null);
  const [camera, setCamera] = useState<CameraMode>("orbit");

  useEffect(() => {
    if (!host.current) return;
    const r = new LabRenderer(host.current);
    renderer.current = r;
    let sceneVersion = -1;
    let path: unknown = null;
    let memory: unknown = null;
    const sync = () => {
      if (store.scene && store.sceneVersion !== sceneVersion) {
        sceneVersion = store.sceneVersion;
        r.setScene(store.scene);
      }
    };
    sync();
    const offStore = store.subscribe(sync);
    const offFrame = store.onFrame((frame) => {
      sync();
      r.setFrame(frame);
      r.setTrajectory(store.trajectory);
      if (store.path !== path) {
        path = store.path;
        r.setPath(store.path);
      }
      if (store.memoryMap !== memory) {
        memory = store.memoryMap;
        r.setMemory(store.memoryMap);
      }
    });
    return () => {
      offStore();
      offFrame();
      r.dispose();
      renderer.current = null;
    };
  }, [store]);

  useEffect(() => {
    if (renderer.current) renderer.current.overlays = overlays;
  }, [overlays]);

  const choose = (mode: CameraMode) => {
    setCamera(mode);
    renderer.current?.setCameraMode(mode);
  };

  return (
    <div className="viewport" ref={host} data-testid="viewport">
      <div className="viewport-toolbar">
        {(["orbit", "follow", "top"] as const).map((m) => (
          <button key={m} className={camera === m ? "active" : ""} onClick={() => choose(m)}>
            {m === "orbit" ? "Orbit" : m === "follow" ? "Follow robot" : "Top-down"}
          </button>
        ))}
      </div>
      <div className="viewport-hint">drag: orbit · right-drag: pan · wheel: zoom</div>
    </div>
  );
}
