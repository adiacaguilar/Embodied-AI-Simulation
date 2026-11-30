// WebSocket connection with automatic reconnect. Same-origin "/ws": in development Vite proxies
// it to the backend, in production the backend serves the UI itself.
import type { ClientCommand, ServerMessage } from "../types/messages";
import type { LabStore } from "./store";

export class LabConnection {
  private ws: WebSocket | null = null;
  private retry = 0;
  private closed = false;
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    private readonly store: LabStore,
    private readonly url = defaultUrl(),
  ) {}

  connect(): void {
    this.closed = false;
    this.store.setConnection("connecting");
    const ws = new WebSocket(this.url);
    this.ws = ws;
    ws.onopen = () => {
      this.retry = 0;
      this.store.setConnection("open");
    };
    ws.onmessage = (ev: MessageEvent<string>) => {
      try {
        this.store.apply(JSON.parse(ev.data) as ServerMessage);
      } catch (err) {
        console.error("bad message", err);
      }
    };
    ws.onclose = () => {
      this.ws = null;
      this.store.setConnection("closed");
      if (!this.closed) {
        const delay = Math.min(5000, 500 * 2 ** this.retry++);
        this.timer = setTimeout(() => this.connect(), delay);
      }
    };
  }

  send(cmd: ClientCommand): void {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(cmd));
  }

  close(): void {
    this.closed = true;
    if (this.timer) clearTimeout(this.timer);
    this.ws?.close();
  }
}

function defaultUrl(): string {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.host}/ws`;
}
