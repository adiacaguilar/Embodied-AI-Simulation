import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The backend (uv run embodied-lab dev) listens on LAB_API_PORT (default 8765); the browser only
// ever talks to this dev server on :3000, which proxies the REST API and the WebSocket.
const apiPort = process.env.LAB_API_PORT ?? "8765";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      "/api": { target: `http://127.0.0.1:${apiPort}`, changeOrigin: true },
      "/ws": { target: `ws://127.0.0.1:${apiPort}`, ws: true },
    },
  },
  preview: { port: 3000 },
  build: { chunkSizeWarningLimit: 1200 },
});
