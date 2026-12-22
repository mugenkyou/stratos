import { defineConfig } from "vite";
import { resolve } from "path";

export default defineConfig({
  root: ".",
  publicDir: "public",
  server: {
    port: 5173,
    proxy: {
      "/ws": { target: "ws://localhost:8000", ws: true },
      "/api": "http://localhost:8000",
    },
  },
  build: {
    outDir: "../../stratos/server/static",    // served by stratos.server.dashboard
    emptyOutDir: true,
    rollupOptions: {
      input: {
        main: resolve(__dirname, "index.html"),
        analysis: resolve(__dirname, "analysis.html"),
        decision: resolve(__dirname, "decision.html"),
      },
    },
  },
});
