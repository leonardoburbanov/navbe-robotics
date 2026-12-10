import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, URL } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

const MODELS_DIR = path.resolve(fileURLToPath(new URL("../Simulation", import.meta.url)));

/** Serve every robot under Simulation/ at /models without copying STL meshes into web/public. */
function serveRobotModels(): Plugin {
  const middleware = (req: { url?: string }, res: { statusCode: number; setHeader: (k: string, v: string) => void; end: (b?: Buffer | string) => void }, next: () => void) => {
    if (!req.url?.startsWith("/models/")) return next();
    const rel = decodeURIComponent(req.url.slice("/models/".length).split("?")[0]);
    const full = path.resolve(MODELS_DIR, rel);
    if (!full.startsWith(MODELS_DIR + path.sep) || !fs.existsSync(full) || !fs.statSync(full).isFile()) {
      res.statusCode = 404;
      res.end("Not found");
      return;
    }
    const ext = path.extname(full).toLowerCase();
    res.setHeader(
      "Content-Type",
      ext === ".urdf" || ext === ".xml" ? "application/xml; charset=utf-8" : "application/octet-stream",
    );
    res.end(fs.readFileSync(full));
  };

  return {
    name: "serve-robot-models",
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), serveRobotModels()],
  resolve: {
    alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
  },
  server: {
    port: 5173,
    proxy: {
      "/ws": { target: "ws://127.0.0.1:8765", ws: true },
      "/state": { target: "http://127.0.0.1:8765" },
    },
  },
});
