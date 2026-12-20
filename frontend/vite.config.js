import { defineConfig } from "vite";
import { functionAtlas } from "./scripts/atlas-assets.mjs";
export default defineConfig({
  plugins: [functionAtlas()],
  clearScreen: false,
  server: { port: 5173, strictPort: true, watch: { ignored: ["**/src-tauri/**"] } },
  envPrefix: ["VITE_", "TAURI_ENV_"],
  build: { target: "es2022", sourcemap: true },
});
