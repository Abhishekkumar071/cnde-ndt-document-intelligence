import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

// In development the UI calls relative /api/... URLs and Vite proxies them to FastAPI,
// so the browser sees a single origin (no CORS setup needed for local use).
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  return {
    plugins: [react()],
    server: {
      port: 5173,
      proxy: {
        "/api": { target: env.VITE_BACKEND_URL || "http://127.0.0.1:8000", changeOrigin: true },
      },
    },
  };
});
