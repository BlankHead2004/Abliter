import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// In development the API runs separately on :8000; in production the API serves frontend/dist itself.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
  test: { environment: "node" },
});
