import { defineConfig } from "vite";

export default defineConfig({
  // dcgrid loads dcgrid.wasm from next to its own module; pre-bundling would move it away
  optimizeDeps: { exclude: ["dcgrid"] },
  // Every browser with WebGPU supports top-level await
  build: { target: "es2022" },
  // Only because this example links dcgrid from ../../js; an installed package needs no such line
  server: { fs: { allow: ["../.."] } },
});
