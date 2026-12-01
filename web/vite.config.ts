import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  // The dcgrid package is linked from ../js, outside this folder
  server: { port: 5173, fs: { allow: [".."] } },
  // dcgrid loads dcgrid.wasm next to its glue code (new URL(..., import.meta.url)); pre-bundling
  // would move the glue away from it
  optimizeDeps: { exclude: ["dcgrid"] },
});
