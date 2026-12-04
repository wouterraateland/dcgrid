// Runs the npm tests (test/api.test.mjs, unchanged) in installed browsers on macOS: serves this
// package, opens test/browser/index.html in each browser with a fresh profile, and prints the
// results each page posts back. Build the package first (npm run build).
//   node scripts/browser-test.mjs [--realtime] [chrome] [safari] [firefox] [edge]   (default: all four)
// --realtime opens test/browser/realtime.html instead: frame times of the real-time profile.
import { createServer } from "node:http";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, normalize, extname, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { spawn } from "node:child_process";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const TIMEOUT_MS = 20 * 60 * 1000;
const TYPES = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };

// Each browser: how to open a URL in a new instance with a throwaway profile (Safari has no profiles)
const BROWSERS = {
  chrome: { name: "Google Chrome", args: (url, profile) => ["-na", "Google Chrome", "--args", `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check", url] },
  edge: { name: "Microsoft Edge", args: (url, profile) => ["-na", "Microsoft Edge", "--args", `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check", url] },
  firefox: { name: "Firefox", args: (url, profile) => ["-na", "Firefox", "--args", "-new-instance", "-profile", profile, "-no-remote", url] },
  safari: { name: "Safari", args: (url) => ["-a", "Safari", url] },
};

let pending = null, currentRun = null;
const server = createServer(async (req, res) => {
  if (req.method === "POST" && req.url === "/result") {
    let body = "";
    for await (const chunk of req) body += chunk;
    res.end("ok");
    // Only the current run's page: one that reports after its timeout is not another browser's
    const result = JSON.parse(body);
    if (result.run === currentRun) pending?.(result);
    return;
  }
  const path = normalize(decodeURIComponent(new URL(req.url, "http://x").pathname)).replace(/^(\.\.[/\\])+/, "");
  try {
    const data = await readFile(join(root, path));
    res.writeHead(200, { "content-type": TYPES[extname(path)] ?? "application/octet-stream", "cache-control": "no-store" });
    res.end(data);
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const port = server.address().port;

const args = process.argv.slice(2);
const realtime = args.includes("--realtime");
const page = realtime ? "realtime.html" : "index.html";
const names = args.filter((a) => a !== "--realtime").length ? args.filter((a) => a !== "--realtime") : Object.keys(BROWSERS);
const summary = [];
for (const key of names) {
  const browser = BROWSERS[key];
  if (!browser) throw new Error(`Unknown browser ${key} (${Object.keys(BROWSERS).join(", ")})`);
  const profile = await mkdtemp(join(tmpdir(), `dcgrid-${key}-`));
  currentRun = `${key}-${Date.now()}`;
  const url = `http://localhost:${port}/test/browser/${page}?report&run=${currentRun}`;
  console.log(`\n## ${browser.name}\n`);
  const result = new Promise((resolve) => {
    pending = resolve;
    setTimeout(() => resolve({ error: `no result within ${TIMEOUT_MS / 60000} minutes` }), TIMEOUT_MS);
  });
  spawn("open", browser.args(url, profile), { stdio: "inherit" });
  const r = await result;
  pending = null;
  if (r.userAgent) console.log(r.userAgent);
  if (r.error) {
    console.log(`Could not run: ${r.error}`);
    summary.push({ browser: browser.name, passed: 0, total: 0, note: r.error });
  } else if (r.frames) {
    console.log(`onSubmittedWorkDone after an empty submit: ${r.workDoneMs} ms`);
    for (const f of r.frames) {
      const fps = Object.entries(f.fps).map(([policy, [renders, steps]]) => `${policy}: ${renders}/${steps}`).join(", ");
      console.log(`${f.ms.toFixed(2).padStart(7)} ms per frame  ${f.name} (domain ${f.size.join("×")})\n         per second on animation frames, renders/steps (by renders/steps allowed in flight): ${fps}`);
    }
    summary.push({ browser: browser.name, passed: r.frames.length, total: r.frames.length, note: "" });
  } else {
    for (const t of r.results) console.log(`${t.ok ? "ok  " : "FAIL"} ${t.name} (${t.ms} ms)${t.error ? `\n     ${t.error}` : ""}`);
    const passed = r.results.filter((t) => t.ok).length;
    summary.push({ browser: browser.name, passed, total: r.results.length, note: r.userAgent ?? "" });
  }
  // Quit the instance this run started (found by its profile); Safari's window stays
  if (key !== "safari") spawn("pkill", ["-f", profile]);
  await new Promise((r) => setTimeout(r, 1000));
  await rm(profile, { recursive: true, force: true }).catch(() => {});
}
console.log(realtime ? "\n| Browser | Configurations run |\n|---|---|" : "\n| Browser | Passed |\n|---|---|");
for (const s of summary) console.log(`| ${s.browser} | ${s.passed} of ${s.total}${s.total ? "" : ` (${s.note})`} |`);
server.close();
process.exit(summary.every((s) => s.total && s.passed === s.total) ? 0 : 1);
