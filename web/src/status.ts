// The loading screen (index.html #loading) and the error dialog (#error): what the demo is doing while
// it starts, and what went wrong, in words a visitor can act on.

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

// ------------------------------------------------------------------ loading

export type Stage = "download" | "gpu" | "build" | "render";

const STAGES: Stage[] = ["download", "gpu", "build", "render"];

/** Seconds after which the build step explains that phones are slow here. */
const SLOW_BUILD = 8;

export class Loading {
  private readonly root = $("loading");
  private readonly bar = $("loading-bar");
  private readonly hint = $("loading-hint");
  private readonly started = new Map<Stage, number>();
  private readonly done = new Set<Stage>();
  private downloadFraction = 0;
  private buildFraction = 0;
  private timer = 0;

  constructor() {
    this.root.hidden = false;
    this.timer = window.setInterval(() => this.tick(), 250);
  }

  /** Marks a stage as running (stages before it as done). */
  start(stage: Stage) {
    for (const s of STAGES.slice(0, STAGES.indexOf(stage))) this.finish(s);
    if (!this.started.has(stage)) this.started.set(stage, performance.now());
    this.row(stage).dataset.state = "active";
    this.update();
  }

  finish(stage: Stage) {
    if (this.done.has(stage)) return;
    this.done.add(stage);
    const row = this.row(stage);
    row.dataset.state = "done";
    const t0 = this.started.get(stage);
    this.detail(stage, t0 === undefined ? "" : formatSeconds((performance.now() - t0) / 1000));
    this.update();
  }

  /** Download progress: bytes received of `total` (0 when unknown). */
  downloaded(received: number, total: number) {
    const mb = (n: number) => (n / 1e6).toFixed(1);
    this.downloadFraction = total > 0 ? Math.min(1, received / total) : 0;
    this.detail("download", total > 0 ? `${Math.round(this.downloadFraction * 100)}%` : `${mb(received)} MB`);
    this.update();
  }

  /** Build progress (0 to 1) and what is being built, while the first scene builds. */
  buildProgress(fraction: number, label: string) {
    this.buildFraction = Math.min(1, Math.max(0, fraction));
    this.row("build").querySelector(".label")!.textContent = label;
    this.update();
  }

  /** Whether the loading screen is up (it is only shown for the first start). */
  get visible() {
    return !this.root.hidden;
  }

  hide() {
    for (const s of STAGES) this.finish(s);
    clearInterval(this.timer);
    this.root.dataset.state = "done";
    // Let the fade-out finish before removing it from the accessibility tree
    window.setTimeout(() => (this.root.hidden = true), 400);
  }

  /** Stops the clock and leaves the screen to the error dialog. */
  fail() {
    clearInterval(this.timer);
    this.root.hidden = true;
  }

  private row(stage: Stage) {
    return this.root.querySelector<HTMLElement>(`[data-stage="${stage}"]`)!;
  }

  private detail(stage: Stage, text: string) {
    this.row(stage).querySelector(".detail")!.textContent = text;
  }

  /** The bar: each stage's share of a typical start, the download by its bytes. */
  private update() {
    const WEIGHTS: Record<Stage, number> = { download: 0.2, gpu: 0.05, build: 0.7, render: 0.05 };
    let fraction = 0;
    for (const s of STAGES) {
      if (this.done.has(s)) fraction += WEIGHTS[s];
      else if (s === "download") fraction += WEIGHTS[s] * this.downloadFraction;
      else if (s === "build") fraction += WEIGHTS[s] * this.buildFraction;
    }
    this.bar.style.setProperty("--progress", String(fraction));
    this.bar.setAttribute("aria-valuenow", String(Math.round(fraction * 100)));
  }

  /** Elapsed seconds on the running steps, and a note when the build takes long. */
  private tick() {
    const now = performance.now();
    for (const [stage, t0] of this.started) {
      if (this.done.has(stage) || stage === "download") continue;
      this.detail(stage, formatSeconds((now - t0) / 1000));
    }
    const build = this.started.get("build");
    this.hint.hidden = !(build !== undefined && !this.done.has("build") && (now - build) / 1000 > SLOW_BUILD);
  }
}

const formatSeconds = (s: number) => (s < 10 ? `${s.toFixed(1)} s` : `${Math.round(s)} s`);

// ------------------------------------------------------------------ errors

export interface ErrorAction {
  label: string;
  run: () => void;
}

interface Explanation {
  title: string;
  /** What happened and what to do, one paragraph each. */
  body: string[];
  /** Offer a smaller grid (the error is about memory or size). */
  smaller?: boolean;
  /** The demo can keep running after this (the dialog can be closed). */
  recoverable?: boolean;
}

const ua = navigator.userAgent;
const isIOS = /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
const isSafari = /Safari\//.test(ua) && !/Chrome\/|CriOS\/|FxiOS\/|EdgiOS\//.test(ua);
const iosVersion = (() => {
  const m = /OS (\d+)[._](\d+)/.exec(ua);
  return m ? Number(m[1]) : 0;
})();

/** Turns what was thrown into a title and advice for this browser. */
export function explain(e: unknown, phase: "start" | "run"): Explanation {
  const message = e instanceof Error ? e.message : String(e);
  const code = (e as { code?: string } | null)?.code;
  const name = (e as { name?: string } | null)?.name;

  if (/WebGPU is not available/.test(message)) {
    const body = ["This demo runs the simulation on your graphics card with WebGPU, which this browser does not offer."];
    if (isIOS) {
      // Safari's version follows iOS's; WebGPU is on by default from 26
      body.push(
        iosVersion && iosVersion < 26
          ? `WebGPU comes with iOS 26 and later (this device runs iOS ${iosVersion}). Update in Settings › General › Software Update, then open this page again. On iOS 18 you can turn it on under Settings › Apps › Safari › Advanced › Feature Flags › WebGPU.`
          : "Update iOS in Settings › General › Software Update, or check that WebGPU is on under Settings › Apps › Safari › Advanced › Feature Flags.",
      );
    } else {
      body.push("Open the page in a recent Chrome or Edge (113 or later), Safari 26 or later, or Firefox 141 or later on Windows.");
    }
    return { title: "This browser has no WebGPU", body };
  }
  if (/No WebGPU adapter found/.test(message)) {
    return {
      title: "No usable graphics card",
      body: [
        "The browser supports WebGPU but did not give the page a graphics adapter. This happens when hardware acceleration is turned off, or when the browser blocks this graphics card or driver.",
        "Turn on hardware acceleration in the browser's settings, update the graphics driver, or try another browser.",
      ],
    };
  }
  if (name === "OperationError" && /requestDevice|limit/i.test(message)) {
    return {
      title: "The graphics card refused the request",
      body: ["The browser would not create a WebGPU device with the limits the simulation asks for.", "Try another browser, or a device with a more capable graphics card."],
    };
  }
  if (e instanceof DownloadError || (name === "TypeError" && /fetch|network|load failed/i.test(message)) || /WebAssembly|wasm/i.test(message)) {
    return {
      title: "The simulation engine did not load",
      body: [
        "Downloading or starting the simulation's WebAssembly module failed. This is usually a dropped connection.",
        "Check your connection and reload the page.",
      ],
    };
  }
  if (e instanceof DeviceLostError) {
    return {
      title: "The graphics card stopped the simulation",
      body: [
        isIOS
          ? "The phone ended the GPU work, most often because the simulation needed more memory than the browser may use."
          : "The GPU device was lost: the driver reset, or the simulation needed more graphics memory than is available.",
        "Try a smaller grid, or reload the page.",
      ],
      smaller: true,
    };
  }
  if (/maxStorageBufferBindingSize|maxBufferSize|Could not create a (buffer|texture)|out of memory/i.test(message)) {
    return {
      title: "The grid is too large for this device",
      body: ["The simulation needs larger GPU buffers than this graphics card allows.", "Try a smaller grid."],
      smaller: true,
      recoverable: phase === "run",
    };
  }
  if (/storage buffers per shader stage/.test(message)) {
    return {
      title: "This graphics card is not supported",
      body: ["The graphics card cannot bind as many buffers at once as the simulation needs.", "Try another browser or device."],
    };
  }
  if (/Shader compilation failed|Render shader|Field shader|pipeline/i.test(message)) {
    return {
      title: "The browser could not compile the simulation",
      body: [
        isSafari
          ? "Safari's WebGPU rejected one of the simulation's shaders. This is a bug in the demo or the browser, not something you did."
          : "The browser's WebGPU rejected one of the simulation's shaders. This is a bug in the demo or the browser, not something you did.",
        "Try another browser, and please report it with the details below so it can be fixed.",
      ],
      recoverable: phase === "run",
    };
  }
  return {
    title: "Something went wrong",
    body: [
      code === "invalid_argument" ? "The simulation rejected its settings." : "The simulation stopped with an error.",
      "Reload the page, or try a smaller grid. If it keeps happening, please report it with the details below.",
    ],
    smaller: true,
    recoverable: phase === "run",
  };
}

/** Thrown when dcgrid.wasm cannot be downloaded. */
export class DownloadError extends Error {
  name = "DownloadError";
}

/** The WebGPU device was lost (not destroyed by the page). */
export class DeviceLostError extends Error {
  name = "DeviceLostError";
}

/** Facts about the browser and GPU that help with a bug report. */
let environment: () => string[] = () => [];
export function setEnvironment(f: () => string[]) {
  environment = f;
}

let shown = false;

/**
 * Shows the error dialog. `smaller` rebuilds with a smaller grid; without it the dialog offers a
 * reload. Later errors while it is open are added to its details.
 */
export function showError(e: unknown, opts: { phase: "start" | "run"; smaller?: () => void }) {
  console.error(e);
  const root = $("error");
  const detailsText = $("error-details-text");
  const message = e instanceof Error ? `${e.name}: ${e.message}` : String(e);
  if (shown) {
    detailsText.textContent += `\n\n${message}`;
    return;
  }
  shown = true;

  const x = explain(e, opts.phase);
  $("error-title").textContent = x.title;
  const body = $("error-body");
  body.replaceChildren(...x.body.map((text) => Object.assign(document.createElement("p"), { textContent: text })));
  detailsText.textContent = [message, "", `Page: ${location.href}`, `Browser: ${ua}`, ...environment()].join("\n");

  const actions: (ErrorAction & { primary?: boolean })[] = [];
  if (x.smaller && opts.smaller) actions.push({ label: "Try a smaller grid", run: opts.smaller, primary: true });
  actions.push({ label: "Reload", run: () => location.reload(), primary: actions.length === 0 });
  if (x.recoverable) actions.push({ label: "Close", run: close });
  actions.push({ label: "Copy details", run: () => copy(detailsText.textContent ?? "") });

  const buttons = $("error-actions");
  buttons.replaceChildren(
    ...actions.map((a) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = a.label;
      if (a.primary) b.className = "primary";
      b.addEventListener("click", () => {
        if (a.label !== "Copy details") close();
        a.run();
      });
      return b;
    }),
  );
  root.hidden = false;
  (buttons.querySelector("button.primary") as HTMLButtonElement | null)?.focus();
}

function close() {
  shown = false;
  $("error").hidden = true;
}

async function copy(text: string) {
  const button = [...$("error-actions").querySelectorAll("button")].find((b) => b.textContent?.startsWith("Copy"));
  try {
    await navigator.clipboard.writeText(text);
    if (button) button.textContent = "Copied";
  } catch {
    // Clipboard blocked: select the text so it can be copied by hand
    const details = $<HTMLDetailsElement>("error-details");
    details.open = true;
    getSelection()?.selectAllChildren($("error-details-text"));
  }
  if (button) window.setTimeout(() => (button.textContent = "Copy details"), 2000);
}
