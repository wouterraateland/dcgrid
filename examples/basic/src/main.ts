// The smallest complete use of the dcgrid package: a preset scene, simulated and drawn into a canvas,
// with the camera slowly orbiting. Only imports "dcgrid", as an app installing it from npm would.
import { DCGrid, orbitCamera, sceneOrbit } from "dcgrid";

const device = await DCGrid.requestDevice();
const dcgrid = await DCGrid.load();

const canvas = document.querySelector("canvas")!;
canvas.width = canvas.clientWidth * devicePixelRatio;
canvas.height = canvas.clientHeight * devicePixelRatio;
const context = canvas.getContext("webgpu")!;
context.configure({ device, format: navigator.gpu.getPreferredCanvasFormat() });

// A preset scene at 64 cells per 10 km; describe your own with dcgrid.create(device, { size, cellSize, faces })
const scene = dcgrid.describeScene("Open plume", 64);
const sim = dcgrid.create(device, scene.desc);
sim.applyScene("Open plume");
const renderer = sim.createRenderer();
await renderer.whenReady();

const orbit = sceneOrbit(scene.view);
for (;;) {
  sim.poll();
  // Keep up to two steps queued; the GPU runs them while the page renders
  if (sim.stepsInFlight < 2) sim.step();
  orbit.yaw += 0.002;
  if (renderer.inFlight < 2) renderer.render(orbitCamera(orbit), scene.render, context, { scale: 0.5 });
  await new Promise(requestAnimationFrame);
}
