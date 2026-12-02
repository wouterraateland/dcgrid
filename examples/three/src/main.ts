// dcgrid smoke composited into a three.js scene: a torus knot stands in the plume, partly hidden by
// the smoke in front of it and hiding the smoke behind it.
//
// three.js draws the scene into a render target (color and depth) on dcgrid's device. dcgrid
// raymarches the smoke with three's camera as a matrix, stopping its rays at three's depth, into a
// premultiplied HDR texture. A last pass draws the smoke over the scene into the canvas.
import { DCGrid } from "dcgrid";
import * as THREE from "three/webgpu";

const device = await DCGrid.requestDevice();
const dcgrid = await DCGrid.load();

const canvas = document.querySelector("canvas")!;
const context = canvas.getContext("webgpu")!;
const format = navigator.gpu.getPreferredCanvasFormat();
context.configure({ device, format });

// The simulation: a preset plume, its domain at the world's origin (meters, y up)
const preset = dcgrid.describeScene("Open plume", 64);
const sim = dcgrid.create(device, preset.desc);
sim.applyScene("Open plume");
const smoke = sim.createRenderer();
const domain = preset.view.shape.map((s) => s * preset.view.extent) as [number, number, number];

// three.js on the same device; it draws into a render target, so its canvas stays offscreen
const three = new THREE.WebGPURenderer({ device, canvas: document.createElement("canvas") });
await three.init();
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x202830);
const camera = new THREE.PerspectiveCamera(50, 1, 100, 1e5);
const center = new THREE.Vector3(domain[0] / 2, domain[1] * 0.35, domain[2] / 2);
const knot = new THREE.Mesh(
  new THREE.TorusKnotGeometry(900, 280, 200, 32),
  new THREE.MeshStandardMaterial({ color: 0xd04a2a, roughness: 0.35, metalness: 0.1 }),
);
knot.position.copy(center);
scene.add(knot);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(4e4, 4e4), new THREE.MeshStandardMaterial({ color: 0x8a7a66 }));
ground.rotation.x = -Math.PI / 2;
scene.add(ground);
const sun = new THREE.DirectionalLight(0xffffff, 2.5);
const sunDirection = new THREE.Vector3(0.45, 0.8, 0.4).normalize();
sun.position.copy(sunDirection).multiplyScalar(1e4).add(center);
sun.target.position.copy(center);
scene.add(sun, sun.target, new THREE.AmbientLight(0xffffff, 0.6));

let target: THREE.RenderTarget | null = null;
let smokeImage: GPUTexture | null = null;
function resize() {
  const w = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
  const h = Math.max(1, Math.round(canvas.clientHeight * devicePixelRatio));
  if (target && target.width === w && target.height === h) return;
  canvas.width = w;
  canvas.height = h;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  target?.dispose();
  smokeImage?.destroy();
  target = new THREE.RenderTarget(w, h, { type: THREE.HalfFloatType, depthBuffer: true });
  target.depthTexture = new THREE.DepthTexture(w, h, THREE.FloatType);
  smokeImage = device.createTexture({
    size: [w, h],
    format: "rgba16float",
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });
  composite.bindGroup = null;
}

/** three's GPUTexture behind a render target texture (not public API, but stable across releases). */
const gpuTexture = (texture: THREE.Texture) => (three.backend as unknown as { get(t: THREE.Texture): { texture: GPUTexture } }).get(texture).texture;

// The smoke (premultiplied) over three's linear color, encoded for the canvas
const composite = {
  pipeline: device.createRenderPipeline({
    layout: "auto",
    vertex: {
      module: device.createShaderModule({
        code: `@vertex fn main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
          let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
          return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
        }`,
      }),
    },
    fragment: {
      module: device.createShaderModule({
        code: `@group(0) @binding(0) var sceneColor: texture_2d<f32>;
        @group(0) @binding(1) var smoke: texture_2d<f32>;
        fn srgb(c: vec3f) -> vec3f {
          return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - .055, c * 12.92, c <= vec3f(.0031308));
        }
        @fragment fn main(@builtin(position) p: vec4f) -> @location(0) vec4f {
          let s = textureLoad(smoke, vec2u(p.xy), 0);
          let c = srgb(clamp(textureLoad(sceneColor, vec2u(p.xy), 0).rgb, vec3f(0.0), vec3f(1.0)));
          return vec4f(s.rgb + (1.0 - s.a) * c, 1.0);
        }`,
      }),
      targets: [{ format }],
    },
  }),
  bindGroup: null as GPUBindGroup | null,
};

await sim.whenReady();
await smoke.whenReady();
let t = 0;
for (;;) {
  resize();
  sim.poll();
  if (sim.stepsInFlight < 2) sim.step();

  t += 0.003;
  camera.position.set(center.x + 14000 * Math.sin(t), center.y + 3000, center.z + 14000 * Math.cos(t));
  camera.lookAt(center);
  camera.updateMatrixWorld();
  knot.rotation.y = t * 3;

  three.setRenderTarget(target);
  three.render(scene, camera);

  // three's camera as a matrix: world from clip (WebGPURenderer projects depth to 0..1, as dcgrid expects)
  const inverseViewProjection = camera.matrixWorld.clone().multiply(camera.projectionMatrixInverse).elements;
  smoke.render(
    { inverseViewProjection, sunDirection: sunDirection.toArray() },
    { ...preset.render, solids: false, premultiplied: true },
    smokeImage!,
    { depth: gpuTexture(target!.depthTexture!) },
  );

  composite.bindGroup ??= device.createBindGroup({
    layout: composite.pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: gpuTexture(target!.texture).createView() },
      { binding: 1, resource: smokeImage!.createView() },
    ],
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({
    colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store" }],
  });
  pass.setPipeline(composite.pipeline);
  pass.setBindGroup(0, composite.bindGroup);
  pass.draw(3);
  pass.end();
  device.queue.submit([encoder.finish()]);
  await new Promise(requestAnimationFrame);
}
