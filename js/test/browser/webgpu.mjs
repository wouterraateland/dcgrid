// The webgpu package (Dawn for Node) as the browser has it: navigator.gpu, and its globals already there
export const globals = {};
export function create() {
  if (!navigator.gpu) throw new Error("This browser has no WebGPU (navigator.gpu)");
  return navigator.gpu;
}
