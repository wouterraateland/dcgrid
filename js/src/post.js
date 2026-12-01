// Appended to the Emscripten module (--post-js): JS WebGPU objects into handles for the C API.
Module['importDevice'] = (device, parent) => WebGPU.importJsDevice(device, parent);
Module['importTexture'] = (texture, parent) => WebGPU.importJsTexture(texture, parent);
