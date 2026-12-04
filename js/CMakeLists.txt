# WebAssembly build of libdcgrid for the npm package (emcmake cmake -S js -B js/build): the WebGPU
# backend on emdawnwebgpu, plus the shim the TypeScript wrapper calls (src/wasm.cpp). Produces
# dcgrid.mjs (ES module factory) and dcgrid.wasm.
cmake_minimum_required(VERSION 3.21)
project(dcgrid_wasm CXX)

if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "Configure with emcmake (Emscripten 4.0.10 or later)")
endif()

set(CMAKE_CXX_STANDARD 20)
# The library reports errors with C++ exceptions: native WebAssembly exception handling
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fwasm-exceptions")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(webgpu INTERFACE)
target_compile_options(webgpu INTERFACE --use-port=emdawnwebgpu)
target_link_options(webgpu INTERFACE --use-port=emdawnwebgpu)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../lib ${CMAKE_CURRENT_BINARY_DIR}/lib)

add_executable(dcgrid_wasm src/wasm.cpp)
set_target_properties(dcgrid_wasm PROPERTIES OUTPUT_NAME dcgrid SUFFIX .mjs)
target_link_libraries(dcgrid_wasm PRIVATE dcgrid nlohmann_json::nlohmann_json)
# The OpenVDB writer (vdb.h) is header-only
target_include_directories(dcgrid_wasm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../lib/src)
set(EXPORTS
  _malloc _free
  _dcgridJsInstance _dcgridJsLastError _dcgridJsCreate _dcgridJsDefaults _dcgridJsQueryLimits _dcgridJsDescribeScene _dcgridJsDesc
  _dcgridJsSetStepParams _dcgridJsStats _dcgridJsSetVolume _dcgridJsSetSlot _dcgridJsPlaceSlot _dcgridJsSetSlotTexture _dcgridJsUpdateSlot _dcgridJsSetTerrain _dcgridJsCreateRenderer _dcgridJsRender
  _dcgridJsReadField _dcgridJsReadStatus _dcgridJsReadData _dcgridJsReadLength _dcgridJsReadFree
  _dcgridJsSetFields _dcgridJsSaveState _dcgridJsSaveStatus _dcgridJsSaveData _dcgridJsSaveLength _dcgridJsSaveFree _dcgridJsLoadState _dcgridJsRenderMulti _dcgridJsEncodeVdb _dcgridJsMeshToSdf
  _dcgridDestroy _dcgridPoll _dcgridIsReady _dcgridGetStatus _dcgridReset _dcgridStep _dcgridStepsInFlight
  _dcgridSetInflowMap _dcgridSetSourceField _dcgridSampleFieldWebGPU _dcgridFlush _dcgridSceneCount _dcgridSceneName _dcgridSceneApply
  _dcgridRendererIsReady _dcgridRendererBusy _dcgridRendererInFlight _dcgridRendererInvalidate _dcgridRendererDestroy
  _wgpuTextureRelease _wgpuDeviceRelease _emwgpuCreateTexture _emwgpuCreateDevice _emwgpuCreateQueue)
list(JOIN EXPORTS "," EXPORTS)
target_link_options(dcgrid_wasm PRIVATE
  -fwasm-exceptions
  -sMODULARIZE=1
  -sEXPORT_ES6=1
  -sEXPORT_NAME=createDCGridModule
  -sENVIRONMENT=web,worker,node
  -sALLOW_MEMORY_GROWTH=1
  -sSTACK_SIZE=1MB
  -sEXPORTED_FUNCTIONS=${EXPORTS}
  -sEXPORTED_RUNTIME_METHODS=UTF8ToString,stringToNewUTF8,HEAPF32,HEAPU8
  --post-js=${CMAKE_CURRENT_SOURCE_DIR}/src/post.js)
set_property(TARGET dcgrid_wasm APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/post.js)
