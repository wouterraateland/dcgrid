# dcgrid: native tool on the library (lib/): an interactive window, a headless benchmark and profiler,
# and offline rendering to PNG files. Runs on Dawn or wgpu-native (Metal, Vulkan or D3D12).
cmake_minimum_required(VERSION 3.21)
project(DCGridTools LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)

# ------------------------------------------------------------------ WebGPU implementation
#
# Dawn (Chrome's implementation, with the browser's shader compiler Tint) or wgpu-native (naga), both
# downloaded as prebuilt releases. Either provides the `webgpu` target the library links against.

set(DCGRID_WEBGPU dawn CACHE STRING "WebGPU implementation: dawn or wgpu")
set_property(CACHE DCGRID_WEBGPU PROPERTY STRINGS dawn wgpu)

add_library(webgpu INTERFACE)
if(DCGRID_WEBGPU STREQUAL "dawn")
  set(DAWN_RELEASE v20261109.214834)
  set(DAWN_COMMIT 7435fd87c506828e9b119c0052bfa19a8ba589c5)
  if(APPLE)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
      set(DAWN_PLATFORM macos-latest)
    else()
      set(DAWN_PLATFORM macos-15-intel)
    endif()
  elseif(WIN32)
    set(DAWN_PLATFORM windows-latest)
  else()
    set(DAWN_PLATFORM ubuntu-latest)
  endif()
  FetchContent_Declare(dawn
    URL https://github.com/google/dawn/releases/download/${DAWN_RELEASE}/Dawn-${DAWN_COMMIT}-${DAWN_PLATFORM}-Release.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(dawn)
  find_package(Threads REQUIRED)
  # The Linux release keeps its libraries and CMake files in lib64
  find_package(Dawn CONFIG REQUIRED PATHS ${dawn_SOURCE_DIR}/lib/cmake ${dawn_SOURCE_DIR}/lib64/cmake NO_DEFAULT_PATH)
  target_link_libraries(webgpu INTERFACE dawn::webgpu_dawn)
  target_compile_definitions(webgpu INTERFACE DCGRID_WEBGPU_DAWN)
elseif(DCGRID_WEBGPU STREQUAL "wgpu")
  set(WGPU_NATIVE_VERSION v29.0.1.1)
  if(APPLE)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
      set(WGPU_PLATFORM macos-aarch64)
    else()
      set(WGPU_PLATFORM macos-x86_64)
    endif()
  elseif(WIN32)
    set(WGPU_PLATFORM windows-x86_64-msvc)
  else()
    set(WGPU_PLATFORM linux-x86_64)
  endif()
  FetchContent_Declare(wgpu_native
    URL https://github.com/gfx-rs/wgpu-native/releases/download/${WGPU_NATIVE_VERSION}/wgpu-${WGPU_PLATFORM}-release.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(wgpu_native)
  target_include_directories(webgpu INTERFACE ${wgpu_native_SOURCE_DIR}/include)
  target_compile_definitions(webgpu INTERFACE DCGRID_WEBGPU_WGPU)
  set(DCGRID_WGPU_NATIVE ON CACHE BOOL "" FORCE)
  if(WIN32)
    target_link_libraries(webgpu INTERFACE ${wgpu_native_SOURCE_DIR}/lib/wgpu_native.lib
      d3dcompiler ws2_32 userenv bcrypt ntdll opengl32 propsys runtimeobject)
  else()
    target_link_libraries(webgpu INTERFACE ${wgpu_native_SOURCE_DIR}/lib/libwgpu_native.a)
  endif()
  if(APPLE)
    target_link_libraries(webgpu INTERFACE "-framework Metal" "-framework QuartzCore" "-framework CoreGraphics"
      "-framework IOKit" "-framework IOSurface" "-framework Foundation" "-framework CoreFoundation" objc)
  elseif(UNIX)
    target_link_libraries(webgpu INTERFACE dl pthread m)
  endif()
else()
  message(FATAL_ERROR "DCGRID_WEBGPU must be dawn or wgpu")
endif()

# ------------------------------------------------------------------ library

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../lib ${CMAKE_CURRENT_BINARY_DIR}/lib)

# ------------------------------------------------------------------ window, UI, PNG

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw
  URL https://github.com/glfw/glfw/archive/refs/tags/3.4.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(imgui
  URL https://github.com/ocornut/imgui/archive/refs/tags/v1.93.0.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(stb
  URL https://github.com/nothings/stb/archive/6b5799bae8a1fe3792691ef4b72ae26434c3e799.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(glfw imgui stb)

add_library(imgui STATIC
  ${imgui_SOURCE_DIR}/imgui.cpp
  ${imgui_SOURCE_DIR}/imgui_demo.cpp
  ${imgui_SOURCE_DIR}/imgui_draw.cpp
  ${imgui_SOURCE_DIR}/imgui_tables.cpp
  ${imgui_SOURCE_DIR}/imgui_widgets.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_wgpu.cpp)
target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
if(DCGRID_WEBGPU STREQUAL "dawn")
  target_compile_definitions(imgui PUBLIC IMGUI_IMPL_WEBGPU_BACKEND_DAWN)
else()
  target_compile_definitions(imgui PUBLIC IMGUI_IMPL_WEBGPU_BACKEND_WGPU)
endif()
target_link_libraries(imgui PUBLIC glfw webgpu)
if(APPLE)
  # The surface helper uses Cocoa
  set_source_files_properties(${imgui_SOURCE_DIR}/backends/imgui_impl_wgpu.cpp PROPERTIES COMPILE_FLAGS "-x objective-c++")
  target_link_libraries(imgui PUBLIC "-framework Cocoa")
endif()

add_executable(dcgrid_tool src/main.cpp src/device.cpp src/camera.cpp src/session.cpp src/benchmark.cpp src/selftest.cpp src/golden.cpp src/stb.cpp)
set_target_properties(dcgrid_tool PROPERTIES OUTPUT_NAME dcgrid)
if(WIN32)
  # windows.h (through GLFW's native header) would otherwise define min and max macros
  target_compile_definitions(dcgrid_tool PRIVATE NOMINMAX)
endif()
# The tool also uses the library's internals (profiling, the Params layout check)
target_include_directories(dcgrid_tool PRIVATE src ../lib/src ${stb_SOURCE_DIR})
target_link_libraries(dcgrid_tool PRIVATE dcgrid imgui glfw webgpu nlohmann_json::nlohmann_json)
