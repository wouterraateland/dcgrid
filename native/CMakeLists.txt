# Native Vulkan port of DCGrid. Runs the WGSL shaders of the WebGPU port (../web/src/shaders),
# compiled to SPIR-V at runtime with naga. On macOS, Vulkan runs on Metal through MoltenVK.
cmake_minimum_required(VERSION 3.21)
project(DCGridVulkan LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Vulkan REQUIRED)

include(FetchContent)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw
  URL https://github.com/glfw/glfw/archive/refs/tags/3.4.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(imgui
  URL https://github.com/ocornut/imgui/archive/refs/tags/v1.91.9b.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(glfw imgui)

add_library(imgui STATIC
  ${imgui_SOURCE_DIR}/imgui.cpp
  ${imgui_SOURCE_DIR}/imgui_demo.cpp
  ${imgui_SOURCE_DIR}/imgui_draw.cpp
  ${imgui_SOURCE_DIR}/imgui_tables.cpp
  ${imgui_SOURCE_DIR}/imgui_widgets.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)
target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui PUBLIC glfw Vulkan::Vulkan)

# WGSL to SPIR-V compiler (Rust, naga)
find_program(CARGO cargo REQUIRED)
set(WGSL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/wgsl)
set(WGSL_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/wgsl)
set(WGSL_LIB ${WGSL_TARGET_DIR}/release/${CMAKE_STATIC_LIBRARY_PREFIX}dcgrid_wgsl${CMAKE_STATIC_LIBRARY_SUFFIX})
add_custom_command(
  OUTPUT ${WGSL_LIB}
  COMMAND ${CARGO} build --release --lib --manifest-path ${WGSL_DIR}/Cargo.toml --target-dir ${WGSL_TARGET_DIR}
  DEPENDS ${WGSL_DIR}/Cargo.toml ${WGSL_DIR}/src/lib.rs
  COMMENT "Building the WGSL compiler (naga)"
  USES_TERMINAL)
add_custom_target(wgsl_build DEPENDS ${WGSL_LIB})
add_library(dcgrid_wgsl STATIC IMPORTED)
set_target_properties(dcgrid_wgsl PROPERTIES IMPORTED_LOCATION ${WGSL_LIB})
add_dependencies(dcgrid_wgsl wgsl_build)

# Embedded WGSL sources
set(SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../web/src/shaders)
file(GLOB SHADER_FILES ${SHADER_DIR}/*.wgsl)
set(SHADERS_CPP ${CMAKE_CURRENT_BINARY_DIR}/shaders.cpp)
add_custom_command(
  OUTPUT ${SHADERS_CPP}
  COMMAND ${CMAKE_COMMAND} -DSHADER_DIR=${SHADER_DIR} -DOUTPUT=${SHADERS_CPP}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shaders.cmake
  DEPENDS ${SHADER_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_shaders.cmake
  COMMENT "Embedding WGSL shaders")

add_executable(dcgrid
  src/main.cpp
  src/benchmark.cpp
  src/gpu.cpp
  src/params.cpp
  src/weather.cpp
  src/simulation.cpp
  src/uniformgrid.cpp
  src/dcgrid.cpp
  ${SHADERS_CPP})
target_include_directories(dcgrid PRIVATE src)
target_link_libraries(dcgrid PRIVATE imgui glfw Vulkan::Vulkan dcgrid_wgsl)
if(APPLE)
  target_link_libraries(dcgrid PRIVATE "-framework Foundation" "-framework CoreFoundation" "-framework Security")
  # Find the Homebrew Vulkan loader at runtime
  set_target_properties(dcgrid PROPERTIES BUILD_RPATH "/opt/homebrew/lib;/usr/local/lib")
endif()
