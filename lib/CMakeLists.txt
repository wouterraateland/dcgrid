# libdcgrid: the simulation (DCGrid and uniform grid) and the raymarcher on WebGPU (webgpu.h). The
# WGSL shaders and data files are shared with the browser demo (web/src) and embedded at build time.
#
# The parent project provides a target named `webgpu` with the webgpu.h headers and an
# implementation (wgpu-native or Dawn).
cmake_minimum_required(VERSION 3.21)

if(NOT TARGET nlohmann_json::nlohmann_json)
  include(FetchContent)
  FetchContent_Declare(json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(json)
endif()

# Embedded WGSL sources and shared data (scenes, DCGrid buffer layout)
set(DCGRID_SHARED ${CMAKE_CURRENT_SOURCE_DIR}/../web/src)
file(GLOB DCGRID_EMBEDDED CONFIGURE_DEPENDS ${DCGRID_SHARED}/shaders/*.wgsl ${DCGRID_SHARED}/shaders/*.json)
list(APPEND DCGRID_EMBEDDED ${DCGRID_SHARED}/scenes.json)
string(REPLACE ";" "|" DCGRID_EMBEDDED_ARG "${DCGRID_EMBEDDED}")
set(DCGRID_EMBEDDED_CPP ${CMAKE_CURRENT_BINARY_DIR}/embedded.cpp)
add_custom_command(
  OUTPUT ${DCGRID_EMBEDDED_CPP}
  COMMAND ${CMAKE_COMMAND} "-DFILES=${DCGRID_EMBEDDED_ARG}" -DOUTPUT=${DCGRID_EMBEDDED_CPP}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_files.cmake
  DEPENDS ${DCGRID_EMBEDDED} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_files.cmake
  COMMENT "Embedding WGSL shaders and data"
  VERBATIM)

add_library(dcgrid STATIC
  src/gpu.cpp
  src/layout.cpp
  src/params.cpp
  src/weather.cpp
  src/simulation.cpp
  src/uniformgrid.cpp
  src/dcgrid.cpp
  ${DCGRID_EMBEDDED_CPP})
target_compile_features(dcgrid PUBLIC cxx_std_20)
target_include_directories(dcgrid PUBLIC src)
target_link_libraries(dcgrid PUBLIC webgpu nlohmann_json::nlohmann_json)
