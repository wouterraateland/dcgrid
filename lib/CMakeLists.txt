# libdcgrid. Targets:
#   dcgrid_core  the C API shared by all backends (include/dcgrid/dcgrid.h), preset scenes and the
#                embedded shared files; no GPU dependency
#   dcgrid       the WebGPU backend (include/dcgrid/webgpu.h) and render module (render.h), when the
#                parent project provides a target named `webgpu` with webgpu.h and an implementation
#                (Dawn, wgpu-native or emdawnwebgpu)
# Set DCGRID_WGPU_NATIVE when `webgpu` is wgpu-native (it processes callbacks with wgpuDevicePoll).
#
# With DCGRID_INSTALL, `cmake --install` installs the static libraries, the headers and a CMake
# package (find_package(dcgrid) → dcgrid::dcgrid_core, dcgrid::dcgrid). The WebGPU implementation is
# not part of it: consumers link their own (Dawn, wgpu-native) next to dcgrid::dcgrid.
cmake_minimum_required(VERSION 3.21)
project(dcgrid VERSION 0.2.0 LANGUAGES CXX)

option(DCGRID_WGPU_NATIVE "The webgpu target is wgpu-native" OFF)
option(DCGRID_INSTALL "Install the libraries, headers and CMake package" ${PROJECT_IS_TOP_LEVEL})

# nlohmann/json 3.11.3, vendored (third_party/nlohmann, MIT) so the library builds without network
if(NOT TARGET nlohmann_json::nlohmann_json)
  add_library(nlohmann_json INTERFACE)
  add_library(nlohmann_json::nlohmann_json ALIAS nlohmann_json)
  target_include_directories(nlohmann_json INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party>)
endif()

# Embedded WGSL sources and shared data (scenes, DCGrid buffer layout)
file(GLOB DCGRID_EMBEDDED CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.wgsl
     ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.json)
list(APPEND DCGRID_EMBEDDED ${CMAKE_CURRENT_SOURCE_DIR}/scenes.json)
string(REPLACE ";" "|" DCGRID_EMBEDDED_ARG "${DCGRID_EMBEDDED}")
set(DCGRID_EMBEDDED_CPP ${CMAKE_CURRENT_BINARY_DIR}/embedded.cpp)
add_custom_command(
  OUTPUT ${DCGRID_EMBEDDED_CPP}
  COMMAND ${CMAKE_COMMAND} "-DFILES=${DCGRID_EMBEDDED_ARG}" -DOUTPUT=${DCGRID_EMBEDDED_CPP}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_files.cmake
  DEPENDS ${DCGRID_EMBEDDED} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_files.cmake
  COMMENT "Embedding WGSL shaders and data"
  VERBATIM)

add_library(dcgrid_core STATIC src/api.cpp src/mesh.cpp src/scenes.cpp src/layout.cpp ${DCGRID_EMBEDDED_CPP})
# C++20 inside; the public headers are C, so consumers keep their own standard
target_compile_features(dcgrid_core PRIVATE cxx_std_20)
target_include_directories(dcgrid_core
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
  PRIVATE src)
target_link_libraries(dcgrid_core PRIVATE $<BUILD_INTERFACE:nlohmann_json::nlohmann_json>)
set_target_properties(dcgrid_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(TARGET webgpu)
  add_library(dcgrid STATIC
    src/gpu.cpp
    src/params.cpp
    src/weather.cpp
    src/simulation.cpp
    src/uniformgrid.cpp
    src/dcgrid.cpp
    src/webgpu_api.cpp)
  target_compile_features(dcgrid PUBLIC cxx_std_20)
  target_include_directories(dcgrid
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
    PRIVATE src)
  # The WebGPU implementation is the consumer's (headers and library); only the build links it here
  target_link_libraries(dcgrid PUBLIC dcgrid_core $<BUILD_INTERFACE:webgpu>
                        PRIVATE $<BUILD_INTERFACE:nlohmann_json::nlohmann_json>)
  if(DCGRID_WGPU_NATIVE)
    target_compile_definitions(dcgrid PRIVATE DCGRID_WGPU_NATIVE)
  endif()
  set_target_properties(dcgrid PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

if(DCGRID_INSTALL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)
  set(DCGRID_TARGETS dcgrid_core)
  if(TARGET dcgrid)
    list(APPEND DCGRID_TARGETS dcgrid)
  endif()
  install(TARGETS ${DCGRID_TARGETS} EXPORT dcgridTargets
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
          INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(DIRECTORY include/dcgrid DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT dcgridTargets NAMESPACE dcgrid:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dcgrid)
  configure_package_config_file(cmake/dcgridConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/dcgridConfig.cmake
                                INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dcgrid)
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/dcgridConfigVersion.cmake
                                   VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dcgridConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/dcgridConfigVersion.cmake
          DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dcgrid)
endif()
