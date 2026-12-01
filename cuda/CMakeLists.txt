# DCGrid on CUDA: the original implementation as a backend of the library's C API
# (include/dcgrid/cuda.h, src/api_cuda.cpp), and an app (app/) with an interactive viewer and a
# headless mode that renders frames to PNG files.
cmake_minimum_required(VERSION 3.24)

# Compile for every major GPU architecture unless told otherwise; pass
# -DCMAKE_CUDA_ARCHITECTURES=native for a faster build for the local GPU only.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES all-major)
endif()

project(DCGridCUDA LANGUAGES CXX CUDA)

option(DCGRID_CUDA_VIEWER "Build the interactive viewer (GLFW, Dear ImGui, OpenGL)" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)

# ------------------------------------------------------------------ solver library

# The C API shared with the WebGPU backend (dcgrid_core: API, preset scenes, shared data)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../lib ${CMAKE_CURRENT_BINARY_DIR}/lib)

file(GLOB_RECURSE DCGRID_SOURCES CONFIGURE_DEPENDS src/*.cu src/*.cpp)
add_library(dcgrid_cuda STATIC ${DCGRID_SOURCES})
target_include_directories(dcgrid_cuda PUBLIC src include/cuda PRIVATE ../lib/src)
target_link_libraries(dcgrid_cuda PUBLIC dcgrid_core CUDA::cudart PRIVATE nlohmann_json::nlohmann_json)
# Kernels in different files share the __constant__ SimParams (sim_utils.h)
set_target_properties(dcgrid_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(dcgrid_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

# ------------------------------------------------------------------ app

include(FetchContent)
FetchContent_Declare(stb
  URL https://github.com/nothings/stb/archive/6b5799bae8a1fe3792691ef4b72ae26434c3e799.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(stb)

set(APP_SOURCES app/main.cpp app/session.cpp app/render_target.cu app/headless.cpp)
if(DCGRID_CUDA_VIEWER)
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
  find_package(OpenGL REQUIRED)
  add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
  target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
  target_link_libraries(imgui PUBLIC glfw OpenGL::GL)
  list(APPEND APP_SOURCES app/viewer.cpp)
endif()

add_executable(dcgrid_cuda_app ${APP_SOURCES})
set_target_properties(dcgrid_cuda_app PROPERTIES OUTPUT_NAME dcgrid_cuda CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(dcgrid_cuda_app PRIVATE app ${stb_SOURCE_DIR})
target_link_libraries(dcgrid_cuda_app PRIVATE dcgrid_cuda)
if(DCGRID_CUDA_VIEWER)
  target_compile_definitions(dcgrid_cuda_app PRIVATE DCGRID_CUDA_VIEWER)
  target_link_libraries(dcgrid_cuda_app PRIVATE imgui)
endif()
