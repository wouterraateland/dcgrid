// Orbit camera shared by the window, the benchmark and the offline renderer.
#pragma once

#include <dcgrid/render.h>

#include <array>

using Vec3 = std::array<float, 3>;

struct OrbitCamera {
  Vec3 target{};
  float distance = 1, yaw = 0, pitch = 0;
};

/** Frames a scene's domain like loadScene in the original main.cpp. */
OrbitCamera frameScene(const DCGridSceneView& view);

/** Camera basis and sun direction for the render module. */
DCGridCamera cameraState(const OrbitCamera& camera);
