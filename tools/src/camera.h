// Orbit camera shared by the window, the benchmark and the offline renderer.
#pragma once

#include "params.h"

struct OrbitCamera {
  Vec3 target{};
  float distance = 1, yaw = 0, pitch = 0;
};

/** Frames a scene's domain like loadScene in the original main.cpp. */
OrbitCamera frameScene(const Scene& scene);

/** Camera basis, sun direction and resolution for the params uniform. */
CameraState cameraState(const OrbitCamera& camera, uint32_t width, uint32_t height);
