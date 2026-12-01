#include "camera.h"

#include <algorithm>
#include <cmath>

namespace {
constexpr float DEG = 3.14159265358979f / 180;

Vec3 sub(Vec3 a, Vec3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 cross(Vec3 a, Vec3 b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
Vec3 normalize(Vec3 a) {
  float l = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  if (l == 0) l = 1;
  return {a[0] / l, a[1] / l, a[2] / l};
}

// Directional light: pitch -2.5, yaw -2.1 (main.cpp), pointing towards the sun
const Vec3 SUN_DIR = [] {
  const float p = -2.5f, y = -2.1f;
  return Vec3{-std::cos(p) * std::cos(y), -std::sin(p), -std::cos(p) * std::sin(y)};
}();
}  // namespace

OrbitCamera frameScene(const Scene& scene) {
  const Vec3 domain = {scene.shape[0] * 10000.f, scene.shape[1] * 10000.f, scene.shape[2] * 10000.f};  // meters
  OrbitCamera c;
  c.target = {domain[0] / 2, domain[1] / 2, domain[2] / 2};
  c.distance = scene.camera.zoom * std::max(domain[0], domain[1]) / std::sin(50 * DEG);
  c.yaw = scene.camera.yaw;
  c.pitch = scene.camera.pitch;
  return c;
}

CameraState cameraState(const OrbitCamera& camera, uint32_t width, uint32_t height) {
  const float cp = std::cos(camera.pitch);
  const Vec3 offset = {cp * std::sin(camera.yaw), std::sin(camera.pitch), cp * std::cos(camera.yaw)};
  Vec3 eye;
  for (int i = 0; i < 3; i++) eye[i] = camera.target[i] + camera.distance * offset[i];
  const Vec3 forward = normalize(sub(camera.target, eye));
  const Vec3 right = normalize(cross(forward, {0, 1, 0}));
  const Vec3 up = cross(right, forward);
  return {eye, right, up, forward, SUN_DIR, {width, height}, std::sin(50 * DEG)};
}
