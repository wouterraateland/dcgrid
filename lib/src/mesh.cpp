// dcgridMeshToSdf: signed distance volumes from triangle meshes, on the CPU.
//
// 1. Exact distances to the triangles within a narrow band of voxels around each one.
// 2. Everywhere else, a separable Euclidean distance transform seeded with the band's distances
//    (Felzenszwalb and Huttenlocher), with each axis's voxel spacing.
// 3. The sign by ray parity (unless the mesh is a shell of some thickness, whose distance is the
//    unsigned one less half the thickness): rows of voxels along each axis count the triangles they cross, and a
//    voxel is inside where at least two of the three axes say so (tolerating small holes).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "api.h"

namespace {

struct V { double x, y, z; };
V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V operator*(V a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double at(V v, int k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }

// The point of triangle abc closest to p (Ericson, Real-Time Collision Detection 5.1.5)
V closestOnTriangle(V p, V a, V b, V c) {
  const V ab = b - a, ac = c - a, ap = p - a;
  const double d1 = dot(ab, ap), d2 = dot(ac, ap);
  V q;
  if (d1 <= 0 && d2 <= 0) q = a;
  else {
    const V bp = p - b;
    const double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) q = b;
    else {
      const double vc = d1 * d4 - d3 * d2;
      if (vc <= 0 && d1 >= 0 && d3 <= 0) q = a + ab * (d1 / (d1 - d3));
      else {
        const V cp = p - c;
        const double d5 = dot(ab, cp), d6 = dot(ac, cp);
        if (d6 >= 0 && d5 <= d6) q = c;
        else {
          const double vb = d5 * d2 - d1 * d6;
          if (vb <= 0 && d2 >= 0 && d6 <= 0) q = a + ac * (d2 / (d2 - d6));
          else {
            const double va = d3 * d6 - d5 * d4;
            if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) q = b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
            else {
              const double denom = 1 / (va + vb + vc);
              q = a + ab * (vb * denom) + ac * (vc * denom);
            }
          }
        }
      }
    }
  }
  return q;
}

// Runs f(begin, end) over [0, n) in parallel chunks
template <typename F> void parallelFor(int n, F f) {
#ifdef __EMSCRIPTEN__
  const int threads = 1;
#else
  const int threads = std::max(1, std::min(n, int(std::thread::hardware_concurrency())));
#endif
  if (threads == 1) {
    f(0, n);
    return;
  }
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; t++) pool.emplace_back([&, t] { f(n * t / threads, n * (t + 1) / threads); });
  for (auto& th : pool) th.join();
}

// 1D squared distance transform of f (spacing h) into d: d[q] = min_p (h (q - p))² + f[p], and
// that p in from[q]
void distance1d(const double* f, double* d, int* from, int n, double h, std::vector<int>& v, std::vector<double>& z) {
  const double inf = std::numeric_limits<double>::infinity();
  int k = -1;
  for (int q = 0; q < n; q++) {
    if (f[q] == inf) continue;
    const double fq = f[q] + (h * q) * (h * q);
    while (k >= 0) {
      const int p = v[k];
      const double s = (fq - (f[p] + (h * p) * (h * p))) / (2 * h * h * (q - p));
      if (s <= z[k]) k--;
      else {
        v[++k] = q;
        z[k] = s;
        break;
      }
    }
    if (k < 0) {
      v[++k] = q;
      z[k] = -inf;
    }
  }
  if (k < 0) {
    for (int q = 0; q < n; q++) {
      d[q] = inf;
      from[q] = -1;
    }
    return;
  }
  int j = 0;
  for (int q = 0; q < n; q++) {
    while (j < k && z[j + 1] < q) j++;
    const double t = h * (q - v[j]);
    d[q] = t * t + f[v[j]];
    from[q] = v[j];
  }
}

}  // namespace

DCGridResult dcgridMeshToSdf(const DCGridMesh* mesh, const uint32_t size[3], float padding, float thickness, float* sdf,
                             DCGridPlacement* placement) {
  return guard([&] {
    if (!mesh || !size || !sdf) throw std::invalid_argument("dcgridMeshToSdf needs a mesh, a size and an output");
    if (!mesh->positions || mesh->vertexCount == 0 || mesh->triangleCount == 0)
      throw std::invalid_argument("The mesh has no triangles");
    if (!mesh->indices && uint64_t(mesh->triangleCount) * 3 > mesh->vertexCount)
      throw std::invalid_argument("Without indices, a mesh needs 3 vertices per triangle");
    for (int k = 0; k < 3; k++)
      if (size[k] < 2 || size[k] > 2048) throw std::invalid_argument("The volume needs 2 to 2048 voxels along each axis");
    if (!std::isfinite(padding)) throw std::invalid_argument("The padding must be finite");
    if (!(thickness >= 0) || !std::isfinite(thickness)) throw std::invalid_argument("The thickness must be finite and not negative");
    const bool shell = thickness > 0;

    const int nTri = int(mesh->triangleCount);
    auto vertex = [&](int t, int c) -> V {
      const uint32_t i = mesh->indices ? mesh->indices[3 * t + c] : uint32_t(3 * t + c);
      const float* p = mesh->positions + 3 * size_t(i);
      return {p[0], p[1], p[2]};
    };
    // Bounds
    V lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
    for (int t = 0; t < nTri; t++)
      for (int c = 0; c < 3; c++) {
        const uint32_t i = mesh->indices ? mesh->indices[3 * t + c] : uint32_t(3 * t + c);
        if (i >= mesh->vertexCount) throw std::invalid_argument("Triangle " + std::to_string(t) + " has a vertex index past the vertices");
        const V p = vertex(t, c);
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) throw std::invalid_argument("A vertex is not finite");
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
      }
    const int n[3] = {int(size[0]), int(size[1]), int(size[2])};
    // Beyond the bounds by half the shell's thickness, then the padding; a negative padding is two
    // voxels along the axis with the most voxels per meter of extent
    double pad = padding;
    if (pad < 0) {
      int a = 0;
      for (int k = 1; k < 3; k++)
        if (at(hi - lo, k) > at(hi - lo, a)) a = k;
      pad = n[a] > 5 ? 2 * (at(hi - lo, a) + thickness) / (n[a] - 5) : 0;
    }
    pad += thickness / 2;
    double extent[3], h[3], origin[3];
    for (int k = 0; k < 3; k++) {
      extent[k] = std::max(at(hi - lo, k) + 2 * pad, 1e-9);
      h[k] = extent[k] / (n[k] - 1);
      origin[k] = (at(lo, k) + at(hi, k)) / 2 - extent[k] / 2;
    }
    const size_t voxels = size_t(n[0]) * n[1] * n[2];
    auto idx = [&](int i, int j, int k) { return (size_t(k) * n[1] + j) * n[0] + i; };
    const double inf = std::numeric_limits<double>::infinity();

    // 1. Exact squared distances, and the nearest points on the mesh, within BAND voxels of each
    // triangle's bounds; z slabs in parallel
    constexpr int BAND = 2;
    std::vector<double> d2(voxels, inf);
    std::vector<float> nearest(3 * voxels);
    parallelFor(n[2], [&](int z0, int z1) {
      for (int t = 0; t < nTri; t++) {
        const V a = vertex(t, 0), b = vertex(t, 1), c = vertex(t, 2);
        int i0[3], i1[3];
        for (int k = 0; k < 3; k++) {
          const double mn = std::min({at(a, k), at(b, k), at(c, k)}), mx = std::max({at(a, k), at(b, k), at(c, k)});
          i0[k] = std::max(0, int(std::ceil((mn - origin[k]) / h[k])) - BAND);
          i1[k] = std::min(n[k] - 1, int(std::floor((mx - origin[k]) / h[k])) + BAND);
        }
        i0[2] = std::max(i0[2], z0);
        i1[2] = std::min(i1[2], z1 - 1);
        for (int k = i0[2]; k <= i1[2]; k++)
          for (int j = i0[1]; j <= i1[1]; j++)
            for (int i = i0[0]; i <= i1[0]; i++) {
              const V p{origin[0] + i * h[0], origin[1] + j * h[1], origin[2] + k * h[2]};
              const size_t at = idx(i, j, k);
              const V q = closestOnTriangle(p, a, b, c), dq = p - q;
              const double d = dot(dq, dq);
              if (d < d2[at]) {
                d2[at] = d;
                nearest[3 * at] = float(q.x);
                nearest[3 * at + 1] = float(q.y);
                nearest[3 * at + 2] = float(q.z);
              }
            }
      }
    });
    // Band distances up to BAND times the smallest spacing are exact (the nearest triangle's band
    // reaches the voxel)
    const double hMin = std::min({h[0], h[1], h[2]}), exact2 = (BAND * hMin) * (BAND * hMin);
    for (double& d : d2)
      if (d > exact2) d = inf;

    // 2. Every other voxel takes the nearest point of the band voxel the distance transform finds
    // nearest (by voxel distance plus that voxel's own distance): a point on the mesh, so the
    // distance to it is never too small, and close to exact. Transforms along x, then y, then z,
    // carrying the seed voxel along.
    std::vector<double> dist = d2;
    std::vector<int32_t> seed(voxels, -1);
    for (size_t i = 0; i < voxels; i++)
      if (d2[i] != inf) seed[i] = int32_t(i);
    for (int axis = 0; axis < 3; axis++) {
      const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
      parallelFor(n[a2], [&](int r0, int r1) {
        std::vector<double> f(n[axis]), d(n[axis]), zs(n[axis] + 1);
        std::vector<int> v(n[axis]), from(n[axis]);
        std::vector<int32_t> s(n[axis]);
        for (int r2 = r0; r2 < r1; r2++)
          for (int r1i = 0; r1i < n[a1]; r1i++) {
            int c[3];
            c[a1] = r1i;
            c[a2] = r2;
            for (int q = 0; q < n[axis]; q++) {
              c[axis] = q;
              f[q] = dist[idx(c[0], c[1], c[2])];
              s[q] = seed[idx(c[0], c[1], c[2])];
            }
            distance1d(f.data(), d.data(), from.data(), n[axis], h[axis], v, zs);
            for (int q = 0; q < n[axis]; q++) {
              c[axis] = q;
              dist[idx(c[0], c[1], c[2])] = d[q];
              seed[idx(c[0], c[1], c[2])] = from[q] < 0 ? -1 : s[from[q]];
            }
          }
      });
    }

    // 3. Inside by ray parity along each axis; rays offset by an odd fraction of a voxel so they
    // miss the mesh's edges and vertices
    std::vector<uint8_t> votes[3];
    if (!shell) parallelFor(3, [&](int a0, int a1End) {
      for (int axis = a0; axis < a1End; axis++) {
        const int b = (axis + 1) % 3, c = (axis + 2) % 3;
        const double eb = 0.0013171 * h[b], ec = 0.0021357 * h[c];
        std::vector<std::vector<double>> rows(size_t(n[b]) * n[c]);
        for (int t = 0; t < nTri; t++) {
          const V p0 = vertex(t, 0), p1 = vertex(t, 1), p2 = vertex(t, 2);
          const double ub[3] = {at(p0, b), at(p1, b), at(p2, b)}, uc[3] = {at(p0, c), at(p1, c), at(p2, c)};
          const double ua[3] = {at(p0, axis), at(p1, axis), at(p2, axis)};
          const double det = (ub[1] - ub[0]) * (uc[2] - uc[0]) - (ub[2] - ub[0]) * (uc[1] - uc[0]);
          if (det == 0) continue;
          const int j0 = std::max(0, int(std::ceil((std::min({ub[0], ub[1], ub[2]}) - origin[b] - eb) / h[b])));
          const int j1 = std::min(n[b] - 1, int(std::floor((std::max({ub[0], ub[1], ub[2]}) - origin[b] - eb) / h[b])));
          const int k0 = std::max(0, int(std::ceil((std::min({uc[0], uc[1], uc[2]}) - origin[c] - ec) / h[c])));
          const int k1 = std::min(n[c] - 1, int(std::floor((std::max({uc[0], uc[1], uc[2]}) - origin[c] - ec) / h[c])));
          for (int k = k0; k <= k1; k++)
            for (int j = j0; j <= j1; j++) {
              const double pb = origin[b] + j * h[b] + eb, pc = origin[c] + k * h[c] + ec;
              const double w1 = ((pb - ub[0]) * (uc[2] - uc[0]) - (ub[2] - ub[0]) * (pc - uc[0])) / det;
              const double w2 = ((ub[1] - ub[0]) * (pc - uc[0]) - (pb - ub[0]) * (uc[1] - uc[0])) / det;
              if (w1 < 0 || w2 < 0 || w1 + w2 > 1) continue;
              rows[size_t(k) * n[b] + j].push_back(ua[0] + w1 * (ua[1] - ua[0]) + w2 * (ua[2] - ua[0]));
            }
        }
        votes[axis].assign(voxels, 0);
        for (int k = 0; k < n[c]; k++)
          for (int j = 0; j < n[b]; j++) {
            std::vector<double>& row = rows[size_t(k) * n[b] + j];
            if (row.empty()) continue;
            std::sort(row.begin(), row.end());
            size_t crossed = 0;
            for (int q = 0; q < n[axis]; q++) {
              const double pa = origin[axis] + q * h[axis];
              while (crossed < row.size() && row[crossed] < pa) crossed++;
              if (crossed % 2 == 1) {
                int cc[3];
                cc[axis] = q;
                cc[b] = j;
                cc[c] = k;
                votes[axis][idx(cc[0], cc[1], cc[2])] = 1;
              }
            }
          }
      }
    });

    for (size_t i = 0; i < voxels; i++) {
      double d = inf;
      if (d2[i] != inf) d = std::sqrt(d2[i]);
      else if (seed[i] >= 0) {
        const size_t s = size_t(seed[i]);
        const int x = int(i % n[0]), y = int(i / n[0] % n[1]), z = int(i / (size_t(n[0]) * n[1]));
        const V p{origin[0] + x * h[0], origin[1] + y * h[1], origin[2] + z * h[2]};
        const V dq = p - V{nearest[3 * s], nearest[3 * s + 1], nearest[3 * s + 2]};
        d = std::sqrt(dot(dq, dq));
      }
      if (shell) {
        sdf[i] = float(std::isfinite(d) ? d - thickness / 2 : 1e30);
        continue;
      }
      const bool inside = votes[0][i] + votes[1][i] + votes[2][i] >= 2;
      sdf[i] = float(std::isfinite(d) ? (inside ? -d : d) : 1e30);
    }
    if (placement) {
      *placement = {};
      for (int k = 0; k < 3; k++) {
        placement->center[k] = float(origin[k] + extent[k] / 2);
        placement->size[k] = float(extent[k]);
      }
    }
  });
}
