// Minimal OpenVDB (.vdb) writer: float and vec3s grids from dense volumes, as sparse 5-4-3 trees
// (the standard FloatGrid and Vec3SGrid), without dependencies. Voxels whose magnitude is at most a
// threshold are inactive, and leaves without active voxels are left out. Values are stored
// uncompressed, or with only the active ones (COMPRESS_ACTIVE_MASK). Checked by loading the files with
// OpenVDB in Blender 4.2.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace vdb {

struct Grid {
  std::string name;
  /** 1 (float) or 3 (vec3s) */
  int channels = 1;
  /** Voxels along x, y, z; data x fastest, `stride` floats per voxel of which the first `channels` count */
  std::array<uint32_t, 3> size{};
  const float* data = nullptr;
  int stride = 1;
  /** Voxel size along each axis and the world position of voxel (0, 0, 0)'s center */
  std::array<double, 3> voxelSize{1, 1, 1};
  std::array<double, 3> origin{};
  /** Voxels whose magnitude is at most this are inactive and read as zero */
  float threshold = 0;
  /** "fog volume" for densities, "unknown" otherwise */
  std::string gridClass = "unknown";
};

/** io::COMPRESS_* flags this writer supports */
enum Compression : uint32_t { NONE = 0, ACTIVE_MASK = 2 };

namespace detail {

class Out {
 public:
  std::vector<char> b;
  template <typename T> void put(const T& v) { const char* p = reinterpret_cast<const char*>(&v); b.insert(b.end(), p, p + sizeof(T)); }
  void bytes(const void* p, size_t n) { const char* c = static_cast<const char*>(p); b.insert(b.end(), c, c + n); }
  void str(const std::string& s) { put(uint32_t(s.size())); bytes(s.data(), s.size()); }
  template <typename T> void patch(size_t at, const T& v) { std::memcpy(b.data() + at, &v, sizeof(T)); }
};

// Node masks: one bit per entry, bit n in 64-bit word n / 64
template <int N> struct Mask {
  std::array<uint64_t, (N + 63) / 64> w{};
  void on(int n) { w[n >> 6] |= uint64_t(1) << (n & 63); }
  bool isOn(int n) const { return (w[n >> 6] >> (n & 63)) & 1; }
  bool any() const {
    for (uint64_t x : w)
      if (x) return true;
    return false;
  }
  void save(Out& o) const { o.bytes(w.data(), w.size() * 8); }
};

// Entry index within a node of 2^log2 entries per axis: x most significant, z fastest
inline int offset(int x, int y, int z, int log2) { return (x << (2 * log2)) | (y << log2) | z; }

struct Leaf {  // 8³ voxels
  std::array<int, 3> origin;
  Mask<512> active;
  std::vector<float> values;  // 512 × channels
};
struct Lower {  // 16³ leaves, 128³ voxels
  std::array<int, 3> origin;
  std::map<int, Leaf> leaves;  // by offset, which is the order OpenVDB writes children in
};
struct Upper {  // 32³ lower nodes, 4096³ voxels
  std::map<int, Lower> lowers;
};

// Values of a node: one metadata byte, then the values, as io::writeCompressedValues does.
// Without mask compression: every value (6: NO_MASK_AND_ALL_VALS). With it, and every inactive value
// the background (zero): only the active ones (0: NO_MASK_OR_INACTIVE_VALS).
inline void writeValues(Out& o, const float* v, int n, int channels, const std::vector<bool>& activeOrNull, uint32_t compression) {
  if (compression & ACTIVE_MASK) {
    o.put(int8_t(0));
    for (int i = 0; i < n; i++)
      if (!activeOrNull.empty() && activeOrNull[i]) o.bytes(v + size_t(i) * channels, 4 * channels);
  } else {
    o.put(int8_t(6));
    o.bytes(v, size_t(n) * channels * 4);
  }
}

}  // namespace detail

/** The grids as the bytes of a .vdb file. */
inline std::vector<char> serialize(const std::vector<Grid>& grids, uint32_t compression = NONE) {
  using namespace detail;
  Out o;
  // Header: magic, file format version (224), library version, "has grid offsets", a UUID
  o.put(int64_t(0x56444220));
  o.put(uint32_t(224));
  o.put(uint32_t(11));
  o.put(uint32_t(0));
  o.put(char(1));
  {
    std::mt19937_64 rng(std::random_device{}());
    const char* hex = "0123456789abcdef";
    std::string uuid;
    for (int i = 0; i < 32; i++) {
      if (i == 8 || i == 12 || i == 16 || i == 20) uuid += '-';
      uuid += hex[rng() & 15];
    }
    o.bytes(uuid.data(), 36);
  }
  o.put(uint32_t(0));  // file metadata: none
  o.put(int32_t(grids.size()));

  for (const Grid& g : grids) {
    if (g.channels != 1 && g.channels != 3) throw std::invalid_argument("A grid has 1 or 3 channels");
    if (g.stride < g.channels) throw std::invalid_argument("A grid's stride is less than its channels");
    const int ch = g.channels;
    // Build the sparse tree from the dense volume
    std::map<std::array<int, 3>, Upper> uppers;
    std::array<int, 3> bboxMin{INT32_MAX, INT32_MAX, INT32_MAX}, bboxMax{INT32_MIN, INT32_MIN, INT32_MIN};
    int64_t activeCount = 0;
    const int nx = int(g.size[0]), ny = int(g.size[1]), nz = int(g.size[2]);
    for (int lx = 0; lx < nx; lx += 8)
      for (int ly = 0; ly < ny; ly += 8)
        for (int lz = 0; lz < nz; lz += 8) {
          Leaf leaf{{lx, ly, lz}, {}, std::vector<float>(512 * ch, 0.f)};
          for (int x = lx; x < std::min(lx + 8, nx); x++)
            for (int y = ly; y < std::min(ly + 8, ny); y++)
              for (int z = lz; z < std::min(lz + 8, nz); z++) {
                const float* v = g.data + (size_t(z) * ny * nx + size_t(y) * nx + x) * g.stride;
                float m = 0;
                for (int c = 0; c < ch; c++) m += v[c] * v[c];
                if (!(std::sqrt(m) > g.threshold)) continue;
                const int n = offset(x - lx, y - ly, z - lz, 3);
                leaf.active.on(n);
                std::memcpy(&leaf.values[size_t(n) * ch], v, 4 * ch);
                activeCount++;
                bboxMin = {std::min(bboxMin[0], x), std::min(bboxMin[1], y), std::min(bboxMin[2], z)};
                bboxMax = {std::max(bboxMax[0], x), std::max(bboxMax[1], y), std::max(bboxMax[2], z)};
              }
          if (!leaf.active.any()) continue;
          const std::array<int, 3> uo{lx & ~4095, ly & ~4095, lz & ~4095};
          const std::array<int, 3> lo{lx & ~127, ly & ~127, lz & ~127};
          Lower& lower = uppers[uo].lowers[offset((lx & 4095) >> 7, (ly & 4095) >> 7, (lz & 4095) >> 7, 5)];
          lower.origin = lo;
          lower.leaves.emplace(offset((lx & 127) >> 3, (ly & 127) >> 3, (lz & 127) >> 3, 4), std::move(leaf));
        }
    if (activeCount == 0) bboxMin = bboxMax = {0, 0, 0};

    // Descriptor: name, type, instance parent; then the stream positions, patched at the end
    o.str(g.name);
    o.str(ch == 1 ? "Tree_float_5_4_3" : "Tree_vec3s_5_4_3");
    o.str("");
    const size_t posAt = o.b.size();
    o.put(int64_t(0));
    o.put(int64_t(0));
    o.put(int64_t(0));
    const int64_t gridPos = int64_t(o.b.size());
    o.put(compression);

    // Grid metadata
    {
      Out m;
      uint32_t count = 0;
      auto meta = [&](const std::string& name, const std::string& type, const void* v, uint32_t n) {
        m.str(name);
        m.str(type);
        m.put(n);
        m.bytes(v, n);
        count++;
      };
      meta("class", "string", g.gridClass.data(), uint32_t(g.gridClass.size()));
      meta("name", "string", g.name.data(), uint32_t(g.name.size()));
      const bool local = false;
      meta("is_local_space", "bool", &local, 1);
      if (ch == 3) {
        const std::string vt = "invariant";
        meta("vector_type", "string", vt.data(), uint32_t(vt.size()));
      }
      meta("file_bbox_min", "vec3i", bboxMin.data(), 12);
      meta("file_bbox_max", "vec3i", bboxMax.data(), 12);
      meta("file_voxel_count", "int64", &activeCount, 8);
      o.put(count);
      o.bytes(m.b.data(), m.b.size());
    }

    // Transform: voxel (i, j, k) is at origin + voxelSize × (i, j, k)
    o.str("ScaleTranslateMap");
    auto vec = [&](double x, double y, double z) { o.put(x); o.put(y); o.put(z); };
    const auto& s = g.voxelSize;
    vec(g.origin[0], g.origin[1], g.origin[2]);                           // translation
    vec(s[0], s[1], s[2]);                                                // scale
    vec(s[0], s[1], s[2]);                                                // voxel size
    vec(1 / s[0], 1 / s[1], 1 / s[2]);                                    // inverse scale
    vec(1 / (s[0] * s[0]), 1 / (s[1] * s[1]), 1 / (s[2] * s[2]));         // inverse scale squared
    vec(.5 / s[0], .5 / s[1], .5 / s[2]);                                 // inverse twice the scale

    // Topology
    o.put(int32_t(1));  // buffer count
    const std::vector<float> background(ch, 0.f);
    o.bytes(background.data(), 4 * ch);
    o.put(uint32_t(0));  // tiles
    o.put(uint32_t(uppers.size()));
    const std::vector<float> upperValues(size_t(32 * 32 * 32) * ch, 0.f), lowerValues(size_t(16 * 16 * 16) * ch, 0.f);
    for (const auto& [uo, upper] : uppers) {
      o.bytes(uo.data(), 12);
      Mask<32 * 32 * 32> child, value;
      for (const auto& [n, _] : upper.lowers) child.on(n);
      child.save(o);
      value.save(o);
      writeValues(o, upperValues.data(), 32 * 32 * 32, ch, {}, compression);
      for (const auto& [_, lower] : upper.lowers) {
        Mask<16 * 16 * 16> lchild, lvalue;
        for (const auto& [n, __] : lower.leaves) lchild.on(n);
        lchild.save(o);
        lvalue.save(o);
        writeValues(o, lowerValues.data(), 16 * 16 * 16, ch, {}, compression);
        for (const auto& [__, leaf] : lower.leaves) leaf.active.save(o);
      }
    }
    // Buffers: per leaf, in the same order, its mask again and its values
    const int64_t blockPos = int64_t(o.b.size());
    for (const auto& [uo, upper] : uppers)
      for (const auto& [_, lower] : upper.lowers)
        for (const auto& [__, leaf] : lower.leaves) {
          leaf.active.save(o);
          std::vector<bool> on(512);
          for (int i = 0; i < 512; i++) on[i] = leaf.active.isOn(i);
          writeValues(o, leaf.values.data(), 512, ch, on, compression);
        }
    const int64_t endPos = int64_t(o.b.size());
    o.patch(posAt, gridPos);
    o.patch(posAt + 8, blockPos);
    o.patch(posAt + 16, endPos);
  }
  return o.b;
}

/**
 * A dcgrid field read back with dcgridReadField (`size` voxels, `stride` floats each, sampled at
 * (i + 1/2) / size of the domain) as a grid in meters in the domain's frame (y up). Velocity becomes a
 * vec3s grid; densities, extra scalars, cloud, ice, ash and rain are fog volumes whose voxels of at
 * most 1e-6 are inactive.
 */
inline Grid fieldGrid(const std::string& name, const std::array<uint32_t, 3>& size, int stride, const float* data,
                      const std::array<uint32_t, 3>& gridSize, double cellSize) {
  static const char* fog[] = {"density", "scalar0", "scalar1", "scalar2", "scalar3", "cloud", "ice", "ash", "rain"};
  Grid g;
  g.name = name;
  g.channels = stride == 1 ? 1 : 3;
  g.stride = stride;
  g.size = size;
  g.data = data;
  for (int a = 0; a < 3; a++) {
    g.voxelSize[a] = double(gridSize[a]) * cellSize / size[a];
    g.origin[a] = .5 * g.voxelSize[a];
  }
  for (const char* f : fog)
    if (name == f) {
      g.gridClass = "fog volume";
      g.threshold = 1e-6f;
    }
  return g;
}

}  // namespace vdb
