// Port of web/src/layout.ts
#include "layout.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <regex>
#include <stdexcept>

namespace {
std::string stripComments(const std::string& source) { return std::regex_replace(source, std::regex("//[^\n]*"), ""); }

uint64_t roundUp(uint64_t x, uint64_t k) { return (x + k - 1) / k * k; }

struct TypeInfo {
  uint32_t align, size;
  StructLayout::Scalar scalar;
  std::vector<uint32_t> components;
  std::vector<std::string> accessors;
};

/** Layout of a WGSL type in the uniform address space (scalars, vectors and arrays of them). */
TypeInfo typeInfo(const std::string& type) {
  using Scalar = StructLayout::Scalar;
  std::smatch m;
  static const std::regex array(R"(^array<\s*(.+?)\s*,\s*(\d+)\s*>$)");
  static const std::regex vector(R"(^vec([234])(?:<(i32|u32|f32)>|([iuf]))$)");
  auto scalarOf = [](const std::string& s) {
    if (s == "i32" || s == "i") return Scalar::I32;
    if (s == "u32" || s == "u") return Scalar::U32;
    return Scalar::F32;
  };
  if (std::regex_match(type, m, array)) {
    TypeInfo element = typeInfo(m[1]);
    const uint32_t stride = uint32_t(roundUp(element.size, std::max(element.align, 16u)));
    const uint32_t n = uint32_t(std::stoul(m[2]));
    TypeInfo t{std::max(element.align, 16u), stride * n, element.scalar, {}, {}};
    for (uint32_t i = 0; i < n; i++)
      for (size_t c = 0; c < element.components.size(); c++) {
        t.components.push_back(i * stride + element.components[c]);
        t.accessors.push_back("[" + std::to_string(i) + "]" + element.accessors[c]);
      }
    return t;
  }
  if (std::regex_match(type, m, vector)) {
    const uint32_t n = uint32_t(std::stoul(m[1]));
    TypeInfo t{n == 2 ? 8u : 16u, 4 * n, scalarOf(m[2].matched ? m[2].str() : m[3].str()), {}, {}};
    for (uint32_t i = 0; i < n; i++) {
      t.components.push_back(4 * i);
      t.accessors.push_back(std::string(".") + "xyzw"[i]);
    }
    return t;
  }
  if (type == "i32" || type == "u32" || type == "f32") return {4, 4, scalarOf(type), {0}, {""}};
  throw std::runtime_error("Unsupported uniform type " + type);
}

}  // namespace

std::string structSource(const std::string& source, const std::string& name) {
  std::smatch m;
  const std::string code = stripComments(source);
  if (!std::regex_search(code, m, std::regex("struct\\s+" + name + "\\s*\\{[^}]*\\}")))
    throw std::runtime_error("struct " + name + " not found");
  return m[0];
}

std::vector<std::string> entryPoints(const std::string& source) {
  static const std::regex re(R"(@compute\s+@workgroup_size\([^)]*\)\s*fn\s+(\w+))");
  std::vector<std::string> names;
  const std::string code = stripComments(source);
  for (auto it = std::sregex_iterator(code.begin(), code.end(), re); it != std::sregex_iterator(); ++it)
    names.push_back((*it)[1]);
  return names;
}

std::unordered_map<std::string, uint32_t> wgslEnum(const std::string& source, const std::string& prefix) {
  const std::regex re("const\\s+" + prefix + R"(_(\w+)\s*:\s*u32\s*=\s*(\d+)u\s*;)");
  std::unordered_map<std::string, uint32_t> values;
  const std::string code = stripComments(source);
  for (auto it = std::sregex_iterator(code.begin(), code.end(), re); it != std::sregex_iterator(); ++it) {
    std::string key = (*it)[1];
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    values[key] = uint32_t(std::stoul((*it)[2]));
  }
  return values;
}

StructLayout structLayout(const std::string& source, const std::string& name) {
  const std::string decl = structSource(source, name);
  const std::string body = decl.substr(decl.find('{') + 1);
  static const std::regex field(R"((\w+)\s*:\s*(\w+(?:<[^>]*>)?))");
  StructLayout layout;
  uint64_t offset = 0, align = 4;
  for (auto it = std::sregex_iterator(body.begin(), body.end(), field); it != std::sregex_iterator(); ++it) {
    TypeInfo t = typeInfo((*it)[2]);
    offset = roundUp(offset, t.align);
    layout.fields.push_back({(*it)[1], uint32_t(offset), t.scalar, t.components, t.accessors});
    offset += t.size;
    align = std::max<uint64_t>(align, t.align);
  }
  layout.size = uint32_t(roundUp(offset, align));
  return layout;
}

std::vector<uint8_t> packStruct(const StructLayout& layout, const std::unordered_map<std::string, StructValue>& values,
                                const std::vector<std::string>& optional) {
  std::vector<uint8_t> buffer(layout.size, 0);
  for (const auto& [key, value] : values)
    if (std::none_of(layout.fields.begin(), layout.fields.end(), [&](const auto& f) { return f.name == key; }))
      throw std::runtime_error("No field " + key + " in the uniform struct");
  for (const auto& field : layout.fields) {
    auto it = values.find(field.name);
    if (it == values.end()) {
      if (std::find(optional.begin(), optional.end(), field.name) == optional.end())
        throw std::runtime_error("No value for uniform field " + field.name);
      continue;
    }
    const auto& scalars = it->second.scalars;
    if (scalars.size() > field.components.size())
      throw std::runtime_error("Too many values for uniform field " + field.name);
    for (size_t i = 0; i < scalars.size(); i++) {
      uint8_t* dst = buffer.data() + field.offset + field.components[i];
      switch (field.scalar) {
        case StructLayout::Scalar::F32: {
          float x = float(scalars[i]);
          std::memcpy(dst, &x, 4);
          break;
        }
        case StructLayout::Scalar::I32: {
          int32_t x = int32_t(scalars[i]);
          std::memcpy(dst, &x, 4);
          break;
        }
        case StructLayout::Scalar::U32: {
          uint32_t x = uint32_t(int64_t(scalars[i]));
          std::memcpy(dst, &x, 4);
          break;
        }
      }
    }
  }
  return buffer;
}

BufferLayout::BufferLayout(const nlohmann::json& spec, const std::unordered_map<std::string, uint64_t>& units,
                           bool weather) {
  static const std::regex re(R"(^\s*(\d+)?\s*([A-Za-z]\w*)?\s*$)");
  auto evaluate = [&](const std::string& size) {
    std::smatch m;
    if (!std::regex_match(size, m, re) || (!m[1].matched && !m[2].matched))
      throw std::runtime_error("Bad size \"" + size + "\" in buffer layout");
    uint64_t unit = 1;
    if (m[2].matched) {
      auto it = units.find(m[2]);
      if (it == units.end()) throw std::runtime_error("Unknown unit " + m[2].str() + " in buffer layout");
      unit = it->second;
    }
    return (m[1].matched ? std::stoull(m[1]) : 1) * unit;
  };
  auto add = [&](const std::string& name, uint64_t offset, uint64_t size) {
    for (const auto& r : regions_)
      if (r.name == name) throw std::runtime_error("Duplicate region " + name + " in buffer layout");
    regions_.push_back({name, offset, size});
  };
  for (const auto& [buffer, entries] : spec.items()) {
    uint64_t offset = 0;
    for (const auto& entry : entries) {
      const std::string name = entry.at("name");
      const uint64_t size = entry.value("weather", false) && !weather ? 0 : evaluate(entry.at("size"));
      add(name, offset, size);
      uint64_t partOffset = offset;
      for (const auto& part : entry.value("parts", nlohmann::json::array())) {
        const uint64_t partSize = evaluate(part.at("size"));
        add(part.at("name"), partOffset, partSize);
        partOffset += partSize;
      }
      if (partOffset > offset + size) throw std::runtime_error("Parts of " + name + " exceed its size");
      offset += size;
    }
    words_[buffer] = offset;
  }
}

uint64_t BufferLayout::words(const std::string& buffer) const {
  auto it = words_.find(buffer);
  if (it == words_.end()) throw std::runtime_error("Unknown buffer " + buffer);
  return it->second;
}

const BufferLayout::Region& BufferLayout::region(const std::string& name) const {
  for (const auto& r : regions_)
    if (r.name == name) return r;
  throw std::runtime_error("Unknown region " + name);
}

std::string BufferLayout::wgsl() const {
  std::string out;
  for (const auto& r : regions_) out += "const " + r.name + ": u32 = " + std::to_string(r.offset) + "u;\n";
  return out;
}
