// Reads layouts from the shared sources (WGSL and dcgrid_layout.json) so the host never repeats
// offsets the shaders define. native/src/layout.cpp is the same code in C++.

/** WGSL source without comments. */
function stripComments(source: string) {
  return source.replace(/\/\/.*$/gm, "");
}

/** Names of the `@compute` entry points in a WGSL module. */
export function entryPoints(source: string): string[] {
  const re = /@compute\s+@workgroup_size\([^)]*\)\s*fn\s+(\w+)/g;
  return Array.from(stripComments(source).matchAll(re), (m) => m[1]);
}

/**
 * `const <PREFIX>_<NAME>: u32 = <n>u;` declarations, keyed by lower-case NAME. Lets data files name
 * a shader constant ("geometry": "sphere" for GEOMETRY_SPHERE) without repeating its value.
 */
export function wgslEnum(source: string, prefix: string): Record<string, number> {
  const re = new RegExp(`const\\s+${prefix}_(\\w+)\\s*:\\s*u32\\s*=\\s*(\\d+)u\\s*;`, "g");
  return Object.fromEntries(Array.from(stripComments(source).matchAll(re), (m) => [m[1].toLowerCase(), Number(m[2])]));
}

// ------------------------------------------------------------------ uniform structs

type Scalar = "i32" | "u32" | "f32";

interface Field {
  name: string;
  offset: number;
  scalar: Scalar;
  /** Byte offsets of the scalar components, relative to `offset`. */
  components: number[];
}

export interface StructLayout {
  size: number;
  fields: Field[];
}

interface TypeInfo {
  align: number;
  size: number;
  scalar: Scalar;
  components: number[];
}

const roundUp = (x: number, k: number) => Math.ceil(x / k) * k;

/** Layout of a WGSL type in the uniform address space (scalars, vectors and arrays of them). */
function typeInfo(type: string): TypeInfo {
  const array = /^array<\s*(.+?)\s*,\s*(\d+)\s*>$/.exec(type);
  if (array) {
    const element = typeInfo(array[1]);
    const stride = roundUp(element.size, Math.max(element.align, 16));
    const n = Number(array[2]);
    const components = Array.from({ length: n }, (_, i) => element.components.map((c) => i * stride + c)).flat();
    return { align: Math.max(element.align, 16), size: stride * n, scalar: element.scalar, components };
  }
  const vector = /^vec([234])(?:<(i32|u32|f32)>|([iuf]))$/.exec(type);
  if (vector) {
    const n = Number(vector[1]);
    const scalar = (vector[2] ?? `${vector[3]}32`) as Scalar;
    return { align: n === 2 ? 8 : 16, size: 4 * n, scalar, components: Array.from({ length: n }, (_, i) => 4 * i) };
  }
  if (type === "i32" || type === "u32" || type === "f32") return { align: 4, size: 4, scalar: type, components: [0] };
  throw new Error(`Unsupported uniform type ${type}`);
}

/** Layout of `struct <name>` in a WGSL source, following the WGSL uniform layout rules. */
export function structLayout(source: string, name: string): StructLayout {
  const body = new RegExp(`struct\\s+${name}\\s*\\{([^}]*)\\}`).exec(stripComments(source));
  if (!body) throw new Error(`struct ${name} not found`);
  const fields: Field[] = [];
  let offset = 0;
  let align = 4;
  for (const [, fieldName, type] of body[1].matchAll(/(\w+)\s*:\s*(\w+(?:<[^>]*>)?)/g)) {
    const t = typeInfo(type);
    offset = roundUp(offset, t.align);
    fields.push({ name: fieldName, offset, scalar: t.scalar, components: t.components });
    offset += t.size;
    align = Math.max(align, t.align);
  }
  return { size: roundUp(offset, align), fields };
}

export type StructValue = number | boolean | readonly number[];

/**
 * Packs values into a struct by field name. Every field needs a value unless it is listed in
 * `optional` (those stay zero); vectors may get fewer components (a vec3 into a vec4f).
 */
export function packStruct(
  layout: StructLayout,
  values: Record<string, StructValue | undefined>,
  optional: readonly string[] = [],
): ArrayBuffer {
  const buffer = new ArrayBuffer(layout.size);
  const view = new DataView(buffer);
  const known = new Set(layout.fields.map((f) => f.name));
  for (const key of Object.keys(values)) if (!known.has(key)) throw new Error(`No field ${key} in the uniform struct`);
  for (const field of layout.fields) {
    const value = values[field.name];
    if (value === undefined) {
      if (!optional.includes(field.name)) throw new Error(`No value for uniform field ${field.name}`);
      continue;
    }
    const scalars = typeof value === "object" ? value : [+value];
    if (scalars.length > field.components.length)
      throw new Error(`Too many values for uniform field ${field.name} (${scalars.length})`);
    scalars.forEach((x, i) => {
      const o = field.offset + field.components[i];
      if (field.scalar === "f32") view.setFloat32(o, x, true);
      else if (field.scalar === "i32") view.setInt32(o, x, true);
      else view.setUint32(o, x >>> 0, true);
    });
  }
  return buffer;
}

// ------------------------------------------------------------------ storage buffers

/** One buffer of dcgrid_layout.json: consecutive regions, each optionally split into parts. */
export type BufferSpec = { name: string; size: string; weather?: boolean; parts?: { name: string; size: string }[] }[];

export interface BufferLayout {
  /** Offset of a region in 4-byte words. */
  offset(name: string): number;
  /** Size of a region in 4-byte words. */
  size(name: string): number;
  /** Size of a buffer in 4-byte words. */
  words(buffer: string): number;
  /** WGSL constants for every region offset. */
  wgsl(): string;
}

/**
 * Evaluates a layout of storage buffers. Sizes are `"<k> <unit>"`, `"<unit>"` or `"<k>"`, with the
 * units given (such as M and NC); regions marked `weather` are empty unless `weather` is set.
 */
export function bufferLayout(
  spec: Record<string, BufferSpec>,
  units: Record<string, number>,
  weather: boolean,
): BufferLayout {
  const evaluate = (size: string) => {
    const m = /^\s*(\d+)?\s*([A-Za-z]\w*)?\s*$/.exec(size);
    if (!m || (m[1] === undefined && m[2] === undefined)) throw new Error(`Bad size "${size}" in buffer layout`);
    if (m[2] !== undefined && !(m[2] in units)) throw new Error(`Unknown unit ${m[2]} in buffer layout`);
    return Number(m[1] ?? 1) * (m[2] === undefined ? 1 : units[m[2]]);
  };
  const regions = new Map<string, { offset: number; size: number }>();
  const words = new Map<string, number>();
  const add = (name: string, offset: number, size: number) => {
    if (regions.has(name)) throw new Error(`Duplicate region ${name} in buffer layout`);
    regions.set(name, { offset, size });
  };
  for (const [buffer, entries] of Object.entries(spec)) {
    let offset = 0;
    for (const entry of entries) {
      const size = entry.weather && !weather ? 0 : evaluate(entry.size);
      add(entry.name, offset, size);
      let partOffset = offset;
      for (const part of entry.parts ?? []) {
        const partSize = evaluate(part.size);
        add(part.name, partOffset, partSize);
        partOffset += partSize;
      }
      if (partOffset > offset + size) throw new Error(`Parts of ${entry.name} exceed its size`);
      offset += size;
    }
    words.set(buffer, offset);
  }
  const get = (name: string) => {
    const r = regions.get(name);
    if (!r) throw new Error(`Unknown region ${name}`);
    return r;
  };
  return {
    offset: (name) => get(name).offset,
    size: (name) => get(name).size,
    words: (buffer) => {
      const w = words.get(buffer);
      if (w === undefined) throw new Error(`Unknown buffer ${buffer}`);
      return w;
    },
    wgsl: () => Array.from(regions, ([name, r]) => `const ${name}: u32 = ${r.offset}u;\n`).join(""),
  };
}
