//! WGSL to SPIR-V compiler for the Vulkan port, so the native app runs the same shaders as the
//! WebGPU port in web/src/shaders. Grid sizes are injected into the source as constants, so shaders
//! are compiled at runtime when a simulation is built.

use std::ffi::{c_char, CStr, CString};
use std::ptr;

use naga::back::spv;
use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};
use naga::valid::{Capabilities, ValidationFlags, Validator};

#[repr(C)]
pub struct WgslResult {
    /// SPIR-V words, or null on failure.
    pub words: *mut u32,
    pub len: usize,
    /// Error message (null-terminated), or null on success.
    pub error: *mut c_char,
}

/**
 * Removes explicit layout decorations (ArrayStride, Offset, MatrixStride) from types that are not
 * part of a uniform, storage or push constant block. naga decorates every array and struct, and
 * SPIRV-Cross then declares function-local arrays as plain C arrays in Metal, which do not convert to
 * the value arrays it uses elsewhere ("no viable conversion from 'uint[8]' to 'spvUnsafeArray'").
 */
fn strip_local_layouts(words: Vec<u32>) -> Vec<u32> {
    use std::collections::{HashMap, HashSet};
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const ARRAY_STRIDE: u32 = 6;
    const MATRIX_STRIDE: u32 = 7;
    const OFFSET: u32 = 35;
    // Uniform, PushConstant, StorageBuffer, PhysicalStorageBuffer
    const BLOCK_CLASSES: [u32; 4] = [2, 9, 12, 5349];

    let mut instructions = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = ((words[i] >> 16) as usize).max(1);
        instructions.push(i..(i + len).min(words.len()));
        i += len;
    }

    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut roots = Vec::new();
    for r in &instructions {
        let ins = &words[r.clone()];
        match ins[0] & 0xffff {
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY if ins.len() >= 3 => {
                children.insert(ins[1], vec![ins[2]]);
            }
            OP_TYPE_STRUCT if ins.len() >= 2 => {
                children.insert(ins[1], ins[2..].to_vec());
            }
            OP_TYPE_POINTER if ins.len() >= 4 && BLOCK_CLASSES.contains(&ins[2]) => roots.push(ins[3]),
            _ => {}
        }
    }
    let mut laid_out = HashSet::new();
    while let Some(id) = roots.pop() {
        if laid_out.insert(id) {
            roots.extend(children.get(&id).into_iter().flatten().copied());
        }
    }

    let mut out = words[..5.min(words.len())].to_vec();
    for r in instructions {
        let ins = &words[r];
        let strip = match ins[0] & 0xffff {
            OP_DECORATE => ins.len() >= 3 && ins[2] == ARRAY_STRIDE && !laid_out.contains(&ins[1]),
            OP_MEMBER_DECORATE => {
                ins.len() >= 4 && (ins[3] == OFFSET || ins[3] == MATRIX_STRIDE) && !laid_out.contains(&ins[1])
            }
            _ => false,
        };
        if !strip {
            out.extend_from_slice(ins);
        }
    }
    out
}

/// Skip the bounds checks that mirror WebGPU's robust buffer access (for benchmarking).
pub const FLAG_NO_BOUNDS_CHECKS: u32 = 1;

/// Compiles WGSL to SPIR-V words.
pub fn compile(src: &str, flags: u32) -> Result<Vec<u32>, String> {
    let module = naga::front::wgsl::parse_str(src).map_err(|e| e.emit_to_string(src))?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::IMMEDIATES)
        .validate(&module)
        .map_err(|e| e.emit_to_string(src))?;
    let mut options = spv::Options::default();
    options.lang_version = (1, 3);
    // WebGPU clamps out-of-bounds accesses; do the same so both ports behave alike
    let policy = if flags & FLAG_NO_BOUNDS_CHECKS != 0 { BoundsCheckPolicy::Unchecked } else { BoundsCheckPolicy::Restrict };
    options.bounds_check_policies = BoundsCheckPolicies { index: policy, buffer: policy, ..Default::default() };
    let words = spv::write_vec(&module, &info, &options, None).map_err(|e| e.to_string())?;
    Ok(strip_local_layouts(words))
}

/// Compiles a null-terminated WGSL source. Free the result with `wgsl_result_free`.
#[no_mangle]
pub extern "C" fn wgsl_to_spirv(src: *const c_char, flags: u32) -> WgslResult {
    let failure = |msg: String| WgslResult {
        words: ptr::null_mut(),
        len: 0,
        error: CString::new(msg.replace('\0', " ")).unwrap().into_raw(),
    };
    if src.is_null() {
        return failure("null source".into());
    }
    let src = match unsafe { CStr::from_ptr(src) }.to_str() {
        Ok(s) => s,
        Err(e) => return failure(e.to_string()),
    };
    match std::panic::catch_unwind(|| compile(src, flags)) {
        Ok(Ok(words)) => {
            let mut words = words.into_boxed_slice();
            let result = WgslResult { words: words.as_mut_ptr(), len: words.len(), error: ptr::null_mut() };
            std::mem::forget(words);
            result
        }
        Ok(Err(msg)) => failure(msg),
        Err(_) => failure("naga panicked while compiling the shader".into()),
    }
}

#[no_mangle]
pub extern "C" fn wgsl_result_free(result: WgslResult) {
    unsafe {
        if !result.words.is_null() {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(result.words, result.len)));
        }
        if !result.error.is_null() {
            drop(CString::from_raw(result.error));
        }
    }
}
