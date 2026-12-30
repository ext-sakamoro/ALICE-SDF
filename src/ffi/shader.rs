//! FFI functions for GPU shader code generation (WGSL, HLSL, GLSL).
//!
//! Author: Moroya Sakamoto

#[cfg(any(feature = "gpu", feature = "hlsl", feature = "glsl"))]
use super::guard::{ffi_guard, set_last_error};
#[cfg(any(feature = "gpu", feature = "hlsl", feature = "glsl"))]
use super::registry::get_node;
#[cfg(any(feature = "gpu", feature = "hlsl", feature = "glsl"))]
use super::types::*;
#[cfg(any(feature = "gpu", feature = "hlsl", feature = "glsl"))]
use std::ffi::CString;
#[cfg(any(feature = "gpu", feature = "hlsl", feature = "glsl"))]
use std::ptr;

// ============================================================================
// Shader Generation
// ============================================================================

/// The result for a tree the transpiler refuses: its text (with the node's name) goes to
/// `alice_sdf_last_error`
#[cfg(any(feature = "gpu", feature = "hlsl", feature = "glsl"))]
fn refused(e: &crate::compiled::TranspileError) -> StringResult {
    set_last_error(e.to_string());
    StringResult {
        data: ptr::null_mut(),
        len: 0,
        result: SdfResult::CompileError,
    }
}

/// Generate WGSL shader code
///
/// A tree with a node that has no shader text returns `CompileError`, with the node's name in
/// `alice_sdf_last_error`
#[cfg_attr(not(test), no_mangle)]
#[cfg(feature = "gpu")]
pub extern "C" fn alice_sdf_to_wgsl(node: SdfHandle) -> StringResult {
    ffi_guard(
        StringResult {
            data: std::ptr::null_mut(),
            len: 0,
            result: SdfResult::Unknown,
        },
        || {
            let sdf_node = match get_node(node) {
                Some(n) => n,
                None => {
                    return StringResult {
                        data: ptr::null_mut(),
                        len: 0,
                        result: SdfResult::InvalidHandle,
                    }
                }
            };

            let shader = match crate::compiled::WgslShader::try_transpile(
                &sdf_node,
                crate::compiled::TranspileMode::Hardcoded,
            ) {
                Ok(shader) => shader,
                Err(e) => return refused(&e),
            };
            match CString::new(shader.source.clone()) {
                Ok(s) => {
                    let len = shader.source.len() as u32;
                    StringResult {
                        data: s.into_raw(),
                        len,
                        result: SdfResult::Ok,
                    }
                }
                Err(_) => StringResult {
                    data: ptr::null_mut(),
                    len: 0,
                    result: SdfResult::Unknown,
                },
            }
        },
    )
}

/// Generate HLSL shader code
///
/// A tree with a node that has no shader text returns `CompileError`, with the node's name in
/// `alice_sdf_last_error`
#[cfg_attr(not(test), no_mangle)]
#[cfg(feature = "hlsl")]
pub extern "C" fn alice_sdf_to_hlsl(node: SdfHandle) -> StringResult {
    ffi_guard(
        StringResult {
            data: std::ptr::null_mut(),
            len: 0,
            result: SdfResult::Unknown,
        },
        || {
            let sdf_node = match get_node(node) {
                Some(n) => n,
                None => {
                    return StringResult {
                        data: ptr::null_mut(),
                        len: 0,
                        result: SdfResult::InvalidHandle,
                    }
                }
            };

            let shader = match crate::compiled::HlslShader::try_transpile(
                &sdf_node,
                crate::compiled::HlslTranspileMode::Hardcoded,
            ) {
                Ok(shader) => shader,
                Err(e) => return refused(&e),
            };
            match CString::new(shader.source.clone()) {
                Ok(s) => {
                    let len = shader.source.len() as u32;
                    StringResult {
                        data: s.into_raw(),
                        len,
                        result: SdfResult::Ok,
                    }
                }
                Err(_) => StringResult {
                    data: ptr::null_mut(),
                    len: 0,
                    result: SdfResult::Unknown,
                },
            }
        },
    )
}

/// Generate GLSL shader code
///
/// A tree with a node that has no shader text returns `CompileError`, with the node's name in
/// `alice_sdf_last_error`
#[cfg_attr(not(test), no_mangle)]
#[cfg(feature = "glsl")]
pub extern "C" fn alice_sdf_to_glsl(node: SdfHandle) -> StringResult {
    ffi_guard(
        StringResult {
            data: std::ptr::null_mut(),
            len: 0,
            result: SdfResult::Unknown,
        },
        || {
            let sdf_node = match get_node(node) {
                Some(n) => n,
                None => {
                    return StringResult {
                        data: ptr::null_mut(),
                        len: 0,
                        result: SdfResult::InvalidHandle,
                    }
                }
            };

            let shader = match crate::compiled::GlslShader::try_transpile(
                &sdf_node,
                crate::compiled::GlslTranspileMode::Hardcoded,
            ) {
                Ok(shader) => shader,
                Err(e) => return refused(&e),
            };
            match CString::new(shader.source.clone()) {
                Ok(s) => {
                    let len = shader.source.len() as u32;
                    StringResult {
                        data: s.into_raw(),
                        len,
                        result: SdfResult::Ok,
                    }
                }
                Err(_) => StringResult {
                    data: ptr::null_mut(),
                    len: 0,
                    result: SdfResult::Unknown,
                },
            }
        },
    )
}
