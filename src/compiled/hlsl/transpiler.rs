//! HLSL Transpiler: SDF to High-Level Shading Language (Deep Fried Edition)
//!
//! This module converts SDF node trees to HLSL code for Unreal Engine 5,
//! DirectX, and other HLSL-compatible environments.
//!
//! # Deep Fried Optimizations
//!
//! - **Division Exorcism**: Replaces `/k` with `* inv_k` in smooth ops
//! - **Inline Smooth Ops**: Pre-computes reciprocals at transpile time
//! - **FMA-friendly**: Structures operations for GPU FMA units
//! - **Dynamic Parameters**: Constants read from cbuffer for zero-latency updates
//!
//! # Usage in Unreal Engine 5
//!
//! 1. Create a Custom Material Expression node
//! 2. Paste the generated HLSL code
//! 3. Connect the world position to `p` input
//!
//! Author: Moroya Sakamoto

use super::super::transpiler_common::ShaderLang;
use super::super::transpiler_common::TranspileError;
use crate::types::SdfNode;

// ============================================================================
// HlslLang: ShaderLang trait implementation for HLSL
// ============================================================================

/// Marker type for HLSL shader language syntax
pub struct HlslLang;

impl crate::compiled::transpiler_common::private::Sealed for HlslLang {}

impl ShaderLang for HlslLang {
    const NAME: &'static str = "hlsl";

    fn vec2_ctor(x: &str, y: &str) -> String {
        format!("float2({}, {})", x, y)
    }
    fn vec3_ctor(x: &str, y: &str, z: &str) -> String {
        format!("float3({}, {}, {})", x, y, z)
    }
    fn vec4_ctor(x: &str, y: &str, z: &str, w: &str) -> String {
        format!("float4({}, {}, {}, {})", x, y, z, w)
    }
    fn vec2_zero() -> &'static str {
        "float2(0.0, 0.0)"
    }
    fn vec3_zero() -> &'static str {
        "float3(0.0, 0.0, 0.0)"
    }
    fn vec2_splat(v: &str) -> String {
        format!("float2({0}, {0})", v)
    }
    fn vec3_splat(v: &str) -> String {
        format!("float3({0}, {0}, {0})", v)
    }
    fn decl_float(name: &str, expr: &str) -> String {
        format!("    precise float {} = {};\n", name, expr)
    }
    fn decl_vec2(name: &str, expr: &str) -> String {
        format!("    precise float2 {} = {};\n", name, expr)
    }
    fn decl_vec3(name: &str, expr: &str) -> String {
        format!("    precise float3 {} = {};\n", name, expr)
    }
    fn decl_mut_float(name: &str, expr: &str) -> String {
        format!("    precise float {} = {};\n", name, expr)
    }
    fn decl_mut_vec2(name: &str, expr: &str) -> String {
        format!("    precise float2 {} = {};\n", name, expr)
    }
    fn decl_mut_vec3(name: &str, expr: &str) -> String {
        format!("    precise float3 {} = {};\n", name, expr)
    }
    fn decl_mut_float_typed(name: &str) -> String {
        format!("    precise float {};\n", name)
    }
    fn decl_mut_vec3_typed(name: &str) -> String {
        format!("    precise float3 {};\n", name)
    }
    fn select_expr(cond: &str, true_val: &str, false_val: &str) -> String {
        format!("(({}) ? {} : {})", cond, true_val, false_val)
    }
    fn modulo_expr(a: &str, b: &str) -> String {
        // Floor modulo like the CPU law (`p_mod1_r`) and GLSL `mod()`; HLSL
        // `fmod` is truncated (sign of the dividend).
        format!("(({a}) - ({b}) * floor(({a}) / ({b})))")
    }
    fn mix_expr(a: &str, b: &str, t: &str) -> String {
        // HLSL has no `mix`.
        format!("lerp({a}, {b}, {t})")
    }
    fn cast_float(expr: &str) -> String {
        format!("(float)({})", expr)
    }
    fn cast_int(expr: &str) -> String {
        format!("(int)({})", expr)
    }
    fn decl_int(name: &str, expr: &str) -> String {
        format!("    int {name} = {expr};\n")
    }
    fn global_float_array(name: &str, values: &[f32]) -> String {
        let n = values.len();
        let items: Vec<String> = values
            .iter()
            .map(|v| super::super::transpiler_common::lit(*v))
            .collect();
        format!(
            "static const float {name}[{n}] = {{ {} }};\n",
            items.join(", ")
        )
    }
    fn global_float_at_fn(name: &str, arr: &str) -> String {
        format!(
            "float {name}(int i) {{\n{}    return v;\n}}\n",
            Self::decl_float("v", &format!("{arr}[i]"))
        )
    }
    fn global_polygon_2d_fn(name: &str, at: &dyn Fn(&str) -> String, n: usize) -> String {
        super::super::loft_shader::precise_c_like(
            &format!(
            "float {name}(float2 q) {{\n    float2 v0 = float2({a0}, {a1});\n    float d = dot(q - v0, q - v0);\n    float s = 1.0;\n    int j = {last};\n    for (int i = 0; i < {n}; i++) {{\n        float2 vi = float2({ai0}, {ai1});\n        float2 vj = float2({aj0}, {aj1});\n        float2 e = vj - vi;\n        float2 w = q - vi;\n        float2 b = w - e * clamp(dot(w, e) / dot(e, e), 0.0, 1.0);\n        d = min(d, dot(b, b));\n        bool c1 = q.y >= vi.y;\n        bool c2 = q.y < vj.y;\n        bool c3 = e.x * w.y > e.y * w.x;\n        if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) {{ s = -s; }}\n        j = i;\n    }}\n    return s * sqrt(d);\n}}\n",
            a0 = at("0"),
            a1 = at("1"),
            ai0 = at("2 * i"),
            ai1 = at("2 * i + 1"),
            aj0 = at("2 * j"),
            aj1 = at("2 * j + 1"),
            last = n - 1
            ),
            "precise",
        )
    }
    fn global_section_stack(
        name: &str,
        st: &super::super::transpiler_common::SectionStackData,
    ) -> String {
        super::super::loft_shader::precise_c_like(
            &super::super::transpiler_common::c_like_section_stack(
                name,
                st,
                "float2",
                &|n, c, v| format!("static const float {n}[{c}] = {{ {v} }};\n"),
                &|n, c, v| format!("static const int {n}[{c}] = {{ {v} }};\n"),
            ),
            "precise",
        )
        .replace("vec3_t", "float3")
    }
    fn global_vec3_fn(name: &str, body: &str) -> String {
        format!("float3 {name}(float3 p) {{\n{body}}}\n")
    }
    fn for_loop_int(name: &str, init: i32, cond: &str, incr: &str) -> String {
        format!("    for (int {} = {}; {}; {}) {{\n", name, init, cond, incr)
    }
    fn param_dynamic(vec_idx: usize, comp: &str) -> String {
        format!("params[{}].{}", vec_idx, comp)
    }
    fn func_signature() -> &'static str {
        "float sdf_eval(float3 p) {"
    }
    const CAPSULE_DEGENERATE_GUARD: bool = true;
    const CAPSULE_RE_EMIT_PARAMS: bool = true;
    fn helper_source(name: &str) -> Option<&'static str> {
        match name {
            n if n.starts_with("alice_smin_") => crate::operations::smooth_blend_helper_hlsl(n),
            "quat_rotate" => Some(HELPER_QUAT_ROTATE),
            "alice_atan2" => Some(HELPER_ALICE_ATAN2),
            "hash_noise" => Some(HELPER_HASH_NOISE),
            "taper_bound" => Some(HELPER_TAPER_BOUND),
            "perlin_noise" => Some(HELPER_PERLIN_NOISE),
            "sdf_rounded_cone" => Some(HELPER_SDF_ROUNDED_CONE),
            "sdf_pyramid" => Some(HELPER_SDF_PYRAMID),
            "sdf_octahedron" => Some(HELPER_SDF_OCTAHEDRON),
            "sdf_hex_prism" => Some(HELPER_SDF_HEX_PRISM),
            "sdf_link" => Some(HELPER_SDF_LINK),
            "sdf_triangle" => Some(HELPER_SDF_TRIANGLE),
            "sdf_bezier" => Some(HELPER_SDF_BEZIER),
            "sdf_tapered_bezier" => Some(HELPER_SDF_TAPERED_BEZIER),
            "sdf_capped_cone" => Some(HELPER_SDF_CAPPED_CONE),
            "sdf_capped_torus" => Some(HELPER_SDF_CAPPED_TORUS),
            "sdf_rounded_cylinder" => Some(HELPER_SDF_ROUNDED_CYLINDER),
            "sdf_triangular_prism" => Some(HELPER_SDF_TRIANGULAR_PRISM),
            "sdf_cut_sphere" => Some(HELPER_SDF_CUT_SPHERE),
            "sdf_cut_hollow_sphere" => Some(HELPER_SDF_CUT_HOLLOW_SPHERE),
            "sdf_death_star" => Some(HELPER_SDF_DEATH_STAR),
            "sdf_solid_angle" => Some(HELPER_SDF_SOLID_ANGLE),
            "sdf_rhombus" => Some(HELPER_SDF_RHOMBUS),
            "sdf_horseshoe" => Some(HELPER_SDF_HORSESHOE),
            "sdf_vesica" => Some(HELPER_SDF_VESICA),
            "sdf_infinite_cone" => Some(HELPER_SDF_INFINITE_CONE),
            "sdf_heart" => Some(HELPER_SDF_HEART),
            "sdf_tube" => Some(HELPER_SDF_TUBE),
            "sdf_barrel" => Some(HELPER_SDF_BARREL),
            "sdf_diamond" => Some(HELPER_SDF_DIAMOND),
            "sdf_chamfered_cube" => Some(HELPER_SDF_CHAMFERED_CUBE),
            "sdf_superellipsoid" => Some(HELPER_SDF_SUPERELLIPSOID),
            "sdf_rounded_x" => Some(HELPER_SDF_ROUNDED_X),
            "sdf_pie" => Some(HELPER_SDF_PIE),
            "columns" => Some(HELPER_COLUMNS),
            "icosahedral_fold" => Some(HELPER_ICOSAHEDRAL_FOLD),
            "octant_mirror" => Some(HELPER_OCTANT_MIRROR),
            "sdf_trapezoid" => Some(HELPER_SDF_TRAPEZOID),
            "sdf_parallelogram" => Some(HELPER_SDF_PARALLELOGRAM),
            "sdf_tunnel" => Some(HELPER_SDF_TUNNEL),
            "sdf_uneven_capsule" => Some(HELPER_SDF_UNEVEN_CAPSULE),
            "sdf_egg" => Some(HELPER_SDF_EGG),
            "sdf_arc_shape" => Some(HELPER_SDF_ARC_SHAPE),
            "sdf_moon" => Some(HELPER_SDF_MOON),
            "sdf_cross_shape" => Some(HELPER_SDF_CROSS_SHAPE),
            "sdf_blobby_cross" => Some(HELPER_SDF_BLOBBY_CROSS),
            "sdf_parabola_segment" => Some(HELPER_SDF_PARABOLA_SEGMENT),
            "sdf_regular_polygon" => Some(HELPER_SDF_REGULAR_POLYGON),
            "sdf_star_polygon" => Some(HELPER_SDF_STAR_POLYGON),
            "sdf_stairs" => Some(HELPER_SDF_STAIRS),
            "sdf_helix" => Some(HELPER_SDF_HELIX),
            "sdf_ellipsoid" => Some(HELPER_SDF_ELLIPSOID),
            "bezier_distance_2d" => Some(HELPER_BEZIER_DISTANCE_2D),
            "sdf_tetrahedron" => Some(HELPER_SDF_TETRAHEDRON),
            "sdf_dodecahedron" => Some(HELPER_SDF_DODECAHEDRON),
            "sdf_icosahedron" => Some(HELPER_SDF_ICOSAHEDRON),
            "sdf_truncated_octahedron" => Some(HELPER_SDF_TRUNCATED_OCTAHEDRON),
            "sdf_truncated_icosahedron" => Some(HELPER_SDF_TRUNCATED_ICOSAHEDRON),
            _ => None,
        }
    }
}

/// Transpilation mode for HLSL
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HlslTranspileMode {
    /// Constants are baked into the shader (Fastest execution, requires recompile on change)
    Hardcoded,
    /// Constants are read from a constant buffer (Fast update via cbuffer, good execution)
    Dynamic,
}

/// Generated HLSL shader code
#[derive(Debug, Clone)]
pub struct HlslShader {
    /// The generated HLSL source code
    pub source: String,
    /// Number of helper functions generated
    pub helper_count: usize,
    /// Initial parameter values (empty for Hardcoded mode)
    pub param_layout: Vec<f32>,
    /// Transpilation mode used
    pub mode: HlslTranspileMode,
}

impl HlslShader {
    /// Transpile an SDF node tree to HLSL with the specified mode
    ///
    /// # Panics
    ///
    /// When [`Self::try_transpile`] refuses the tree (a loft or stack whose data reads the emit
    /// cannot prove inside their arrays; not reachable for trees built through the constructors)
    pub fn transpile(node: &SdfNode, mode: HlslTranspileMode) -> Self {
        Self::try_transpile(node, mode).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Self::transpile`], refusing a tree whose data reads the emit cannot prove in range
    ///
    /// # Errors
    ///
    /// [`TranspileError`] naming each read whose proven index range leaves its array
    pub fn try_transpile(node: &SdfNode, mode: HlslTranspileMode) -> Result<Self, TranspileError> {
        Self::transpile_reads(node, mode, false)
    }

    /// [`Self::try_transpile`] with every loft and stack data read written as
    /// `ALICE_RD(array, index, lo, hi)`, a macro the host defines (`lo..=hi` the index range the
    /// emit proved for that read): tests run the text with a counting macro to show no read leaves
    /// its range. Not a shader for a GPU
    ///
    /// # Errors
    ///
    /// As [`Self::try_transpile`]
    pub fn try_transpile_checked(
        node: &SdfNode,
        mode: HlslTranspileMode,
    ) -> Result<Self, TranspileError> {
        Self::transpile_reads(node, mode, true)
    }

    fn transpile_reads(
        node: &SdfNode,
        mode: HlslTranspileMode,
        checked: bool,
    ) -> Result<Self, TranspileError> {
        let mut transpiler = HlslTranspiler::new(mode);
        transpiler.checked_reads = checked;
        let body = transpiler.transpile_node(node, "p");
        TranspileError::from_reads(std::mem::take(&mut transpiler.read_errors))?;
        let source = transpiler.generate_shader(&body);
        Ok(Self {
            source,
            helper_count: transpiler.helper_functions.len(),
            param_layout: transpiler.params,
            mode,
        })
    }

    /// Extract parameter values from an SDF node tree
    ///
    /// Returns the same parameter layout as produced by `transpile()` in Dynamic mode.
    /// Use this to update the constant buffer without recompiling the shader.
    pub fn extract_params(node: &SdfNode) -> Vec<f32> {
        let mut transpiler = HlslTranspiler::new(HlslTranspileMode::Dynamic);
        let _ = transpiler.transpile_node(node, "p");
        transpiler.params
    }

    /// Generate HLSL for UE5 Custom Material Expression
    ///
    /// Returns the **body** of a Custom node in UE5's Material Editor: add one
    /// input named `p` (world position, `float3`) and set the output type to
    /// `CMOT Float 1`.
    ///
    /// UE pastes the body inside a function it generates, and HLSL does not
    /// allow a function definition inside another function. The body therefore
    /// defines a local `struct AliceSdfCustomNode` whose member functions are
    /// the helpers and `sdf_eval`, then returns `sdf_eval(p)` through an
    /// instance of it. The module-scope data arrays of the shader (lattice
    /// control points, heightmaps) become `static const` locals of the member
    /// functions that read them. The distance is that of
    /// [`Self::export_ue5_material_function`].
    ///
    /// In Dynamic mode the member functions read the global `params` array
    /// (`float4 params[]`), which the Custom node cannot declare: bind it from
    /// an include file or a custom cbuffer.
    pub fn to_ue5_custom_node(&self) -> String {
        let dynamic_note = if self.mode == HlslTranspileMode::Dynamic {
            "// NOTE: Dynamic mode - parameters are read from the global `float4 params[]`.\n// Declare it (e.g. cbuffer SdfParams) in an include file; a Custom node body cannot.\n"
        } else {
            ""
        };

        format!(
            r"// ALICE-SDF Generated HLSL for UE5 Custom Node
// Input: float3 p (World Position)
// Output: float (SDF Distance)
{dynamic_note}
struct AliceSdfCustomNode {{
{members}}};
AliceSdfCustomNode alice_sdf_custom_node;
return alice_sdf_custom_node.sdf_eval(p);
",
            dynamic_note = dynamic_note,
            members = struct_members(&self.source)
        )
    }

    /// Generate an HLSL file for a Unity Shader Graph Custom Function node
    ///
    /// Save the output as e.g. `Assets/Shaders/SdfEval.hlsl` and use it in a
    /// Custom Function node with **Type: File**, **Name: `SdfEval`**, one input
    /// `p` (`Vector 3`) and one output `distance` (`Float`). The entry point is
    /// `void SdfEval_float(float3 p, out float distance)`, the signature
    /// Shader Graph calls for float precision.
    ///
    /// In Dynamic mode the parameters are the global `float4 _SdfParams[1024]`
    /// (set it with `Material.SetVectorArray("_SdfParams", ..)`), laid out as
    /// [`Self::extract_params`].
    pub fn to_unity_custom_function(&self) -> String {
        let (params_begin, params_end) = unity_params(self.mode);
        format!(
            r"// ALICE-SDF Generated HLSL for Unity Shader Graph Custom Function
// Custom Function node: Type = File, Name = SdfEval
// Input: float3 p (World Position)
// Output: float distance (SDF Distance)

#ifndef ALICE_SDF_SDFEVAL_INCLUDED
#define ALICE_SDF_SDFEVAL_INCLUDED

{params_begin}{source}
void SdfEval_float(float3 p, out float distance) {{
    precise float alice_d = sdf_eval(p);
    distance = alice_d;
}}
{params_end}
#endif // ALICE_SDF_SDFEVAL_INCLUDED
",
            source = self.source
        )
    }

    /// Export as a Unity Shader Graph Custom Function file (`.hlsl`)
    ///
    /// Place the output in `Assets/Shaders/AliceSdf.hlsl` and reference it in a
    /// Custom Function node with **Type: File**, **Name: `AliceSdf`**, input
    /// `Position` (`Vector 3`), outputs `Distance` (`Float`) and `Normal`
    /// (`Vector 3`). `AliceSdf_float` and `AliceSdf_half` are both defined, so
    /// the node works at either precision. The normal is a central difference
    /// with `e = 0.001`.
    ///
    /// In Dynamic mode the parameters are the global `float4 _SdfParams[1024]`,
    /// laid out as [`Self::extract_params`].
    pub fn export_unity_shader_graph(&self) -> String {
        let (params_begin, params_end) = unity_params(self.mode);
        format!(
            r"// ALICE-SDF Custom Function for Unity Shader Graph
// Generated by ALICE-SDF Compiler
// Usage: Custom Function node -> Type: File -> Source: AliceSdf.hlsl
//        Name: AliceSdf
//        Inputs: float3 Position
//        Outputs: float Distance, float3 Normal

#ifndef ALICE_SDF_INCLUDED
#define ALICE_SDF_INCLUDED

{params_begin}{source}
void AliceSdf_float(float3 Position, out float Distance, out float3 Normal) {{
    precise float alice_d = sdf_eval(Position);
    Distance = alice_d;

    // Central difference normal
    precise float e = 0.001;
    precise float3 n = normalize(float3(
        sdf_eval(Position + float3(e,0,0)) - sdf_eval(Position - float3(e,0,0)),
        sdf_eval(Position + float3(0,e,0)) - sdf_eval(Position - float3(0,e,0)),
        sdf_eval(Position + float3(0,0,e)) - sdf_eval(Position - float3(0,0,e))
    ));
    Normal = n;
}}

void AliceSdf_half(float3 Position, out half Distance, out half3 Normal) {{
    precise float d;
    precise float3 n;
    AliceSdf_float(Position, d, n);
    Distance = d;
    Normal = n;
}}
{params_end}
#endif // ALICE_SDF_INCLUDED
",
            source = self.source
        )
    }

    /// Generate a complete HLSL compute shader for batch evaluation
    pub fn to_compute_shader(&self) -> String {
        crate::provenance::tagged_shader(&self.to_compute_shader_text())
    }

    fn to_compute_shader_text(&self) -> String {
        let params_decl = if self.mode == HlslTranspileMode::Dynamic {
            "\ncbuffer SdfParams : register(b1) {\n    float4 params[1024]; // 4096 scalar floats\n};\n"
        } else {
            ""
        };

        format!(
            r"// ALICE-SDF Generated HLSL Compute Shader ({mode:?} Mode)

struct InputPoint {{
    float x, y, z, _pad;
}};

struct OutputDistance {{
    float distance, _pad1, _pad2, _pad3;
}};

StructuredBuffer<InputPoint> input_points : register(t0);
RWStructuredBuffer<OutputDistance> output_distances : register(u0);
cbuffer Constants : register(b0) {{
    uint point_count;
}};
{params_decl}
{source}

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    if (id.x >= point_count) return;

    InputPoint pt = input_points[id.x];
    precise float3 p = float3(pt.x, pt.y, pt.z);
    output_distances[id.x].distance = sdf_eval(p);
}}
",
            mode = self.mode,
            params_decl = params_decl,
            source = self.source
        )
    }

    /// Get the SDF evaluation function only (for embedding in custom shaders)
    pub fn get_eval_function(&self) -> &str {
        &self.source
    }

    /// Export as UE5 Material Function (.ush include file)
    ///
    /// Generates an HLSL file that can be imported as a Material Function in UE5.
    /// Place the output in `Engine/Shaders/Private/` or your project's shader directory,
    /// then reference it via a Custom Expression or Material Function Library.
    pub fn export_ue5_material_function(&self) -> String {
        let params_section = if self.mode == HlslTranspileMode::Dynamic {
            "// Dynamic parameters - bind via Material Parameter Collection\ncbuffer SdfParams : register(b1) {\n    float4 params[1024];\n};\n\n"
        } else {
            ""
        };

        format!(
            r#"// ALICE-SDF Material Function (UE5)
// Generated by ALICE-SDF Compiler
// Usage: #include "/Project/AliceSdf/MF_AliceSdf.ush"
//
// float dist = AliceSdf_Eval(WorldPosition);
// float3 normal = AliceSdf_Normal(WorldPosition);

#pragma once

{params_section}{source}

// Material Function entry point
float AliceSdf_Eval(float3 WorldPosition) {{
    precise float d = sdf_eval(WorldPosition);
    return d;
}}

// Analytic normal via central differences
float3 AliceSdf_Normal(float3 p) {{
    const float e = 0.001;
    precise float3 n = normalize(float3(
        sdf_eval(p + float3(e,0,0)) - sdf_eval(p - float3(e,0,0)),
        sdf_eval(p + float3(0,e,0)) - sdf_eval(p - float3(0,e,0)),
        sdf_eval(p + float3(0,0,e)) - sdf_eval(p - float3(0,0,e))
    ));
    return n;
}}
"#,
            params_section = params_section,
            source = self.source
        )
    }
}

/// The Dynamic-mode parameter declaration of the Unity outputs and its undo.
///
/// The emitted functions read `params[i].c`; Unity binds arrays by name, so the
/// global is `_SdfParams` and `params` is a macro for it only inside the file
/// (`#undef` after the last function, so it cannot leak into the includer).
const fn unity_params(mode: HlslTranspileMode) -> (&'static str, &'static str) {
    match mode {
        HlslTranspileMode::Dynamic => (
            "// Dynamic parameters - set with Material.SetVectorArray(\"_SdfParams\", ..)\nfloat4 _SdfParams[1024];\n#define params _SdfParams\n\n",
            "\n#undef params\n",
        ),
        HlslTranspileMode::Hardcoded => ("", ""),
    }
}

/// Brace depth change of one line of emitted HLSL, ignoring `//` comments.
fn brace_delta(line: &str) -> i64 {
    let code = line.find("//").map_or(line, |i| &line[..i]);
    code.chars().fold(0, |d, c| match c {
        '{' => d + 1,
        '}' => d - 1,
        _ => d,
    })
}

/// `true` when `text` contains `name` as a whole identifier.
fn mentions(text: &str, name: &str) -> bool {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    text.match_indices(name).any(|(i, _)| {
        let before = text[..i].chars().next_back().is_none_or(|c| !ident(c));
        let after = text[i + name.len()..]
            .chars()
            .next()
            .is_none_or(|c| !ident(c));
        before && after
    })
}

/// Rewrite a module-scope HLSL source (helpers, data arrays, functions,
/// `sdf_eval`) as the member list of a struct for a UE Custom node body.
///
/// Functions are kept verbatim (inside a struct, member functions may call
/// each other in any order). Every module-scope `static const float NAME[N]`
/// array is moved into the body of each function that names it, as a
/// function-local `static const`, because a struct cannot hold an initialised
/// array member.
fn struct_members(source: &str) -> String {
    let mut arrays: Vec<(String, &str)> = Vec::new();
    let mut lines: Vec<&str> = Vec::new();
    for line in source.lines() {
        let rest = line
            .strip_prefix("static const float ")
            .or_else(|| line.strip_prefix("static const int "));
        if let Some(bracket) = rest.and_then(|r| r.find('[').map(|b| &r[..b])) {
            arrays.push((bracket.to_string(), line));
            continue;
        }
        lines.push(line);
    }

    // Top-level functions: (line where depth goes 0 -> 1, line where it returns to 0).
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut depth = 0_i64;
    let mut open = None;
    for (i, line) in lines.iter().enumerate() {
        let next = depth + brace_delta(line);
        if depth == 0 && next > 0 {
            open = Some(i);
        }
        if depth > 0 && next == 0 {
            if let Some(o) = open.take() {
                spans.push((o, i));
            }
        }
        depth = next;
    }

    let mut out = String::new();
    let mut span_iter = spans.iter().peekable();
    for (i, line) in lines.iter().enumerate() {
        out.push_str(line);
        out.push('\n');
        if let Some(&&(o, c)) = span_iter.peek() {
            if o == i {
                let body = lines[o..=c].join("\n");
                for (name, decl) in &arrays {
                    if mentions(&body, name) {
                        out.push_str("    ");
                        out.push_str(decl);
                        out.push('\n');
                    }
                }
                span_iter.next();
            }
        }
    }
    out
}

/// Internal transpiler state
struct HlslTranspiler {
    /// Counter for generating unique variable names
    var_counter: usize,
    /// Helper functions that need to be included
    helper_functions: Vec<&'static str>,
    /// Transpilation mode
    mode: HlslTranspileMode,
    /// Collected parameter values (Dynamic mode)
    params: Vec<f32>,
    /// Module-scope data / functions emitted before the entry point
    globals: String,
    checked_reads: bool,
    read_errors: Vec<String>,
}

impl HlslTranspiler {
    const fn new(mode: HlslTranspileMode) -> Self {
        Self {
            var_counter: 0,
            helper_functions: Vec::new(),
            mode,
            params: Vec::new(),
            globals: String::new(),
            checked_reads: false,
            read_errors: Vec::new(),
        }
    }

    fn transpile_node(&mut self, node: &SdfNode, point_var: &str) -> String {
        use super::super::transpiler_common::{GenericTranspiler, TranspileModeLang};
        let mode = match self.mode {
            HlslTranspileMode::Hardcoded => TranspileModeLang::Hardcoded,
            HlslTranspileMode::Dynamic => TranspileModeLang::Dynamic,
        };
        let mut generic: GenericTranspiler<HlslLang> = GenericTranspiler::new(mode);
        generic.var_counter = self.var_counter;
        generic.params = std::mem::take(&mut self.params);
        generic.helper_functions = std::mem::take(&mut self.helper_functions);
        generic.globals = std::mem::take(&mut self.globals);
        generic.checked_reads = self.checked_reads;
        let body = generic.transpile_node(node, point_var);
        self.read_errors.append(&mut generic.read_errors);
        self.globals = generic.globals;
        self.var_counter = generic.var_counter;
        self.params = generic.params;
        self.helper_functions = generic.helper_functions;
        body
    }

    fn generate_shader(&self, body: &str) -> String {
        use super::super::transpiler_common::{GenericTranspiler, TranspileModeLang};
        // Assembled by the language-generic `GenericTranspiler::generate_shader`
        // (helpers from `ShaderLang::helper_source`, then the module-scope
        // globals, then `sdf_eval`) so the three languages share one layout.
        let mut generic: GenericTranspiler<HlslLang> =
            GenericTranspiler::new(TranspileModeLang::Hardcoded);
        generic.helper_functions.clone_from(&self.helper_functions);
        generic.globals.clone_from(&self.globals);
        generic.generate_shader(body)
    }
}

// Helper function definitions for HLSL
const HELPER_TAPER_BOUND: &str = r"// Same law as `alice_sdf::compiled::real::taper_bound` (Jacobian ball + cone ∩ slab).
float alice_taper_bound(float d, float3 p, float factor, float rx, float ry) {
    precise float fa = abs(factor);
    if (fa == 0.0) { return d; }
    precise float den_abs = max(abs(1.0 - p.y * factor), 1e-6);
    precise float s = 1.0 / den_abs;
    precise float rho = sqrt(p.x * p.x + p.z * p.z);
    precise float d_abs = abs(d);
    precise float j0 = max(s, 1.0) + fa * s * s * rho;
    precise float r = min(d_abs / j0, den_abs / (fa + fa));
    precise float den1 = max(den_abs - fa * r, 1e-6);
    precise float s1 = 1.0 / den1;
    precise float j1 = max(s1, 1.0) + fa * s1 * s1 * (rho + r);
    precise float mag = min(d_abs / j1, r);
    precise float d_j = (d < 0.0) ? -mag : mag;
    if (rx >= 1e30 || ry >= 1e30) { return d_j; }
    precise float k = rx * fa;
    precise float inv_n = 1.0 / sqrt(1.0 + k * k);
    precise float big_y = p.y - 1.0 / factor;
    precise float d_cone = (rho - k * abs(big_y)) * inv_n;
    precise float d_slab = abs(p.y) - ry;
    precise float d_region = max(d_cone, d_slab);
    precise float alice_r = (d < 0.0) ? d_j : max(d_j, d_region);
    return alice_r;
}";

const HELPER_HASH_NOISE: &str = crate::modifiers::HASH_NOISE_HLSL;

const HELPER_PERLIN_NOISE: &str = r"uint alice_perlin_hash(int x, int y, int z, uint seed) {
    uint h = seed;
    h ^= asuint(x);
    h *= 0x85EBCA6Bu;
    h ^= asuint(y);
    h *= 0xC2B2AE35u;
    h ^= asuint(z);
    h *= 0x27D4EB2Du;
    h ^= h >> 16u;
    return h;
}
float alice_perlin_grad(uint h, float3 c) {
    const uint LUT[16] = { 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 24u, 25u, 26u, 27u, 16u, 10u, 18u, 9u };
    uint e = LUT[h & 15u];
    uint u_src = (e >> 4u) & 3u;
    uint v_src = (e >> 2u) & 3u;
    precise float u_sign = 1.0 - 2.0 * (float)((e >> 1u) & 1u);
    precise float v_sign = 1.0 - 2.0 * (float)(e & 1u);
    precise float alice_r = c[u_src] * u_sign + c[v_src] * v_sign;
    return alice_r;
}
float alice_perlin_fade(float t) {
    precise float alice_r = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    return alice_r;
}
// Same law as `alice_sdf::modifiers::perlin_noise_3d` (integer lattice hash + 16-gradient LUT + quintic fade).
float perlin_noise_3d(float3 p, uint seed) {
    precise float3 fl = floor(p);
    int xi = (int)fl.x;
    int yi = (int)fl.y;
    int zi = (int)fl.z;
    precise float3 f = p - fl;
    precise float u = alice_perlin_fade(f.x);
    precise float v = alice_perlin_fade(f.y);
    precise float w = alice_perlin_fade(f.z);
    precise float aaa = alice_perlin_grad(alice_perlin_hash(xi, yi, zi, seed), f);
    precise float aba = alice_perlin_grad(alice_perlin_hash(xi, yi + 1, zi, seed), float3(f.x, f.y - 1.0, f.z));
    precise float aab = alice_perlin_grad(alice_perlin_hash(xi, yi, zi + 1, seed), float3(f.x, f.y, f.z - 1.0));
    precise float abb = alice_perlin_grad(alice_perlin_hash(xi, yi + 1, zi + 1, seed), float3(f.x, f.y - 1.0, f.z - 1.0));
    precise float baa = alice_perlin_grad(alice_perlin_hash(xi + 1, yi, zi, seed), float3(f.x - 1.0, f.y, f.z));
    precise float bba = alice_perlin_grad(alice_perlin_hash(xi + 1, yi + 1, zi, seed), float3(f.x - 1.0, f.y - 1.0, f.z));
    precise float bab = alice_perlin_grad(alice_perlin_hash(xi + 1, yi, zi + 1, seed), float3(f.x - 1.0, f.y, f.z - 1.0));
    precise float bbb = alice_perlin_grad(alice_perlin_hash(xi + 1, yi + 1, zi + 1, seed), float3(f.x - 1.0, f.y - 1.0, f.z - 1.0));
    precise float x0 = aaa + u * (baa - aaa);
    precise float x1 = aba + u * (bba - aba);
    precise float x2 = aab + u * (bab - aab);
    precise float x3 = abb + u * (bbb - abb);
    precise float y0 = x0 + v * (x1 - x0);
    precise float y1 = x2 + v * (x3 - x2);
    precise float alice_r = y0 + w * (y1 - y0);
    return alice_r;
}";

/// `atan2` with the CPU law's exact axis cases (see the GLSL twin).
const HELPER_ALICE_ATAN2: &str = r"float alice_atan2(float y, float x) {
    bool sy = asint(y) < 0;
    bool sx = asint(x) < 0;
    precise float r = atan2(y, x);
    r = (x == 0.0) ? (sy ? -1.5707964 : 1.5707964) : r;
    r = (y == 0.0) ? (sx ? (sy ? -3.1415927 : 3.1415927) : y) : r;
    return r;
}
";

const HELPER_QUAT_ROTATE: &str = r"float3 quat_rotate(float3 v, float4 q) {
    precise float3 t = 2.0 * cross(q.xyz, v);
    precise float3 alice_r = v + q.w * t + cross(q.xyz, t);
    return alice_r;
}";

const HELPER_SDF_ROUNDED_CONE: &str = r"float sdf_rounded_cone(float3 p, float r1, float r2, float h) {
    precise float qx = length(p.xz);
    precise float qy = p.y + h;
    precise float ht = h * 2.0;
    precise float b = (r1 - r2) / ht;
    precise float a = sqrt(1.0 - b * b);
    precise float k = qx * (-b) + qy * a;
    if (k < 0.0) { precise float alice_r = length(float2(qx, qy)) - r1; return alice_r; }
    if (k > a * ht) { precise float alice_r = length(float2(qx, qy - ht)) - r2; return alice_r; }
    precise float alice_r = qx * a + qy * b - r1;
    return alice_r;
}
";

const HELPER_SDF_PYRAMID: &str = r"float sdf_pyramid(float3 p, float h) {
    precise float ht = h * 2.0;
    precise float m2 = ht * ht + 0.25;
    precise float py = p.y + h;
    precise float px = abs(p.x);
    precise float pz = abs(p.z);
    if (pz > px) { precise float tmp = px; px = pz; pz = tmp; }
    px -= 0.5;
    pz -= 0.5;
    precise float qx = pz;
    precise float qy = ht * py - 0.5 * px;
    precise float qz = ht * px + 0.5 * py;
    precise float s = max(-qx, 0.0);
    precise float t = clamp((qy - 0.5 * pz) / (m2 + 0.25), 0.0, 1.0);
    precise float a = m2 * (qx + s) * (qx + s) + qy * qy;
    precise float b = m2 * (qx + 0.5 * t) * (qx + 0.5 * t) + (qy - m2 * t) * (qy - m2 * t);
    precise float d2 = (min(-qx * m2 - qy * 0.5, qy) > 0.0) ? 0.0 : min(a, b);
    precise float alice_r = sqrt((d2 + qz * qz) / m2) * (max(qz, -py) < 0.0 ? -1.0 : 1.0);
    return alice_r;
}
";

const HELPER_SDF_OCTAHEDRON: &str = r"float sdf_octahedron(float3 p, float s) {
    precise float3 ap = abs(p);
    precise float m = ap.x + ap.y + ap.z - s;
    precise float3 q;
    if (3.0 * ap.x < m) q = ap;
    else if (3.0 * ap.y < m) q = float3(ap.y, ap.z, ap.x);
    else if (3.0 * ap.z < m) q = float3(ap.z, ap.x, ap.y);
    else { precise float alice_r = m * 0.57735027; return alice_r; }
    precise float k = clamp(0.5 * (q.z - q.y + s), 0.0, s);
    precise float alice_r = length(float3(q.x, q.y - s + k, q.z - k));
    return alice_r;
}
";

const HELPER_SDF_HEX_PRISM: &str = r"float sdf_hex_prism(float3 p, float hex_r, float h) {
    precise float kx = -0.8660254;
    precise float ky = 0.5;
    precise float kz = 0.57735027;
    precise float px = abs(p.x);
    precise float py = abs(p.y);
    precise float pz = abs(p.z);
    precise float dot_kxy = kx * px + ky * py;
    precise float refl = 2.0 * min(dot_kxy, 0.0);
    px -= refl * kx;
    py -= refl * ky;
    precise float clamped_x = clamp(px, -kz * hex_r, kz * hex_r);
    precise float dx = px - clamped_x;
    precise float dy = py - hex_r;
    precise float d_xy = sqrt(dx * dx + dy * dy) * (dy < 0.0 ? -1.0 : 1.0);
    precise float d_z = pz - h;
    precise float alice_r = min(max(d_xy, d_z), 0.0) + length(max(float2(d_xy, d_z), float2(0.0, 0.0)));
    return alice_r;
}
";

const HELPER_SDF_TRIANGLE: &str = r"float sdf_triangle(float3 p, float3 a, float3 b, float3 c) {
    precise float3 ba = b - a; precise float3 pa = p - a;
    precise float3 cb = c - b; precise float3 pb = p - b;
    precise float3 ac = a - c; precise float3 pc = p - c;
    precise float3 nor = cross(ba, ac);
    precise float sign_check = sign(dot(cross(ba, nor), pa)) +
                       sign(dot(cross(cb, nor), pb)) +
                       sign(dot(cross(ac, nor), pc));
    if (sign_check < 2.0) {
        precise float d1 = dot(ba * clamp(dot(ba, pa) / dot(ba, ba), 0.0, 1.0) - pa,
                       ba * clamp(dot(ba, pa) / dot(ba, ba), 0.0, 1.0) - pa);
        precise float d2 = dot(cb * clamp(dot(cb, pb) / dot(cb, cb), 0.0, 1.0) - pb,
                       cb * clamp(dot(cb, pb) / dot(cb, cb), 0.0, 1.0) - pb);
        precise float d3 = dot(ac * clamp(dot(ac, pc) / dot(ac, ac), 0.0, 1.0) - pc,
                       ac * clamp(dot(ac, pc) / dot(ac, ac), 0.0, 1.0) - pc);
        precise float alice_r = sqrt(min(min(d1, d2), d3));
        return alice_r;
    } else {
        precise float alice_r = sqrt(dot(nor, pa) * dot(nor, pa) / dot(nor, nor));
        return alice_r;
    }
}
";

const HELPER_SDF_BEZIER: &str = r"float sdf_bezier(float3 pos, float3 A, float3 B, float3 C, float rad) {
    precise float3 a = B - A;
    precise float3 b = A - 2.0 * B + C;
    precise float3 c = a * 2.0;
    precise float3 d = A - pos;
    if (dot(b, b) <= 1e-4 * dot(C - A, C - A) || dot(b, b) < 1e-10) {
        // straight or nearly straight (B at or within rounding of the midpoint of A and C):
        // the cubic solve loses all precision there, so project onto A -> C and refine
        // the parameter with Newton steps on the curve
        precise float3 ac = C - A;
        precise float acac = dot(ac, ac);
        precise float t = 0.0;
        if (acac >= 1e-10) {
            t = clamp(-dot(d, ac) / acac, 0.0, 1.0);
            for (int i = 0; i < 3; i++) {
                precise float3 qn = d + (c + b * t) * t;
                precise float3 d1 = c + b * (2.0 * t);
                precise float dg = dot(d1, d1) + 2.0 * dot(qn, b);
                if (dg > 0.0) { t = clamp(t - dot(qn, d1) / dg, 0.0, 1.0); }
            }
        }
        return length(d + (c + b * t) * t) - rad;
    }
    precise float kk = 1.0 / max(dot(b, b), 1e-10);
    precise float kx = kk * dot(a, b);
    precise float ky = kk * (2.0 * dot(a, a) + dot(d, b)) / 3.0;
    precise float kz = kk * dot(d, a);
    precise float p = ky - kx * kx;
    precise float q = kx * (2.0 * kx * kx - 3.0 * ky) + kz;
    precise float p3 = p * p * p;
    precise float q2 = q * q;
    precise float h = q2 + 4.0 * p3;
    precise float res;
    if (h >= 0.0) {
        precise float sh = sqrt(h);
        precise float2 x = (float2(sh, -sh) - q) * 0.5;
        precise float2 uv = sign(x) * pow(abs(x), float2(1.0 / 3.0, 1.0 / 3.0));
        precise float t = clamp(uv.x + uv.y - kx, 0.0, 1.0);
        precise float3 qp = d + (c + b * t) * t;
        res = dot(qp, qp);
    } else {
        precise float z = sqrt(kx * kx - ky);
        precise float v = acos(q / (p * z * 2.0)) / 3.0;
        precise float m = cos(v);
        precise float n = sin(v) * 1.732050808;
        precise float t0 = clamp(( m + m) * z - kx, 0.0, 1.0);
        precise float t1 = clamp((-n - m) * z - kx, 0.0, 1.0);
        precise float3 qp0 = d + (c + b * t0) * t0;
        precise float3 qp1 = d + (c + b * t1) * t1;
        res = min(dot(qp0, qp0), dot(qp1, qp1));
    }
    precise float alice_r = sqrt(res) - rad;
    return alice_r;
}
";

const HELPER_SDF_TAPERED_BEZIER: &str = r"float sdf_tapered_bezier(float3 pos, float3 A, float3 B, float3 C, float ra, float rb, float rc) {
    precise float3 a = B - A;
    precise float3 b = A - 2.0 * B + C;
    precise float3 c = a * 2.0;
    precise float3 d = A - pos;
    precise float bb = dot(b, b);
    precise float res;
    if (bb <= 1e-4 * dot(C - A, C - A) || bb < 1e-10) {
        // straight or nearly straight (B at or within rounding of the midpoint of A and C):
        // the cubic solve loses all precision there, so project onto A -> C and refine
        // the parameter with Newton steps on the curve
        precise float3 ac = C - A;
        precise float acac = dot(ac, ac);
        precise float t = 0.0;
        if (acac >= 1e-10) {
            t = clamp(-dot(d, ac) / acac, 0.0, 1.0);
            for (int i = 0; i < 3; i++) {
                precise float3 qn = d + (c + b * t) * t;
                precise float3 d1 = c + b * (2.0 * t);
                precise float dg = dot(d1, d1) + 2.0 * dot(qn, b);
                if (dg > 0.0) { t = clamp(t - dot(qn, d1) / dg, 0.0, 1.0); }
            }
        }
        precise float s = 1.0 - t;
        precise float r = max(ra * s * (s - t) + 4.0 * rb * t * s + rc * t * (t - s), 0.0);
        res = length(d + (c + b * t) * t) - r;
    } else {
        precise float kk = 1.0 / bb;
        precise float kx = kk * dot(a, b);
        precise float ky = kk * (2.0 * dot(a, a) + dot(d, b)) / 3.0;
        precise float kz = kk * dot(d, a);
        precise float p = ky - kx * kx;
        precise float q = kx * (2.0 * kx * kx - 3.0 * ky) + kz;
        precise float p3 = p * p * p;
        precise float h = q * q + 4.0 * p3;
        if (h >= 0.0) {
            precise float sh = sqrt(h);
            precise float2 x = (float2(sh, -sh) - q) * 0.5;
            precise float2 uv = sign(x) * pow(abs(x), float2(1.0 / 3.0, 1.0 / 3.0));
            precise float t = clamp(uv.x + uv.y - kx, 0.0, 1.0);
            precise float s = 1.0 - t;
            precise float r = max(ra * s * (s - t) + 4.0 * rb * t * s + rc * t * (t - s), 0.0);
            res = length(d + (c + b * t) * t) - r;
        } else {
            precise float z = sqrt(kx * kx - ky);
            precise float v = acos(q / (p * z * 2.0)) / 3.0;
            precise float m = cos(v);
            precise float n = sin(v) * 1.732050808;
            precise float t0 = clamp(( m + m) * z - kx, 0.0, 1.0);
            precise float t1 = clamp((-n - m) * z - kx, 0.0, 1.0);
            precise float s0 = 1.0 - t0;
            precise float r0 = max(ra * s0 * (s0 - t0) + 4.0 * rb * t0 * s0 + rc * t0 * (t0 - s0), 0.0);
            precise float s1 = 1.0 - t1;
            precise float r1 = max(ra * s1 * (s1 - t1) + 4.0 * rb * t1 * s1 + rc * t1 * (t1 - s1), 0.0);
            precise float e0 = length(d + (c + b * t0) * t0) - r0;
            precise float e1 = length(d + (c + b * t1) * t1) - r1;
            res = min(e0, e1);
        }
    }
    precise float alice_r = res;
    return alice_r;
}
";

const HELPER_SDF_LINK: &str = r"float sdf_link(float3 p, float le, float r1, float r2) {
    precise float qx = p.x;
    precise float qy = max(abs(p.y) - le, 0.0);
    precise float qz = p.z;
    precise float xy_len = sqrt(qx * qx + qy * qy) - r1;
    precise float alice_r = sqrt(xy_len * xy_len + qz * qz) - r2;
    return alice_r;
}
";

const HELPER_SDF_CAPPED_CONE: &str = r"float sdf_capped_cone(float3 p, float h, float r1, float r2) {
    precise float qx = length(p.xz);
    precise float qy = p.y;
    precise float2 k1 = float2(r2, h);
    precise float2 k2 = float2(r2 - r1, 2.0 * h);
    precise float min_r = (qy < 0.0) ? r1 : r2;
    precise float2 ca = float2(qx - min(qx, min_r), abs(qy) - h);
    precise float2 q = float2(qx, qy);
    precise float2 cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    precise float s = (cb.x < 0.0 && ca.y < 0.0) ? -1.0 : 1.0;
    precise float alice_r = s * sqrt(min(dot(ca, ca), dot(cb, cb)));
    return alice_r;
}
";

const HELPER_SDF_CAPPED_TORUS: &str = r"float sdf_capped_torus(float3 p, float ra, float rb, float an) {
    precise float2 sc = float2(sin(an), cos(an));
    precise float px = abs(p.x);
    precise float k = (sc.y * px > sc.x * p.y) ? dot(float2(px, p.y), sc) : length(float2(px, p.y));
    precise float alice_r = sqrt(px * px + p.y * p.y + p.z * p.z + ra * ra - 2.0 * ra * k) - rb;
    return alice_r;
}
";

const HELPER_SDF_ROUNDED_CYLINDER: &str = r"float sdf_rounded_cylinder(float3 p, float r, float rr, float h) {
    precise float2 d = float2(length(p.xz) - r + rr, abs(p.y) - h);
    precise float alice_r = min(max(d.x, d.y), 0.0) + length(max(d, float2(0.0, 0.0))) - rr;
    return alice_r;
}
";

const HELPER_SDF_TRIANGULAR_PRISM: &str = r"float sdf_triangular_prism(float3 p, float w, float h) {
    precise float3 q = abs(p);
    precise float alice_r = max(q.z - h, max(q.x * 0.866025 + p.y * 0.5, -p.y) - w * 0.5);
    return alice_r;
}
";

const HELPER_SDF_CUT_SPHERE: &str = r"float sdf_cut_sphere(float3 p, float r, float h) {
    precise float w = sqrt(max(r * r - h * h, 0.0));
    precise float2 q = float2(length(p.xz), p.y);
    precise float s = max((h - r) * q.x * q.x + w * w * (h + r - 2.0 * q.y), h * q.x - w * q.y);
    if (s < 0.0) { precise float alice_r = length(q) - r; return alice_r; }
    if (q.x < w) { precise float alice_r = h - q.y; return alice_r; }
    precise float alice_r = length(q - float2(w, h));
    return alice_r;
}
";

const HELPER_SDF_CUT_HOLLOW_SPHERE: &str = r"float sdf_cut_hollow_sphere(float3 p, float r, float h, float t) {
    precise float w = sqrt(max(r * r - h * h, 0.0));
    precise float2 q = float2(length(p.xz), p.y);
    if (h * q.x < w * q.y) { precise float alice_r = length(q - float2(w, h)) - t; return alice_r; }
    precise float alice_r = abs(length(q) - r) - t;
    return alice_r;
}
";

const HELPER_SDF_DEATH_STAR: &str = r"float sdf_death_star(float3 p, float ra, float rb, float d) {
    precise float a = (ra * ra - rb * rb + d * d) / (2.0 * d);
    precise float b = sqrt(max(ra * ra - a * a, 0.0));
    precise float2 q = float2(p.x, length(p.yz));
    precise float alice_lhs = q.x * b - q.y * a;
    precise float alice_rhs = d * max(b - q.y, 0.0);
    if (alice_lhs > alice_rhs)
        { precise float alice_r = length(q - float2(a, b)); return alice_r; }
    precise float alice_r = max(length(q) - ra, -(length(q - float2(d, 0.0)) - rb));
    return alice_r;
}
";

const HELPER_SDF_SOLID_ANGLE: &str = r"float sdf_solid_angle(float3 p, float an, float ra) {
    precise float2 c = float2(sin(an), cos(an));
    precise float2 q = float2(length(p.xz), p.y);
    precise float l = length(q) - ra;
    precise float m = length(q - c * clamp(dot(q, c), 0.0, ra));
    precise float alice_r = max(l, m * sign(c.y * q.x - c.x * q.y));
    return alice_r;
}
";

const HELPER_SDF_RHOMBUS: &str = r"float ndot_rh(float2 a, float2 b) {
    precise float alice_r = a.x * b.x - a.y * b.y;
    return alice_r;
}
float sdf_rhombus(float3 p, float la, float lb, float h, float ra) {
    precise float3 ap = abs(p);
    precise float2 b = float2(la, lb);
    precise float f = clamp(ndot_rh(b, b - 2.0 * ap.xz) / dot(b, b), -1.0, 1.0);
    precise float dxz = length(ap.xz - 0.5 * b * float2(1.0 - f, 1.0 + f)) * sign(ap.x * b.y + ap.z * b.x - b.x * b.y) - ra;
    precise float2 q = float2(dxz, ap.y - h);
    precise float alice_r = min(max(q.x, q.y), 0.0) + length(max(q, float2(0.0, 0.0)));
    return alice_r;
}
";

const HELPER_SDF_HORSESHOE: &str = r"float sdf_horseshoe(float3 pos, float an, float r, float le, float w, float t) {
    precise float2 c = float2(cos(an), sin(an));
    precise float px = abs(pos.x);
    precise float l = length(float2(px, pos.y));
    precise float qx = -c.x * px + c.y * pos.y;
    precise float qy = c.y * px + c.x * pos.y;
    if (!(qy > 0.0 || qx > 0.0)) { qx = l * sign(-c.x); }
    if (!(qx > 0.0)) { qy = l; }
    precise float bx = qx - le;
    precise float by = abs(qy - r) - w;
    precise float d2 = length(max(float2(bx, by), float2(0.0, 0.0))) + min(max(bx, by), 0.0);
    precise float dz = abs(pos.z) - t;
    precise float alice_r = length(max(float2(d2, dz), float2(0.0, 0.0))) + min(max(d2, dz), 0.0);
    return alice_r;
}
";

const HELPER_SDF_VESICA: &str = r"float sdf_vesica(float3 p, float r, float d) {
    // Lens of revolution about Y: 2-D vesica in (length(p.xz), |y|) — same law as `sdf_vesica` on the CPU.
    precise float2 q = float2(length(p.xz), abs(p.y));
    precise float b = sqrt(max(r * r - d * d, 0.0));
    if ((q.y - b) * d > q.x * b) { precise float alice_r = length(float2(q.x, q.y - b)); return alice_r; }
    precise float alice_r = length(float2(q.x + d, q.y)) - r;
    return alice_r;
}
";

const HELPER_SDF_INFINITE_CONE: &str = r"float sdf_infinite_cone(float3 p, float an) {
    precise float2 c = float2(sin(an), cos(an));
    precise float2 q = float2(length(p.xz), -p.y);
    precise float d = length(q - c * max(dot(q, c), 0.0));
    precise float alice_r = d * ((q.x * c.y - q.y * c.x < 0.0) ? -1.0 : 1.0);
    return alice_r;
}
";

const HELPER_SDF_HEART: &str = r"float sdf_heart(float3 p, float s) {
    // IQ sdHeart (2-D) revolved about Y, shifted so the centre is at the origin — same law as `sdf_heart` on the CPU.
    precise float3 sp = p / s;
    precise float qx = length(sp.xz);
    precise float qy = sp.y - 0.5;
    if (qx + qy > 1.0) {
        precise float2 e = float2(qx - 0.25, qy - 0.75);
        precise float alice_r = (sqrt(dot(e, e)) - 0.35355339) * s;
        return alice_r;
    }
    precise float2 e1 = float2(qx, qy - 1.0);
    precise float t = max(qx + qy, 0.0) * 0.5;
    precise float2 e2 = float2(qx - t, qy - t);
    precise float d = sqrt(min(dot(e1, e1), dot(e2, e2)));
    precise float alice_r = (qx > qy ? d : -d) * s;
    return alice_r;
}
";

const HELPER_SDF_TUBE: &str = r"float sdf_tube(float3 p, float outer_r, float thick, float h) {
    precise float r = length(p.xz);
    precise float dr = abs(r - outer_r) - thick;
    precise float dy = abs(p.y) - h;
    precise float2 w = max(float2(dr, dy), float2(0.0, 0.0));
    precise float alice_r = min(max(dr, dy), 0.0) + length(w);
    return alice_r;
}
";

const HELPER_SDF_BARREL: &str = r"float sdf_barrel(float3 p, float radius, float h, float bulge) {
    precise float r = length(p.xz);
    precise float yn = clamp(p.y / h, -1.0, 1.0);
    precise float er = radius + bulge * (1.0 - yn * yn);
    precise float dr = r - er;
    precise float dy = abs(p.y) - h;
    precise float2 w = max(float2(dr, dy), float2(0.0, 0.0));
    precise float alice_r = min(max(dr, dy), 0.0) + length(w);
    return alice_r;
}
";

const HELPER_SDF_DIAMOND: &str = r"float sdf_diamond(float3 p, float r, float h) {
    precise float2 q = float2(length(p.xz), abs(p.y));
    precise float2 ba = float2(-r, h);
    precise float2 qa = q - float2(r, 0.0);
    precise float t = clamp(dot(qa, ba) / dot(ba, ba), 0.0, 1.0);
    precise float2 closest = float2(r, 0.0) + ba * t;
    precise float dist = length(q - closest);
    precise float alice_lhs = q.x * h + q.y * r;
    precise float alice_rhs = r * h;
    if (alice_lhs < alice_rhs) return -dist;
    return dist;
}
";

const HELPER_SDF_CHAMFERED_CUBE: &str = r"float sdf_chamfered_cube(float3 p, float hx, float hy, float hz, float ch) {
    precise float3 ap = abs(p);
    precise float3 q = ap - float3(hx, hy, hz);
    precise float d_box = min(max(q.x, max(q.y, q.z)), 0.0) + length(max(q, float3(0.0, 0.0, 0.0)));
    precise float s = hx + hy + hz;
    precise float d_ch = (ap.x + ap.y + ap.z - s + ch) * 0.57735;
    precise float alice_r = max(d_box, d_ch);
    return alice_r;
}
";

const HELPER_SDF_SUPERELLIPSOID: &str = r"float sdf_superellipsoid(float3 p, float hx, float hy, float hz, float e1, float e2) {
    precise float qx = max(abs(p.x / hx), 0.00001);
    precise float qy = max(abs(p.y / hy), 0.00001);
    precise float qz = max(abs(p.z / hz), 0.00001);
    precise float ee1 = max(e1, 0.02);
    precise float ee2 = max(e2, 0.02);
    precise float m1 = 2.0 / ee2;
    precise float m2 = 2.0 / ee1;
    precise float w = pow(qx, m1) + pow(qz, m1);
    precise float v = pow(w, ee2 / ee1) + pow(qy, m2);
    precise float f = pow(v, ee1 * 0.5);
    precise float alice_r = (f - 1.0) * min(hx, min(hy, hz)) * 0.5;
    return alice_r;
}
";

const HELPER_SDF_ROUNDED_X: &str = r"float sdf_rounded_x(float3 p, float w, float r, float h) {
    precise float2 q = abs(p.xz);
    precise float s = min(q.x + q.y, w) * 0.5;
    precise float d2d = length(q - float2(s, s)) - r;
    precise float dy = abs(p.y) - h;
    precise float2 ww = max(float2(d2d, dy), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dy), 0.0) + length(ww);
    return alice_r;
}
";

const HELPER_SDF_PIE: &str = r"float sdf_pie(float3 p, float angle, float radius, float h) {
    // IQ sdPie in the XZ plane (|x|, z), extruded along Y — same law as `sdf_pie` on the CPU.
    precise float2 q = float2(abs(p.x), p.z);
    precise float2 sc = float2(sin(angle), cos(angle));
    precise float l = length(q) - radius;
    precise float m = length(q - sc * clamp(dot(q, sc), 0.0, radius));
    precise float cr = sc.y * q.x - sc.x * q.y;
    precise float sgn = cr > 0.0 ? 1.0 : (cr < 0.0 ? -1.0 : 0.0);
    precise float d2d = max(l, m * sgn);
    precise float dy = abs(p.y) - h;
    precise float2 w = max(float2(d2d, dy), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dy), 0.0) + length(w);
    return alice_r;
}
";

const HELPER_COLUMNS: &str = r"// Columns (hg_sdf fOpUnionColumns family) — same law as `sdf_columns_*_r` on the CPU: 45° rotate, shift by r/√2, wrap into r·2/n cells, rotate back.
float alice_columns_union(float a, float b, float r, float n) {
    precise float m = min(a, b);
    precise float a2 = min(a, b);
    precise float b2 = max(a, b);
    precise float cs = r * (2.0 / n);
    precise float s = 0.70710678;
    precise float ra = s * (a2 + b2) - r * 0.70710678;
    precise float rb = s * (b2 - a2);
    precise float hc = cs * 0.5;
    precise float y = ra + hc;
    ra = y - cs * floor(y / cs) - hc;
    precise float a3 = s * (ra + rb);
    precise float b3 = s * (rb - ra);
    precise float inner = min(min(a3, b3), m);
    precise float alice_r = m > r ? m : inner;
    return alice_r;
}
float alice_columns_subtraction(float a0, float b, float r, float n) {
    precise float a = -a0;
    precise float m = min(a, b);
    precise float a2 = min(a, b);
    precise float b2 = max(a, b);
    precise float cs = r * (2.0 / n);
    precise float s = 0.70710678;
    precise float ra = s * (a2 + b2) - r * 0.70710678;
    precise float rb = s * (b2 - a2);
    precise float hc = cs * 0.5;
    precise float y = ra + hc;
    ra = y - cs * floor(y / cs) - hc;
    precise float a3 = s * (ra + rb);
    precise float b3 = s * (rb - ra);
    precise float inner = -min(min(a3, b3), m);
    precise float alice_r = m > r ? -m : inner;
    return alice_r;
}
float alice_columns_intersection(float a, float b, float r, float n) {
    precise float alice_r = alice_columns_subtraction(a, -b, r, n);
    return alice_r;
}
";

const HELPER_ICOSAHEDRAL_FOLD: &str = r"// Icosahedral fold — same law as `icosahedral_fold` on the CPU (octant fold, 8 × sort + 3 plane reflections).
float3 alice_icosahedral_fold(float3 p0) {
    precise float3 p = abs(p0);
    precise float3 n0 = normalize(float3(0.0, 1.0, 1.618034));
    precise float3 n1 = normalize(float3(1.0, 1.618034, 0.0));
    precise float3 n2 = normalize(float3(1.618034, 0.0, 1.0));
    for (int i = 0; i < 8; i++) {
        if (p.y > p.x) p = float3(p.y, p.x, p.z);
        if (p.z > p.y) p = float3(p.x, p.z, p.y);
        if (p.y > p.x) p = float3(p.y, p.x, p.z);
        precise float d0 = dot(p, n0);
        if (d0 < 0.0) p -= n0 * (2.0 * d0);
        precise float d1 = dot(p, n1);
        if (d1 < 0.0) p -= n1 * (2.0 * d1);
        precise float d2 = dot(p, n2);
        if (d2 < 0.0) p -= n2 * (2.0 * d2);
    }
    return p;
}
";

const HELPER_OCTANT_MIRROR: &str = r"// Octant mirror — same law as `octant_mirror` on the CPU: abs then sort descending (x ≥ y ≥ z).
float3 alice_octant_mirror(float3 p0) {
    precise float3 a = abs(p0);
    precise float x = max(a.x, a.y);
    precise float y = min(a.x, a.y);
    precise float y1 = max(y, a.z);
    precise float z = min(y, a.z);
    precise float3 alice_r = float3(max(x, y1), min(x, y1), z);
    return alice_r;
}
";

const HELPER_SDF_TRAPEZOID: &str = r"float _trap_ds(float px, float py, float ax, float ay, float bx, float by) {
    precise float dx = bx - ax;
    precise float dy = by - ay;
    precise float len_sq = dx * dx + dy * dy;
    precise float t = len_sq > 0.0 ? ((px - ax) * dx + (py - ay) * dy) / len_sq : 0.0;
    t = clamp(t, 0.0, 1.0);
    precise float cx = ax + dx * t;
    precise float cy = ay + dy * t;
    precise float alice_r = sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy));
    return alice_r;
}
float sdf_trapezoid(float3 p, float r1, float r2, float th, float hd) {
    precise float px = abs(p.x);
    precise float py = p.y;
    precise float he = th;
    precise float d_bot = _trap_ds(px, py, 0.0, -he, r1, -he);
    precise float d_slant = _trap_ds(px, py, r1, -he, r2, he);
    precise float d_top = _trap_ds(px, py, r2, he, 0.0, he);
    precise float d_unsigned = min(d_bot, min(d_slant, d_top));
    precise float nx = 2.0 * he;
    precise float ny = r1 - r2;
    precise float d_slant_plane = (px - r1) * nx + (py + he) * ny;
    precise float d2d = (py >= -he && py <= he && d_slant_plane <= 0.0) ? -d_unsigned : d_unsigned;
    precise float dz = abs(p.z) - hd;
    precise float2 ww = max(float2(d2d, dz), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dz), 0.0) + length(ww);
    return alice_r;
}
";

const HELPER_SDF_PARALLELOGRAM: &str = r"float _para_ds(float px, float py, float ax, float ay, float bx, float by) {
    precise float dx = bx - ax;
    precise float dy = by - ay;
    precise float len_sq = dx * dx + dy * dy;
    precise float t = len_sq > 0.0 ? ((px - ax) * dx + (py - ay) * dy) / len_sq : 0.0;
    t = clamp(t, 0.0, 1.0);
    precise float cx = ax + dx * t;
    precise float cy = ay + dy * t;
    precise float alice_r = sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy));
    return alice_r;
}
float _para_c2d(float px, float py, float ax, float ay, float bx, float by) {
    precise float alice_r = (px - ax) * (by - ay) - (py - ay) * (bx - ax);
    return alice_r;
}
float sdf_parallelogram(float3 p, float w, float ph, float sk, float hd) {
    precise float px = p.x;
    precise float py = p.y;
    precise float vdx = w - sk;  precise float vdy = -ph;
    precise float vax = w + sk;  precise float vay = ph;
    precise float vbx = -w + sk; precise float vby = ph;
    precise float vcx = -w - sk; precise float vcy = -ph;
    precise float d1 = _para_ds(px, py, vdx, vdy, vax, vay);
    precise float d2 = _para_ds(px, py, vax, vay, vbx, vby);
    precise float d3 = _para_ds(px, py, vbx, vby, vcx, vcy);
    precise float d4 = _para_ds(px, py, vcx, vcy, vdx, vdy);
    precise float d_unsigned = min(d1, min(d2, min(d3, d4)));
    precise float c1 = _para_c2d(px, py, vdx, vdy, vax, vay);
    precise float c2 = _para_c2d(px, py, vax, vay, vbx, vby);
    precise float c3 = _para_c2d(px, py, vbx, vby, vcx, vcy);
    precise float c4 = _para_c2d(px, py, vcx, vcy, vdx, vdy);
    precise float d2d = (c1 <= 0.0 && c2 <= 0.0 && c3 <= 0.0 && c4 <= 0.0) ? -d_unsigned : d_unsigned;
    precise float dz = abs(p.z) - hd;
    precise float2 ww = max(float2(d2d, dz), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dz), 0.0) + length(ww);
    return alice_r;
}
";

const HELPER_SDF_TUNNEL: &str = r"float sdf_tunnel(float3 p, float w, float h2d, float hd) {
    precise float px = abs(p.x);
    precise float py = p.y;
    precise float dx = px - w;
    precise float dy_rect = abs(py) - h2d;
    precise float d_rect = length(max(float2(dx, dy_rect), float2(0.0, 0.0))) + min(max(dx, dy_rect), 0.0);
    precise float d_circle = length(float2(px, py - h2d)) - w;
    precise float d2d = py > h2d ? min(d_rect, d_circle) : d_rect;
    precise float dz = abs(p.z) - hd;
    precise float2 ww = max(float2(d2d, dz), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dz), 0.0) + length(ww);
    return alice_r;
}
";

const HELPER_SDF_UNEVEN_CAPSULE: &str = r"float sdf_uneven_capsule(float3 p, float r1, float r2, float ch, float hd) {
    precise float px = abs(p.x);
    precise float hh = ch * 2.0;
    precise float b = (r1 - r2) / hh;
    precise float a = sqrt(max(1.0 - b * b, 0.0));
    precise float k = dot(float2(-b, a), float2(px, p.y));
    precise float d2d;
    if (k < 0.0) {
        d2d = length(float2(px, p.y)) - r1;
    } else if (k > a * hh) {
        d2d = length(float2(px, p.y - hh)) - r2;
    } else {
        d2d = dot(float2(px, p.y), float2(a, b)) - r1;
    }
    precise float dz = abs(p.z) - hd;
    precise float2 ww = max(float2(d2d, dz), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dz), 0.0) + length(ww);
    return alice_r;
}
";

const HELPER_SDF_EGG: &str = r"float sdf_egg(float3 p, float ra, float rb) {
    const float k = 1.7320508;
    precise float px = length(p.xz);
    precise float py = p.y;
    precise float r = ra - rb;
    precise float d;
    precise float alice_kpr = k * (px + r);
    if (py < 0.0) {
        d = length(float2(px, py)) - r;
    } else if (alice_kpr < py) {
        d = length(float2(px, py - k * r)) - r;
    } else {
        d = length(float2(px + r, py)) - 2.0 * r;
    }
    precise float alice_r = d - rb;
    return alice_r;
}
";

const HELPER_SDF_ARC_SHAPE: &str = r"float sdf_arc_shape(float3 p, float aperture, float radius, float thickness, float h) {
    precise float qx = abs(p.x);
    precise float qz = p.z;
    precise float2 sc = float2(sin(aperture), cos(aperture));
    precise float d2d;
    if (sc.y * qx > sc.x * qz) {
        d2d = length(float2(qx, qz) - sc * radius) - thickness;
    } else {
        d2d = abs(length(float2(qx, qz)) - radius) - thickness;
    }
    precise float dy = abs(p.y) - h;
    precise float2 ww = max(float2(d2d, dy), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dy), 0.0) + length(ww);
    return alice_r;
}
";

const HELPER_SDF_MOON: &str = r"float sdf_moon(float3 p, float d, float ra, float rb, float h) {
    precise float qx = abs(p.x);
    precise float qz = p.z;
    precise float d_outer = length(float2(qx, qz)) - ra;
    precise float d_inner = length(float2(qx - d, qz)) - rb;
    precise float d2d = max(d_outer, -d_inner);
    precise float dy = abs(p.y) - h;
    precise float2 ww = max(float2(d2d, dy), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dy), 0.0) + length(ww);
    return alice_r;
}
";

const HELPER_SDF_CROSS_SHAPE: &str = r"float sdf_cross_shape(float3 p, float len, float th, float rr, float h) {
    precise float qx = abs(p.x);
    precise float qz = abs(p.z);
    precise float2 dh = float2(qx - len, qz - th);
    precise float2 dv = float2(qx - th, qz - len);
    precise float dh_sdf = length(max(dh, float2(0.0, 0.0))) + min(max(dh.x, dh.y), 0.0);
    precise float dv_sdf = length(max(dv, float2(0.0, 0.0))) + min(max(dv.x, dv.y), 0.0);
    precise float d2d = min(dh_sdf, dv_sdf) - rr;
    precise float dy = abs(p.y) - h;
    precise float2 ww = max(float2(d2d, dy), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dy), 0.0) + length(ww);
    return alice_r;
}
";

const HELPER_SDF_BLOBBY_CROSS: &str = r"float sdf_blobby_cross(float3 p, float size, float hh) {
    const float he = 0.5;
    precise float2 pos = abs(float2(p.x, p.z) / size);
    pos = float2(abs(pos.x - pos.y), 1.0 - pos.x - pos.y) * 0.70710678;
    precise float pp = (he - pos.y - 0.25 / he) / (6.0 * he);
    precise float q = pos.x / (he * he * 16.0);
    precise float h = q * q - pp * pp * pp;
    precise float x;
    if (h >= 0.0) {
        precise float r = sqrt(h);
        x = pow(q + r, 1.0 / 3.0) - pow(abs(q - r), 1.0 / 3.0) * sign(r - q);
    } else {
        precise float r = sqrt(pp);
        x = 2.0 * r * cos(acos(q / (pp * r)) / 3.0);
    }
    x = min(x, 0.70710678);
    precise float2 z = float2(x, he * (1.0 - 2.0 * x * x)) - pos;
    precise float d_2d = length(z) * sign(z.y) * size;
    precise float d_y = abs(p.y) - hh;
    precise float2 w = float2(max(d_2d, 0.0), max(d_y, 0.0));
    precise float alice_r = min(max(d_2d, d_y), 0.0) + length(w);
    return alice_r;
}
";

const HELPER_SDF_PARABOLA_SEGMENT: &str = r"float sdf_parabola_segment(float3 p, float w, float ph, float hd) {
    precise float px = abs(p.x);
    precise float py = p.y;
    precise float ww_sq = w * w;
    precise float y_arch = ph * (1.0 - px * px / ww_sq);
    bool is_in = (px <= w && py >= 0.0 && py <= y_arch);
    precise float t = clamp(px, 0.0, w);
    for (int i = 0; i < 8; i++) {
        precise float ft = ph * (1.0 - t * t / ww_sq);
        precise float dft = -2.0 * ph * t / ww_sq;
        precise float ex = px - t;
        precise float ey = py - ft;
        precise float f = -ex + ey * dft;
        precise float df = 1.0 + dft * dft + ey * (-2.0 * ph / ww_sq);
        if (abs(df) > 1e-10) { t = clamp(t - f / df, 0.0, w); }
    }
    precise float cy = ph * (1.0 - t * t / ww_sq);
    precise float d_para = length(float2(px - t, py - cy));
    precise float d_base = (px <= w) ? abs(py) : length(float2(px - w, py));
    precise float d_unsigned = min(d_para, d_base);
    precise float d2d = is_in ? -d_unsigned : d_unsigned;
    precise float dz = abs(p.z) - hd;
    precise float2 ext = max(float2(d2d, dz), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dz), 0.0) + length(ext);
    return alice_r;
}
";

const HELPER_SDF_REGULAR_POLYGON: &str = r"float sdf_regular_polygon(float3 p, float radius, float n, float hh) {
    // IQ regular polygon (exact), XZ plane, radius = circumradius (1.9.2)
    precise float nn = trunc(max(n, 3.0));
    precise float an = 3.14159265358979 / nn;
    precise float2 acs = float2(cos(an), sin(an));
    precise float a0 = alice_atan2(p.x, p.z);
    precise float bn = a0 - 2.0 * an * floor(a0 / (2.0 * an)) - an;
    precise float r = length(p.xz);
    precise float2 q = float2(r * cos(bn), abs(r * sin(bn)));
    q -= radius * acs;
    q.y += clamp(-q.y, 0.0, radius * acs.y);
    precise float d2d = length(q) * sign(q.x);
    precise float dy = abs(p.y) - hh;
    precise float2 w = max(float2(d2d, dy), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dy), 0.0) + length(w);
    return alice_r;
}
";

const HELPER_SDF_STAR_POLYGON: &str = r"float sdf_star_polygon(float3 p, float radius, float np, float m, float hh) {
    precise float qx = abs(p.x);
    precise float qz = p.z;
    precise float n = max(np, 3.0);
    precise float an = 3.14159265358979 / n;
    precise float r = length(float2(qx, qz));
    precise float angle = alice_atan2(qx, qz);
    angle = fmod(fmod(angle, 2.0 * an) + 2.0 * an, 2.0 * an);
    if (angle > an) angle = 2.0 * an - angle;
    precise float2 pt = float2(r * cos(angle), r * sin(angle));
    precise float2 a = float2(radius, 0.0);
    precise float2 b = float2(m * cos(an), m * sin(an));
    precise float2 ab = b - a;
    precise float2 ap = pt - a;
    precise float t = clamp(dot(ap, ab) / dot(ab, ab), 0.0, 1.0);
    precise float2 closest = a + ab * t;
    precise float dist = length(pt - closest);
    precise float cross_val = ab.x * ap.y - ab.y * ap.x;
    precise float d2d = (cross_val > 0.0) ? -dist : dist;
    precise float dy = abs(p.y) - hh;
    precise float2 w = max(float2(d2d, dy), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dy), 0.0) + length(w);
    return alice_r;
}
";

const HELPER_SDF_STAIRS: &str = r"float _stair_box(float lx, float ly, float s, float sw, float sh) {
    precise float cx = s * sw + sw * 0.5;
    precise float hy = (s + 1.0) * sh * 0.5;
    precise float dx = abs(lx - cx) - sw * 0.5;
    precise float dy = abs(ly - hy) - hy;
    precise float alice_r = length(max(float2(dx, dy), float2(0.0, 0.0))) + min(max(dx, dy), 0.0);
    return alice_r;
}
float sdf_stairs(float3 p, float sw, float sh, float ns, float hd) {
    precise float n = max(ns, 1.0);
    precise float tw = n * sw;
    precise float th = n * sh;
    precise float lx = p.x + tw * 0.5;
    precise float ly = p.y + th * 0.5;
    precise float d2d = 1e30;
    for (uint i = 0u; i < 4096u; i += 1u) {
        precise float si = float(i);
        if (si >= n) { break; }
        d2d = min(d2d, _stair_box(lx, ly, si, sw, sh));
    }
    precise float dz = abs(p.z) - hd;
    precise float2 w = max(float2(d2d, dz), float2(0.0, 0.0));
    precise float alice_r = min(max(d2d, dz), 0.0) + length(w);
    return alice_r;
}
";

/// Regular tetrahedron: max of 4 face-plane distances (mirrors `primitives::tetrahedron`).
const HELPER_SDF_TETRAHEDRON: &str = r"float sdf_tetrahedron(float3 p, float s) {
    precise float d = dot(p, float3(0.57735026, 0.57735026, 0.57735026));
    d = max(d, dot(p, float3(-0.57735026, -0.57735026, 0.57735026)));
    d = max(d, dot(p, float3(-0.57735026, 0.57735026, -0.57735026)));
    d = max(d, dot(p, float3(0.57735026, -0.57735026, -0.57735026)));
    precise float alice_r = d - s;
    return alice_r;
}
";

/// Dodecahedron: GDF over the 6 dodecahedron normals (mirrors `gdf_eval`).
const HELPER_SDF_DODECAHEDRON: &str = r"float sdf_dodecahedron(float3 p, float r) {
    precise float d = abs(dot(p, float3(0.0, 0.8506508, 0.5257311)));
    d = max(d, abs(dot(p, float3(0.0, 0.8506508, -0.5257311))));
    d = max(d, abs(dot(p, float3(0.8506508, 0.5257311, 0.0))));
    d = max(d, abs(dot(p, float3(-0.8506508, 0.5257311, 0.0))));
    d = max(d, abs(dot(p, float3(0.5257311, 0.0, 0.8506508))));
    d = max(d, abs(dot(p, float3(0.5257311, 0.0, -0.8506508))));
    precise float alice_r = d - r;
    return alice_r;
}
";

/// Icosahedron: GDF over octahedron + icosahedron normals (mirrors `primitives::icosahedron`).
const HELPER_SDF_ICOSAHEDRON: &str = r"float sdf_icosahedron(float3 p, float r) {
    precise float d = abs(dot(p, float3(0.57735026, 0.57735026, 0.57735026)));
    d = max(d, abs(dot(p, float3(-0.57735026, 0.57735026, 0.57735026))));
    d = max(d, abs(dot(p, float3(0.57735026, -0.57735026, 0.57735026))));
    d = max(d, abs(dot(p, float3(0.57735026, 0.57735026, -0.57735026))));
    d = max(d, abs(dot(p, float3(0.0, 0.5257311, 0.8506508))));
    d = max(d, abs(dot(p, float3(0.0, 0.5257311, -0.8506508))));
    d = max(d, abs(dot(p, float3(0.5257311, 0.8506508, 0.0))));
    d = max(d, abs(dot(p, float3(0.5257311, -0.8506508, 0.0))));
    d = max(d, abs(dot(p, float3(0.8506508, 0.0, 0.5257311))));
    d = max(d, abs(dot(p, float3(-0.8506508, 0.0, 0.5257311))));
    precise float alice_r = d - r;
    return alice_r;
}
";

/// Truncated octahedron: GDF over cube + octahedron normals.
const HELPER_SDF_TRUNCATED_OCTAHEDRON: &str = r"float sdf_truncated_octahedron(float3 p, float r) {
    precise float d = abs(dot(p, float3(1.0, 0.0, 0.0)));
    d = max(d, abs(dot(p, float3(0.0, 1.0, 0.0))));
    d = max(d, abs(dot(p, float3(0.0, 0.0, 1.0))));
    d = max(d, abs(dot(p, float3(0.57735026, 0.57735026, 0.57735026))));
    d = max(d, abs(dot(p, float3(-0.57735026, 0.57735026, 0.57735026))));
    d = max(d, abs(dot(p, float3(0.57735026, -0.57735026, 0.57735026))));
    d = max(d, abs(dot(p, float3(0.57735026, 0.57735026, -0.57735026))));
    precise float alice_r = d - r;
    return alice_r;
}
";

/// Truncated icosahedron: GDF over octahedron + icosahedron + dodecahedron normals.
const HELPER_SDF_TRUNCATED_ICOSAHEDRON: &str = r"float sdf_truncated_icosahedron(float3 p, float r) {
    precise float d = abs(dot(p, float3(0.57735026, 0.57735026, 0.57735026)));
    d = max(d, abs(dot(p, float3(-0.57735026, 0.57735026, 0.57735026))));
    d = max(d, abs(dot(p, float3(0.57735026, -0.57735026, 0.57735026))));
    d = max(d, abs(dot(p, float3(0.57735026, 0.57735026, -0.57735026))));
    d = max(d, abs(dot(p, float3(0.0, 0.5257311, 0.8506508))));
    d = max(d, abs(dot(p, float3(0.0, 0.5257311, -0.8506508))));
    d = max(d, abs(dot(p, float3(0.5257311, 0.8506508, 0.0))));
    d = max(d, abs(dot(p, float3(0.5257311, -0.8506508, 0.0))));
    d = max(d, abs(dot(p, float3(0.8506508, 0.0, 0.5257311))));
    d = max(d, abs(dot(p, float3(-0.8506508, 0.0, 0.5257311))));
    d = max(d, abs(dot(p, float3(0.0, 0.8506508, 0.5257311))));
    d = max(d, abs(dot(p, float3(0.0, 0.8506508, -0.5257311))));
    d = max(d, abs(dot(p, float3(0.8506508, 0.5257311, 0.0))));
    d = max(d, abs(dot(p, float3(-0.8506508, 0.5257311, 0.0))));
    d = max(d, abs(dot(p, float3(0.5257311, 0.0, 0.8506508))));
    d = max(d, abs(dot(p, float3(0.5257311, 0.0, -0.8506508))));
    precise float alice_r = d - r;
    return alice_r;
}
";

/// IQ `sdBezier`: closed-form distance to a quadratic Bézier (mirrors
/// `modifiers::sweep::bezier_distance_2d`, degenerate curve → segment).
const HELPER_BEZIER_DISTANCE_2D: &str = r"float bezier_distance_2d(float2 q, float2 p0, float2 p1, float2 p2) {
    precise float2 a = p1 - p0;
    precise float2 b = p0 - p1 * 2.0 + p2;
    precise float2 c = a * 2.0;
    precise float2 d = p0 - q;
    precise float bb = dot(b, b);
    if (bb < 1e-12) {
        precise float2 ac = p2 - p0;
        precise float t = clamp(-dot(d, ac) / max(dot(ac, ac), 1e-12), 0.0, 1.0);
        precise float alice_r = length(d + ac * t);
        return alice_r;
    }
    precise float kk = 1.0 / bb;
    precise float kx = kk * dot(a, b);
    precise float ky = kk * (2.0 * dot(a, a) + dot(d, b)) / 3.0;
    precise float kz = kk * dot(d, a);
    precise float p = ky - kx * kx;
    precise float p3 = p * p * p;
    precise float qq = kx * (2.0 * kx * kx - 3.0 * ky) + kz;
    precise float h = qq * qq + 4.0 * p3;
    precise float res;
    if (h >= 0.0) {
        precise float hs = sqrt(h);
        precise float x0 = (hs - qq) * 0.5;
        precise float x1 = (-hs - qq) * 0.5;
        precise float u = sign(x0) * pow(abs(x0), 1.0 / 3.0);
        precise float v = sign(x1) * pow(abs(x1), 1.0 / 3.0);
        precise float t = clamp(u + v - kx, 0.0, 1.0);
        precise float2 e = d + (c + b * t) * t;
        res = dot(e, e);
    } else {
        precise float z = sqrt(kx * kx - ky);
        precise float v = acos(clamp(qq / (p * z * 2.0), -1.0, 1.0)) / 3.0;
        precise float m = cos(v);
        precise float n = sin(v) * 1.7320508;
        precise float t0 = clamp((m + m) * z - kx, 0.0, 1.0);
        precise float t1 = clamp((-n - m) * z - kx, 0.0, 1.0);
        precise float2 e0 = d + (c + b * t0) * t0;
        precise float2 e1 = d + (c + b * t1) * t1;
        res = min(dot(e0, e0), dot(e1, e1));
    }
    precise float alice_r = sqrt(res);
    return alice_r;
}
";

/// Exact ellipsoid signed distance (Eberly nearest point; mirrors
/// `primitives::ellipsoid::sdf_ellipsoid_exact`, dimension reductions unrolled).
const HELPER_SDF_ELLIPSOID: &str = r"float _ell_bisect(int n, float r0, float r1, float r2, float z0, float z1, float z2, float g) {
    precise float n0 = r0 * z0;
    precise float n1 = (n > 1) ? r1 * z1 : 0.0;
    precise float n2 = (n > 2) ? r2 * z2 : 0.0;
    precise float zl = (n == 3) ? z2 : ((n == 2) ? z1 : z0);
    precise float s0 = zl - 1.0;
    precise float s1 = (g < 0.0) ? 0.0 : sqrt(n0 * n0 + n1 * n1 + n2 * n2) - 1.0;
    precise float s = 0.0;
    for (int it = 0; it < 64; it++) {
        s = 0.5 * (s0 + s1);
        if (s == s0 || s == s1) { break; }
        precise float gs = -1.0;
        precise float q0 = n0 / (s + r0);
        gs += q0 * q0;
        if (n > 1) { precise float q1 = n1 / (s + r1); gs += q1 * q1; }
        if (n > 2) { precise float q2 = n2 / (s + r2); gs += q2 * q2; }
        if (gs > 0.0) { s0 = s; } else if (gs < 0.0) { s1 = s; } else { break; }
    }
    return s;
}
float _ell_sqr_dist_n(int n, float e0, float e1, float e2, float y0, float y1, float y2) {
    precise float el = (n == 3) ? e2 : ((n == 2) ? e1 : e0);
    precise float z0 = y0 / e0;
    precise float z1 = (n > 1) ? y1 / e1 : 0.0;
    precise float z2 = (n > 2) ? y2 / e2 : 0.0;
    precise float g = z0 * z0 + z1 * z1 + z2 * z2 - 1.0;
    if (g == 0.0) { return 0.0; }
    precise float r0 = (e0 / el) * (e0 / el);
    precise float r1 = (e1 / el) * (e1 / el);
    precise float r2 = (e2 / el) * (e2 / el);
    precise float sb = _ell_bisect(n, r0, r1, r2, z0, z1, z2, g);
    precise float x0 = r0 * y0 / (sb + r0) - y0;
    precise float x1 = (n > 1) ? r1 * y1 / (sb + r1) - y1 : 0.0;
    precise float x2 = (n > 2) ? r2 * y2 / (sb + r2) - y2 : 0.0;
    precise float alice_r = x0 * x0 + x1 * x1 + x2 * x2;
    return alice_r;
}
float sdf_ellipsoid(float3 p, float3 radii) {
    precise float3 e = max(radii, float3(1e-10, 1e-10, 1e-10));
    precise float3 y = abs(p);
    if (e.x < e.y) { precise float t = e.x; e.x = e.y; e.y = t; precise float u = y.x; y.x = y.y; y.y = u; }
    if (e.y < e.z) { precise float t = e.y; e.y = e.z; e.z = t; precise float u = y.y; y.y = y.z; y.z = u; }
    if (e.x < e.y) { precise float t = e.x; e.x = e.y; e.y = t; precise float u = y.x; y.x = y.y; y.y = u; }
    precise float d2 = 0.0;
    if (y.z > 0.0) {
        d2 = _ell_sqr_dist_n(3, e.x, e.y, e.z, y.x, y.y, y.z);
    } else {
        precise float n0 = e.x * y.x; precise float n1 = e.y * y.y;
        precise float d0 = e.x * e.x - e.z * e.z; precise float d1 = e.y * e.y - e.z * e.z;
        bool done = false;
        if (n0 < d0 && n1 < d1) {
            precise float x0 = n0 / d0; precise float x1 = n1 / d1;
            precise float discr = 1.0 - x0 * x0 - x1 * x1;
            if (discr > 0.0) {
                precise float a = e.x * x0 - y.x; precise float b = e.y * x1 - y.y; precise float c = e.z * sqrt(discr);
                d2 = a * a + b * b + c * c;
                done = true;
            }
        }
        if (!done) {
            if (y.y > 0.0) {
                d2 = _ell_sqr_dist_n(2, e.x, e.y, e.z, y.x, y.y, 0.0);
            } else {
                precise float m0 = e.x * y.x;
                precise float q0 = e.x * e.x - e.y * e.y;
                bool done2 = false;
                if (m0 < q0) {
                    precise float x0 = m0 / q0;
                    precise float discr = 1.0 - x0 * x0;
                    if (discr > 0.0) {
                        precise float a = e.x * x0 - y.x; precise float b = e.y * sqrt(discr);
                        d2 = a * a + b * b;
                        done2 = true;
                    }
                }
                if (!done2) { precise float a = y.x - e.x; d2 = a * a; }
            }
        }
    }
    bool inside = (y.x / e.x) * (y.x / e.x) + (y.y / e.y) * (y.y / e.y) + (y.z / e.z) * (y.z / e.z) < 1.0;
    precise float d = sqrt(max(d2, 0.0));
    precise float alice_r = inside ? -d : d;
    return alice_r;
}
";

const HELPER_SDF_HELIX: &str = r"float sdf_helix(float3 p, float major_r, float minor_r, float pitch, float hh) {
    const float tau = 6.28318530717959;
    precise float r = length(float2(p.x, p.z));
    precise float theta = (r > 0.0) ? alice_atan2(p.z, p.x) : 0.0;
    precise float py = p.y;
    precise float c = pitch / tau;
    precise float two_rr = 2.0 * r * major_r;
    precise float k = floor((py - theta * c) / pitch + 0.5);
    precise float best = 1e30;
    for (int di = 0; di < 3; di++) {
        precise float dk = float(di) - 1.0;
        precise float phi = theta + (k + dk) * tau;
        for (int it = 0; it < 6; it++) {
            precise float s = sin(phi - theta);
            precise float co = cos(phi - theta);
            precise float dy = py - c * phi;
            precise float f1 = two_rr * s - 2.0 * c * dy;
            precise float f2 = max(two_rr * co + 2.0 * c * c, 1e-6);
            phi = phi - clamp(f1 / f2, -1.5707963, 1.5707963);
        }
        precise float co = cos(phi - theta);
        precise float dy = py - c * phi;
        precise float d2 = dy * dy + max(r * r + major_r * major_r - two_rr * co, 0.0);
        best = min(best, d2);
    }
    precise float d_tube = sqrt(best) - minor_r;
    precise float d_cap = abs(py) - hh;
    precise float alice_r = max(d_tube, d_cap);
    return alice_r;
}
";

#[cfg(test)]
mod tests {
    #[test]
    fn the_stairs_helper_stops_at_the_crate_maximum() {
        // the loop bound of the hlsl helper is the CPU's MAX_STAIR_STEPS (a drift would split the laws past it)
        let bound = format!("i < {}u", crate::primitives::MAX_STAIR_STEPS);
        assert_eq!(
            super::HELPER_SDF_STAIRS.matches(&bound).count(),
            1,
            "{bound}"
        );
    }

    use super::*;
    use glam::Vec3;

    #[test]
    fn test_transpile_sphere() {
        let sphere = SdfNode::Sphere { radius: 1.0 };
        let shader = HlslShader::transpile(&sphere, HlslTranspileMode::Hardcoded);

        assert!(shader.source.contains("float sdf_eval(float3 p)"));
        assert!(shader.source.contains("length(p)"));
        assert!(shader.source.contains("1.0"));
        assert!(shader.param_layout.is_empty());
    }

    #[test]
    fn test_transpile_box() {
        let box3d = SdfNode::Box3d {
            half_extents: Vec3::new(1.0, 0.5, 0.5),
        };
        let shader = HlslShader::transpile(&box3d, HlslTranspileMode::Hardcoded);

        assert!(shader.source.contains("float sdf_eval(float3 p)"));
        assert!(shader.source.contains("abs(p)"));
        assert!(shader.source.contains("float3("));
    }

    #[test]
    fn test_ue5_custom_node() {
        let sphere = SdfNode::Sphere { radius: 1.0 };
        let shader = HlslShader::transpile(&sphere, HlslTranspileMode::Hardcoded);
        let ue5_code = shader.to_ue5_custom_node();

        assert!(ue5_code.contains("UE5 Custom Node"));
        assert!(ue5_code.contains("return alice_sdf_custom_node.sdf_eval(p);"));
    }

    #[test]
    fn test_compute_shader() {
        let sphere = SdfNode::Sphere { radius: 1.0 };
        let shader = HlslShader::transpile(&sphere, HlslTranspileMode::Hardcoded);
        let compute = shader.to_compute_shader();

        assert!(compute.contains("[numthreads(256, 1, 1)]"));
        assert!(compute.contains("StructuredBuffer"));
        assert!(compute.contains("RWStructuredBuffer"));
    }

    // ============ Dynamic Mode Tests ============

    #[test]
    fn test_dynamic_sphere() {
        let sphere = SdfNode::Sphere { radius: 1.5 };
        let shader = HlslShader::transpile(&sphere, HlslTranspileMode::Dynamic);

        assert!(shader.source.contains("params["));
        assert_eq!(shader.param_layout.len(), 1);
        assert!((shader.param_layout[0] - 1.5).abs() < 1e-6);
        assert_eq!(shader.mode, HlslTranspileMode::Dynamic);
    }

    #[test]
    fn test_dynamic_smooth_union() {
        let shape = SdfNode::sphere(1.0).smooth_union(SdfNode::box3d(0.5, 0.5, 0.5), 0.3);
        let shader = HlslShader::transpile(&shape, HlslTranspileMode::Dynamic);

        // Should contain cbuffer references
        assert!(shader.source.contains("params["));
        // Smooth union emits k and inv_k (Division Exorcism)
        let k_idx = shader
            .param_layout
            .iter()
            .position(|&v| (v - 0.3).abs() < 1e-6);
        assert!(k_idx.is_some(), "k=0.3 should be in param_layout");
    }

    #[test]
    fn test_dynamic_extract_params() {
        let shape = SdfNode::sphere(1.5).translate(2.0, 3.0, 4.0);

        let shader = HlslShader::transpile(&shape, HlslTranspileMode::Dynamic);
        let extracted = HlslShader::extract_params(&shape);

        assert_eq!(shader.param_layout, extracted);
    }

    #[test]
    fn test_dynamic_compute_shader_has_cbuffer() {
        let sphere = SdfNode::Sphere { radius: 1.0 };
        let shader = HlslShader::transpile(&sphere, HlslTranspileMode::Dynamic);
        let compute = shader.to_compute_shader();

        assert!(compute.contains("cbuffer SdfParams"));
        assert!(compute.contains("float4 params[1024]"));
    }

    #[test]
    fn test_hardcoded_no_params() {
        let shape = SdfNode::sphere(1.0).translate(1.0, 2.0, 3.0);
        let shader = HlslShader::transpile(&shape, HlslTranspileMode::Hardcoded);

        assert!(!shader.source.contains("params["));
        assert!(shader.param_layout.is_empty());
    }

    #[test]
    fn test_dynamic_ue5_has_note() {
        let sphere = SdfNode::Sphere { radius: 1.0 };
        let shader = HlslShader::transpile(&sphere, HlslTranspileMode::Dynamic);
        let ue5_code = shader.to_ue5_custom_node();

        assert!(ue5_code.contains("Dynamic mode"));
    }

    #[test]
    fn test_ue5_material_function_export() {
        let shape = SdfNode::sphere(1.0).subtract(SdfNode::box3d(0.5, 0.5, 0.5));
        let shader = HlslShader::transpile(&shape, HlslTranspileMode::Hardcoded);
        let mf = shader.export_ue5_material_function();

        assert!(mf.contains("#pragma once"));
        assert!(mf.contains("AliceSdf_Eval"));
        assert!(mf.contains("AliceSdf_Normal"));
        assert!(mf.contains("sdf_eval"));
        assert!(mf.contains("MF_AliceSdf.ush"));
        assert!(!mf.contains("cbuffer SdfParams"));

        // Dynamic mode should include params
        let shader_dyn = HlslShader::transpile(&shape, HlslTranspileMode::Dynamic);
        let mf_dyn = shader_dyn.export_ue5_material_function();
        assert!(mf_dyn.contains("cbuffer SdfParams"));
    }

    /// Exhaustive test: every SdfNode variant transpiles without panic
    /// and produces valid HLSL containing `sdf_eval`.
    #[test]
    fn test_transpile_all_variants_exhaustive() {
        use glam::Vec2;

        let primitives: Vec<(&str, SdfNode)> = vec![
            ("sphere", SdfNode::sphere(1.0)),
            ("box3d", SdfNode::box3d(1.0, 0.5, 0.5)),
            ("cylinder", SdfNode::cylinder(0.5, 1.0)),
            ("torus", SdfNode::torus(1.0, 0.3)),
            (
                "plane",
                SdfNode::Plane {
                    normal: Vec3::Y,
                    distance: 0.0,
                },
            ),
            ("capsule", SdfNode::capsule(Vec3::ZERO, Vec3::Y, 0.3)),
            ("cone", SdfNode::cone(0.5, 1.0)),
            ("ellipsoid", SdfNode::ellipsoid(1.0, 0.5, 0.3)),
            ("rounded_cone", SdfNode::rounded_cone(0.5, 0.2, 1.0)),
            ("pyramid", SdfNode::pyramid(1.0)),
            ("octahedron", SdfNode::octahedron(1.0)),
            ("hex_prism", SdfNode::hex_prism(0.5, 1.0)),
            ("link", SdfNode::link(0.5, 0.3, 0.1)),
            ("rounded_box", SdfNode::rounded_box(1.0, 0.5, 0.5, 0.1)),
            ("capped_cone", SdfNode::capped_cone(1.0, 0.5, 0.2)),
            ("capped_torus", SdfNode::capped_torus(1.0, 0.3, 1.0)),
            ("rounded_cylinder", SdfNode::rounded_cylinder(0.5, 0.1, 1.0)),
            ("triangular_prism", SdfNode::triangular_prism(0.5, 1.0)),
            ("cut_sphere", SdfNode::cut_sphere(1.0, 0.3)),
            (
                "cut_hollow_sphere",
                SdfNode::cut_hollow_sphere(1.0, 0.3, 0.1),
            ),
            ("death_star", SdfNode::death_star(1.0, 0.8, 0.5)),
            ("solid_angle", SdfNode::solid_angle(0.5, 1.0)),
            ("rhombus", SdfNode::rhombus(0.5, 0.3, 1.0, 0.05)),
            ("horseshoe", SdfNode::horseshoe(1.0, 0.5, 0.3, 0.1, 0.05)),
            ("vesica", SdfNode::vesica(1.0, 0.5)),
            ("infinite_cylinder", SdfNode::infinite_cylinder(0.5)),
            ("infinite_cone", SdfNode::infinite_cone(0.5)),
            ("gyroid", SdfNode::gyroid(1.0, 0.1)),
            ("schwarz_p", SdfNode::schwarz_p(1.0, 0.1)),
            ("heart", SdfNode::heart(1.0)),
            ("tube", SdfNode::tube(0.5, 0.1, 1.0)),
            ("barrel", SdfNode::barrel(0.5, 1.0, 0.2)),
            ("diamond", SdfNode::diamond(0.5, 1.0)),
            ("egg", SdfNode::egg(1.0, 0.5)),
            (
                "superellipsoid",
                SdfNode::superellipsoid(1.0, 0.5, 0.5, 0.5, 0.5),
            ),
            ("rounded_x", SdfNode::rounded_x(0.5, 0.1, 1.0)),
            ("pie", SdfNode::pie(1.0, 0.5, 1.0)),
            ("trapezoid", SdfNode::trapezoid(0.5, 0.3, 1.0, 0.5)),
            ("parallelogram", SdfNode::parallelogram(0.5, 1.0, 0.2, 0.5)),
            ("tunnel", SdfNode::tunnel(0.5, 1.0, 0.5)),
            (
                "uneven_capsule",
                SdfNode::uneven_capsule(0.3, 0.5, 1.0, 0.5),
            ),
            ("arc_shape", SdfNode::arc_shape(1.0, 0.5, 0.1, 1.0)),
            ("moon", SdfNode::moon(0.5, 1.0, 0.8, 1.0)),
            ("cross_shape", SdfNode::cross_shape(0.5, 0.1, 0.05, 1.0)),
            ("blobby_cross", SdfNode::blobby_cross(0.5, 1.0)),
            ("parabola_segment", SdfNode::parabola_segment(0.5, 1.0, 0.5)),
            ("regular_polygon", SdfNode::regular_polygon(0.5, 6, 1.0)),
            ("star_polygon", SdfNode::star_polygon(0.5, 5, 2.0, 1.0)),
            (
                "chamfered_cube",
                SdfNode::chamfered_cube(0.5, 0.5, 0.5, 0.1),
            ),
            (
                "stairs",
                SdfNode::try_stairs(0.3, 0.2, 5, 0.5).expect("5 steps"),
            ),
            ("helix", SdfNode::helix(1.0, 0.1, 0.5, 2.0)),
            ("tetrahedron", SdfNode::tetrahedron(1.0)),
            ("dodecahedron", SdfNode::dodecahedron(1.0)),
            ("icosahedron", SdfNode::icosahedron(1.0)),
            ("truncated_octahedron", SdfNode::truncated_octahedron(1.0)),
            ("truncated_icosahedron", SdfNode::truncated_icosahedron(1.0)),
            ("box_frame", SdfNode::box_frame(Vec3::splat(1.0), 0.1)),
            ("diamond_surface", SdfNode::diamond_surface(1.0, 0.1)),
            ("neovius", SdfNode::neovius(1.0, 0.1)),
            ("lidinoid", SdfNode::lidinoid(1.0, 0.1)),
            ("iwp", SdfNode::iwp(1.0, 0.1)),
            ("frd", SdfNode::frd(1.0, 0.1)),
            ("fischer_koch_s", SdfNode::fischer_koch_s(1.0, 0.1)),
            ("pmy", SdfNode::pmy(1.0, 0.1)),
            ("triangle", SdfNode::triangle(Vec3::X, Vec3::Y, Vec3::Z)),
            (
                "bezier",
                SdfNode::bezier(Vec3::ZERO, Vec3::new(0.5, 1.0, 0.0), Vec3::X, 0.1),
            ),
            ("circle_2d", SdfNode::circle_2d(0.5, 1.0)),
            ("rect_2d", SdfNode::rect_2d(0.5, 0.3, 1.0)),
            (
                "segment_2d",
                SdfNode::segment_2d(0.0, 0.0, 1.0, 1.0, 0.1, 1.0),
            ),
            (
                "polygon_2d",
                SdfNode::polygon_2d(
                    vec![
                        Vec2::new(0.0, 0.0),
                        Vec2::new(1.0, 0.0),
                        Vec2::new(0.5, 1.0),
                    ],
                    1.0,
                ),
            ),
            (
                "rounded_rect_2d",
                SdfNode::rounded_rect_2d(0.5, 0.3, 0.1, 1.0),
            ),
            ("annular_2d", SdfNode::annular_2d(0.5, 0.1, 1.0)),
        ];

        for (name, prim) in &primitives {
            let shader = HlslShader::transpile(prim, HlslTranspileMode::Hardcoded);
            assert!(
                shader.source.contains("float sdf_eval(float3 p)"),
                "HLSL transpile failed for primitive '{}': missing sdf_eval",
                name,
            );
        }

        // Operations
        let a = SdfNode::sphere(1.0);
        let b = SdfNode::box3d(0.5, 0.5, 0.5);
        let operations: Vec<(&str, SdfNode)> = vec![
            ("union", a.clone().union(b.clone())),
            ("intersection", a.clone().intersection(b.clone())),
            ("subtract", a.clone().subtract(b.clone())),
            ("smooth_union", a.clone().smooth_union(b.clone(), 0.2)),
            (
                "smooth_intersection",
                a.clone().smooth_intersection(b.clone(), 0.2),
            ),
            ("smooth_subtract", a.clone().smooth_subtract(b.clone(), 0.2)),
            ("chamfer_union", a.clone().chamfer_union(b.clone(), 0.2)),
            (
                "chamfer_intersection",
                a.clone().chamfer_intersection(b.clone(), 0.2),
            ),
            (
                "chamfer_subtract",
                a.clone().chamfer_subtract(b.clone(), 0.2),
            ),
            ("stairs_union", a.clone().stairs_union(b.clone(), 0.2, 4.0)),
            (
                "stairs_intersection",
                a.clone().stairs_intersection(b.clone(), 0.2, 4.0),
            ),
            (
                "stairs_subtract",
                a.clone().stairs_subtract(b.clone(), 0.2, 4.0),
            ),
            (
                "columns_union",
                a.clone().columns_union(b.clone(), 0.2, 4.0),
            ),
            (
                "columns_intersection",
                a.clone().columns_intersection(b.clone(), 0.2, 4.0),
            ),
            (
                "columns_subtract",
                a.clone().columns_subtract(b.clone(), 0.2, 4.0),
            ),
            ("xor", a.clone().xor(b.clone())),
            ("morph", a.clone().morph(b.clone(), 0.5)),
            ("pipe", a.clone().pipe(b.clone(), 0.2)),
            ("engrave", a.clone().engrave(b.clone(), 0.1)),
            ("groove", a.clone().groove(b.clone(), 0.2, 0.1)),
            ("tongue", a.clone().tongue(b.clone(), 0.2, 0.1)),
            (
                "exp_smooth_union",
                a.clone().exp_smooth_union(b.clone(), 0.2),
            ),
            (
                "exp_smooth_intersection",
                a.clone().exp_smooth_intersection(b.clone(), 0.2),
            ),
            ("exp_smooth_subtract", a.exp_smooth_subtract(b, 0.2)),
        ];

        for (name, op) in &operations {
            let shader = HlslShader::transpile(op, HlslTranspileMode::Hardcoded);
            assert!(
                shader.source.contains("float sdf_eval(float3 p)"),
                "HLSL transpile failed for operation '{}': missing sdf_eval",
                name,
            );
        }

        // Transforms & Modifiers
        let s = SdfNode::sphere(1.0);
        let modifiers: Vec<(&str, SdfNode)> = vec![
            ("translate", s.clone().translate(1.0, 0.0, 0.0)),
            ("rotate", s.clone().rotate_euler(0.5, 0.0, 0.0)),
            ("scale", s.clone().scale(2.0)),
            ("scale_xyz", s.clone().scale_xyz(1.0, 2.0, 0.5)),
            ("twist", s.clone().twist(1.0)),
            ("bend", s.clone().bend(0.5)),
            ("round", s.clone().round(0.1)),
            ("onion", s.clone().onion(0.1)),
            ("elongate", s.clone().elongate(0.5, 0.0, 0.0)),
            ("repeat_infinite", s.clone().repeat_infinite(3.0, 3.0, 3.0)),
            ("mirror", s.clone().mirror(true, false, false)),
            ("octant_mirror", s.clone().octant_mirror()),
            ("revolution", s.clone().revolution(0.5)),
            ("extrude", s.clone().extrude(0.5)),
            ("noise", s.clone().noise(0.1, 2.0, 42)),
            ("taper", s.clone().taper(0.5)),
            ("displacement", s.clone().displacement(0.1)),
            ("polar_repeat", s.clone().polar_repeat(6)),
            ("shear", s.clone().shear(0.1, 0.0, 0.0)),
            ("animated", s.clone().animated(1.0, 0.5)),
            ("with_material", s.with_material(1)),
        ];

        for (name, m) in &modifiers {
            let shader = HlslShader::transpile(m, HlslTranspileMode::Hardcoded);
            assert!(
                shader.source.contains("float sdf_eval(float3 p)"),
                "HLSL transpile failed for modifier '{}': missing sdf_eval",
                name,
            );
        }
    }
}
