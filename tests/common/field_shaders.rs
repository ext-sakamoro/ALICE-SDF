//! Runs the shader source of a list of trees over points, one language at a time, for a test that
//! compares each language with the same closed forms.
//!
//! GLSL and HLSL are compiled as C++ against `glsl_cpu_shim.h` / `hlsl_cpu_shim.h` and run on the
//! CPU, WGSL and MSL run on a GPU. A language that cannot run here is [`Run::Skipped`] with the
//! reason; `ALICE_SDF_REQUIRE_CXX`, `ALICE_SDF_REQUIRE_GPU` and `ALICE_SDF_REQUIRE_METAL` turn a
//! missing compiler or device into a failure.
//!
//! Author: Moroya Sakamoto
#![allow(
    dead_code,
    unused_imports,
    reason = "each feature set uses part of this module"
)]

use alice_sdf::SdfNode;
use glam::Vec3;

/// What a language gave
pub enum Run {
    /// The floats of every point, in order
    Values(Vec<f32>),
    /// The language did not run here, and why
    Skipped(&'static str),
}

/// A point and the index of the tree it is for
pub type Job = (usize, Vec3);

#[cfg(any(feature = "glsl", feature = "hlsl"))]
mod cxx {
    use super::Job;
    use std::io::{Read, Write};
    use std::path::Path;
    use std::process::{Command, Stdio};

    fn compiler() -> Option<String> {
        let candidates: Vec<String> = std::env::var("ALICE_SDF_CXX")
            .map(|c| vec![c])
            .unwrap_or_else(|_| vec!["c++".into(), "clang++".into(), "g++".into()]);
        let found = candidates.iter().find(|c| {
            Command::new(c)
                .arg("--version")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        });
        assert!(
            found.is_some() || std::env::var_os("ALICE_SDF_REQUIRE_CXX").is_none(),
            "ALICE_SDF_REQUIRE_CXX is set but no C++ compiler was found (tried {})",
            candidates.join(", ")
        );
        found.cloned()
    }

    /// Unsuffixed float literals get an `f`: they are `double` in C++ and `float` in a shader
    pub fn float_literals(src: &str) -> String {
        let b: Vec<char> = src.chars().collect();
        let digit = |i: usize| b.get(i).is_some_and(char::is_ascii_digit);
        let mut out = String::with_capacity(src.len() + src.len() / 8);
        let mut i = 0;
        while i < b.len() {
            let after_name =
                i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == '_' || b[i - 1] == '.');
            if after_name || !(digit(i) || (b[i] == '.' && digit(i + 1))) {
                out.push(b[i]);
                i += 1;
                continue;
            }
            let start = i;
            let mut float = false;
            while digit(i) {
                i += 1;
            }
            if b.get(i) == Some(&'.') {
                float = true;
                i += 1;
                while digit(i) {
                    i += 1;
                }
            }
            if matches!(b.get(i), Some('e' | 'E')) {
                float = true;
                i += 1;
                if matches!(b.get(i), Some('+' | '-')) {
                    i += 1;
                }
                while digit(i) {
                    i += 1;
                }
            }
            out.extend(&b[start..i]);
            if float && !matches!(b.get(i), Some('f' | 'F')) {
                out.push('f');
            }
        }
        out
    }

    /// Each source in its own namespace `t<i>` behind `prelude`, and a host that reads jobs and
    /// writes the `per` floats `call(i)` stores in `o`. `point` is the language's three-vector.
    /// `None` without a compiler
    pub fn run(
        name: &str,
        prelude: &str,
        point: &str,
        sources: &[String],
        per: usize,
        call: impl Fn(usize) -> String,
        jobs: &[Job],
    ) -> Option<Vec<f32>> {
        let cxx = compiler()?;
        let mut src = prelude.to_owned();
        let mut arms = String::new();
        for (i, s) in sources.iter().enumerate() {
            src.push_str(&format!("\nnamespace t{i} {{\n{}\n}}\n", float_literals(s)));
            arms.push_str(&format!("        case {i}u: {{ {} break; }}\n", call(i)));
        }
        src.push_str(&format!(
            r"
static bool read_exact(void *dst, unsigned long n) {{
    char *c = (char *)dst; unsigned long have = 0;
    while (have < n) {{ long r = read(0, c + have, n - have); if (r <= 0) return false; have += (unsigned long)r; }}
    return true;
}}
static bool write_exact(const void *from, unsigned long n) {{
    const char *c = (const char *)from; unsigned long sent = 0;
    while (sent < n) {{ long r = write(1, c + sent, n - sent); if (r <= 0) return false; sent += (unsigned long)r; }}
    return true;
}}
int main() {{
    ALICE_SDF_SET_BINARY_IO();
    unsigned int count = 0;
    if (!read_exact(&count, 4)) return 2;
    for (unsigned int k = 0; k < count; ++k) {{
        unsigned int tree = 0;
        float buf[3];
        float o[{per}];
        if (!read_exact(&tree, 4) || !read_exact(buf, 12)) return 3;
        {point} p = {point}(buf[0], buf[1], buf[2]);
        switch (tree) {{
{arms}        default: return 5;
        }}
        if (!write_exact(o, sizeof(o))) return 4;
    }}
    return 0;
}}
"
        ));

        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("field_shaders");
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let cpp = dir.join(format!("{name}.cpp"));
        let bin = dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
        std::fs::write(&cpp, src).expect("write the C++ source");
        let built = Command::new(&cxx)
            .args([
                "-std=c++17",
                "-O1",
                "-ffp-contract=off",
                "-fno-strict-aliasing",
                "-w",
            ])
            .arg(&cpp)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap_or_else(|e| panic!("cannot run {cxx}: {e}"));
        assert!(
            built.status.success(),
            "{name}: C++ compile failed:\n{}",
            String::from_utf8_lossy(&built.stderr)
                .lines()
                .take(16)
                .collect::<Vec<_>>()
                .join("\n")
        );

        let count = u32::try_from(jobs.len()).expect("job count");
        let mut payload = count.to_ne_bytes().to_vec();
        for (tree, p) in jobs {
            payload.extend_from_slice(&u32::try_from(*tree).expect("tree index").to_ne_bytes());
            for v in p.to_array() {
                payload.extend_from_slice(&v.to_ne_bytes());
            }
        }
        let mut child = Command::new(&bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("run the evaluator");
        let mut stdin = child.stdin.take().expect("piped stdin");
        let writer = std::thread::spawn(move || stdin.write_all(&payload));
        let mut raw = Vec::new();
        child
            .stdout
            .take()
            .expect("piped stdout")
            .read_to_end(&mut raw)
            .expect("read the values");
        let sent = writer.join().expect("writer thread");
        let status = child.wait().expect("wait");
        assert!(status.success(), "{name}: evaluator exited with {status}");
        sent.expect("write the points");
        assert_eq!(raw.len(), jobs.len() * per * 4, "{name}: output size");
        Some(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_ne_bytes(*c))
                .collect(),
        )
    }
}

/// `sdf_eval` in GLSL: one float per job
#[cfg(feature = "glsl")]
pub fn glsl(name: &str, trees: &[SdfNode], jobs: &[Job]) -> Run {
    use alice_sdf::compiled::{GlslShader, GlslTranspileMode};
    let sources: Vec<String> = trees
        .iter()
        .map(|n| GlslShader::transpile(n, GlslTranspileMode::Hardcoded).source)
        .collect();
    let prelude = format!("#define ALICE_PRECISE\n{}", include_str!("glsl_cpu_shim.h"));
    let call = |i| format!("o[0] = t{i}::sdf_eval(p);");
    cxx::run(name, &prelude, "vec3", &sources, 1, call, jobs)
        .map_or(Run::Skipped("no C++ compiler"), Run::Values)
}

/// `sdf_eval_scaled` in GLSL: the value and the scale, two floats per job
#[cfg(feature = "glsl")]
pub fn glsl_scaled(name: &str, trees: &[SdfNode], jobs: &[Job]) -> Run {
    use alice_sdf::compiled::{GlslShader, GlslTranspileMode};
    let sources: Vec<String> = trees
        .iter()
        .map(|n| GlslShader::transpile_with_scale(n, GlslTranspileMode::Hardcoded).source)
        .collect();
    let prelude = format!("#define ALICE_PRECISE\n{}", include_str!("glsl_cpu_shim.h"));
    let call = |i| format!("vec2 r = t{i}::sdf_eval_scaled(p); o[0] = r.x; o[1] = r.y;");
    cxx::run(name, &prelude, "vec3", &sources, 2, call, jobs)
        .map_or(Run::Skipped("no C++ compiler"), Run::Values)
}

/// The HLSL source of a tree without free parameters
#[cfg(feature = "hlsl")]
fn hlsl_source(node: &SdfNode) -> String {
    use alice_sdf::compiled::{HlslShader, HlslTranspileMode};
    let shader = HlslShader::transpile(node, HlslTranspileMode::Hardcoded);
    assert!(shader.param_layout.is_empty(), "hardcoded parameters");
    shader.source
}

/// `sdf_eval` in HLSL: one float per job
#[cfg(feature = "hlsl")]
pub fn hlsl(name: &str, trees: &[SdfNode], jobs: &[Job]) -> Run {
    let sources: Vec<String> = trees.iter().map(hlsl_source).collect();
    let call = |i| format!("o[0] = t{i}::sdf_eval(p);");
    let prelude = include_str!("hlsl_cpu_shim.h");
    cxx::run(name, prelude, "float3", &sources, 1, call, jobs)
        .map_or(Run::Skipped("no C++ compiler"), Run::Values)
}

/// BlinkScript's field body, which is the HLSL one: the text is required to be equal, then run
#[cfg(feature = "blinkscript")]
pub fn blinkscript(name: &str, trees: &[SdfNode], jobs: &[Job]) -> Run {
    use alice_sdf::compiled::{BlinkScriptShader, BlinkScriptTranspileMode};
    for (i, node) in trees.iter().enumerate() {
        let blink = BlinkScriptShader::transpile(node, BlinkScriptTranspileMode::Hardcoded);
        assert_eq!(blink.source, hlsl_source(node), "tree {i}");
    }
    hlsl(name, trees, jobs)
}

/// Runs `one(tree, its points)` per tree and puts the values back in the order of `jobs`
fn per_tree(trees: usize, jobs: &[Job], mut one: impl FnMut(usize, &[Vec3]) -> Vec<f32>) -> Run {
    let mut out = vec![f32::NAN; jobs.len()];
    for tree in 0..trees {
        let (at, pts): (Vec<usize>, Vec<Vec3>) = jobs
            .iter()
            .enumerate()
            .filter(|(_, j)| j.0 == tree)
            .map(|(k, j)| (k, j.1))
            .unzip();
        if pts.is_empty() {
            continue;
        }
        let got = one(tree, &pts);
        assert_eq!(got.len(), pts.len(), "tree {tree}: output size");
        for (k, v) in at.into_iter().zip(got) {
            out[k] = v;
        }
    }
    Run::Values(out)
}

/// `sdf_eval` in WGSL on a GPU: one float per job
#[cfg(feature = "gpu")]
pub fn wgsl(trees: &[SdfNode], jobs: &[Job]) -> Run {
    use alice_sdf::compiled::{GpuError, GpuEvaluator};
    let mut evaluators = Vec::new();
    for (i, node) in trees.iter().enumerate() {
        match GpuEvaluator::new(node) {
            Ok(g) => evaluators.push(g),
            Err(GpuError::NoAdapter) => {
                assert!(
                    std::env::var_os("ALICE_SDF_REQUIRE_GPU").is_none(),
                    "ALICE_SDF_REQUIRE_GPU is set but no adapter was found"
                );
                return Run::Skipped("no GPU adapter");
            }
            Err(e) => panic!("WGSL tree {i}: {e}"),
        }
    }
    per_tree(trees.len(), jobs, |i, pts| {
        super::gpu_batches::eval_in_batches(&evaluators[i], pts)
            .unwrap_or_else(|e| panic!("WGSL tree {i}: {e}"))
    })
}

/// `sdf_eval` in MSL on Metal: one float per job
#[cfg(all(feature = "msl", target_os = "macos"))]
pub fn msl(trees: &[SdfNode], jobs: &[Job]) -> Run {
    use alice_sdf::compiled::msl::MslShader;
    use alice_sdf::compiled::{GpuError, TranspileMode};
    let device = match alice_sdf::gpu_context::metal_system_device() {
        Ok(d) => d,
        Err(GpuError::NoAdapter) => {
            assert!(
                std::env::var_os("ALICE_SDF_REQUIRE_METAL").is_none(),
                "ALICE_SDF_REQUIRE_METAL is set but no Metal device was found"
            );
            return Run::Skipped("no Metal device");
        }
        Err(e) => panic!("Metal device: {e}"),
    };
    per_tree(trees.len(), jobs, |i, pts| {
        let shader = MslShader::transpile(&trees[i], TranspileMode::Hardcoded)
            .unwrap_or_else(|e| panic!("MSL tree {i}: {e}"));
        super::gpu_batches::in_batches(pts, |chunk| metal_batch(&device, &shader, chunk))
            .unwrap_or_else(|e| panic!("MSL tree {i}: {e}"))
    })
}

#[cfg(all(feature = "msl", target_os = "macos"))]
fn metal_batch(
    device: &metal::Device,
    shader: &alice_sdf::compiled::msl::MslShader,
    pts: &[Vec3],
) -> Result<Vec<f32>, String> {
    use metal::{MTLResourceOptions, MTLSize};
    let required = alice_sdf::compiled::msl::MslShader::REQUIRED_COMPILE_OPTIONS;
    assert_eq!(required.language_version, (2, 0), "map the new version");
    let options = metal::CompileOptions::new();
    options.set_fast_math_enabled(required.fast_math_enabled);
    options.set_language_version(metal::MTLLanguageVersion::V2_0);
    let library = device.new_library_with_source(&shader.source, &options)?;
    let function = library.get_function(&shader.entry_point, None)?;
    let pipeline = device.new_compute_pipeline_state_with_function(&function)?;

    // points and distances are both four floats
    let shared = MTLResourceOptions::StorageModeShared;
    let input: Vec<[f32; 4]> = pts.iter().map(|p| [p.x, p.y, p.z, 0.0]).collect();
    let bytes = (input.len() * 16) as u64;
    let points = device.new_buffer_with_data(input.as_ptr().cast(), bytes, shared);
    let distances = device.new_buffer(bytes, shared);
    let count = pts.len() as u32;
    let count = device.new_buffer_with_data(std::ptr::addr_of!(count).cast(), 4, shared);
    // the byte sizes of the runtime-sized arrays: both have this one
    let sizes = [bytes as u32; 8];
    let sizes = device.new_buffer_with_data(sizes.as_ptr().cast(), 32, shared);

    let queue = device.new_command_queue();
    let commands = queue.new_command_buffer();
    let encoder = commands.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(0, Some(&points), 0);
    encoder.set_buffer(1, Some(&distances), 0);
    encoder.set_buffer(2, Some(&count), 0);
    encoder.set_buffer(u64::from(shader.sizes_buffer_slot), Some(&sizes), 0);
    let threads = u64::from(shader.workgroup_size[0].max(1));
    let groups = (pts.len() as u64).div_ceil(threads);
    encoder.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(threads, 1, 1));
    encoder.end_encoding();
    commands.commit();
    commands.wait_until_completed();
    // SAFETY: the buffer holds `pts.len()` groups of four floats, is shared with the CPU, and the
    // command buffer that writes it has completed
    let raw =
        unsafe { std::slice::from_raw_parts(distances.contents().cast::<f32>(), pts.len() * 4) };
    Ok(raw.chunks_exact(4).map(|c| c[0]).collect())
}
