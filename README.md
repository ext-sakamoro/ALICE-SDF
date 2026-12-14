# ALICE-SDF

<p align="center">
  <img src="asset/logo-on-light.jpeg" alt="ALICE-SDF Logo" width="480">
</p>

Signed distance functions for Rust. A shape is a tree of primitives,
CSG operations, transforms and modifiers. The crate evaluates the tree on the
CPU (scalar, SIMD, BVH and JIT evaluators), transpiles it to GLSL, WGSL, HLSL
and Metal, and turns it into meshes and file formats.

English | [日本語](README_JP.md)

[![crates.io](https://img.shields.io/crates/v/alice-sdf.svg)](https://crates.io/crates/alice-sdf)
[![docs.rs](https://img.shields.io/docsrs/alice-sdf)](https://docs.rs/alice-sdf)
[![MSRV](https://img.shields.io/crates/msrv/alice-sdf)](#minimum-supported-rust-version)
[![CI](https://github.com/ext-sakamoro/ALICE-SDF/actions/workflows/ci.yml/badge.svg)](https://github.com/ext-sakamoro/ALICE-SDF/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Proprietary-lightgrey)](LICENSE-Proprietary)

The same tree drives every backend, and the CPU evaluators return the same
bits as each other on every platform CI tests. That makes the tree usable as
the single description of a shape: the shader that renders it, the collider
that a physics engine queries, and the mesh that is exported or printed are
all computed from it, not from separate approximations.
<!-- claim-test: every_cpu_evaluator_is_bit_identical -->

It is not a mesh modeller or a renderer. The GPU shaders are not bit-exact
with the CPU (they agree within a tolerance), the value after some modifiers
(twist, bend, displacement and similar) is a bound on the distance rather than
the distance itself, and turning a field into a fine mesh costs time and memory
that grow with the resolution.

## Contents

- [Installation](#installation)
- [Example](#example)
- [Determinism](#determinism)
- [What is included](#what-is-included)
- [Validation and known defects](#validation-and-known-defects)
- [Cargo features](#cargo-features)
- [Bindings](#bindings)
- [Performance](#performance)
- [Minimum supported Rust version](#minimum-supported-rust-version)
- [Building and testing](#building-and-testing)
- [Related crates](#related-crates)
- [License](#license)

## Installation

```sh
cargo add alice-sdf
```

Without the command-line tool (the `cli` feature, on by default):

```sh
cargo add alice-sdf --no-default-features
```

Python bindings are on PyPI:

```sh
pip install alice-sdf
```

## Example

A sphere with a box cut out of it, evaluated, compiled and meshed. The same
code is the crate-level doctest in `src/lib.rs`, so it is compiled and run by
`cargo test`.

```rust
use alice_sdf::prelude::*;

// A unit sphere minus a box (box3d takes full extents)
let shape = SdfNode::sphere(1.0).subtract(SdfNode::box3d(1.0, 1.0, 1.0));

// Signed distance: negative inside, zero on the surface, positive outside
let p = Vec3::new(0.9, 0.0, 0.0);
let d = eval(&shape, p);
assert!(d < 0.0);

// Compiled to bytecode for repeated evaluation, with the same bits
let compiled = CompiledSdf::compile(&shape);
assert_eq!(eval_compiled(&compiled, p).to_bits(), d.to_bits());

// A triangle mesh by marching cubes
let mesh = sdf_to_mesh(
    &shape,
    Vec3::splat(-1.5),
    Vec3::splat(1.5),
    &MarchingCubesConfig::default(),
);
assert!(!mesh.indices.is_empty());
```

More programs are in [`examples/`](examples/), and a longer walkthrough
(recipes, Python, the LOL language) is in
[`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md).

## Determinism

The CPU evaluators (the tree evaluator, compiled scalar, 8-wide SIMD, BVH and
the Cranelift JIT) return bit-identical distances for the same tree and point.
Two rules make that hold across platforms:

- Every transcendental (`sin`, `atan2`, `exp`, `powf`, …) goes through
  [`alice-det-math`](https://crates.io/crates/alice-det-math), never the
  platform `libm`.
- `a * b + c` is always two roundings; nothing is fused into a multiply-add.

`scripts/det_math_guard.py` fails CI on a platform `libm` call or a `mul_add`
in the evaluator and law directories.

| Test | What it pins | Where it runs in CI |
|------|--------------|---------------------|
| `tests/test_det_parity.rs` | every CPU evaluator against the tree evaluator, bit for bit | macOS (ARM64), Linux (x86_64), Windows (x86_64); the JIT with `--features jit` |
| `tests/test_det_golden.rs` | a SHA-256 of the tree evaluator's bits per corpus shape | the same three |
| `tests/test_gpu_law_parity.rs` | WGSL against the CPU within a tolerance; axis ties of `atan2` exactly | Linux, on a software Vulkan device (lavapipe) |
<!-- claim-test: tree_evaluator_bits_match_recorded_hashes -->

**Not covered.** `wasm32` is built in CI but the tests above are not run on
it. The GPU shaders (WGSL, GLSL, HLSL, Metal) are a tolerance domain, not a
bit-exact one. Targets that do not follow IEEE 754 for the basic operations,
and builds with fast-math style flags, are outside the guarantee. The
bit-identity is for finite transcendental arguments: a non-finite or
astronomically large `twist` / `bend` angle (strength times coordinate
overflowing to `±inf` / `NaN`) on box-family shapes can make the Cranelift
JIT return `NaN` where the tree evaluator — the reference — returns a value,
because the JIT's `fmax` / `fmin` propagate `NaN` and Rust's `f32::max` /
`min` do not; this edge is tracked for a fix.

**Determinism is not correctness.** Matching bits say every machine computes
the same numbers; whether the numbers are right is checked separately, see
[Validation and known defects](#validation-and-known-defects).

## What is included

Every public module, grouped by area with a one-line summary and the feature it
needs, is listed in [`docs/MODULES.md`](docs/MODULES.md). API details are on
[docs.rs](https://docs.rs/alice-sdf).

| Area | Highlights |
|------|-----------|
| Shapes | primitives including Platonic and Archimedean solids, TPMS surfaces and extruded 2D shapes; `MetricBall`, whose norm is a parameter |
| Operations | union, intersection, subtraction and their smooth, chamfer, stairs, exponential and column variants; XOR, morph; `MetricBlend` |
| Transforms and modifiers | translate, rotate, scale, projective, lattice deformation, skinning; twist, bend, repetition, mirror and symmetry folds, displacement, shell, IFS |
| Evaluation | tree evaluator, compiled bytecode (scalar, SIMD, BVH), Cranelift JIT, GPU compute through wgpu; interval arithmetic, analytic and automatic gradients, Lipschitz bounds |
| Shader output | GLSL, WGSL, HLSL, Metal (from the WGSL output through naga), BlinkScript, and dependency-free Rust source |
| Meshing | marching cubes (uniform, adaptive, GPU), dual contouring, decimation, LOD chains, manifold repair, UV unwrap, meshlets, meshopt-compatible codecs |
| File formats | `.asdf` / `.asdf.json` trees; OBJ, glTF, FBX, USD, Alembic, STL, PLY, 3MF, STEP, IGES, MagicaVoxel, Gaussian splats, OpenVDB |
| Analysis | printability (erosion proof with a three-valued verdict, wall thickness, overhang), volume and surface area, tight bounding boxes, SDF-to-SDF collision |
| Worlds | sparse voxel octree, voxel destruction, terrain with erosion, cone-traced global illumination |

## Validation and known defects

Tests in `tests/` compare results with closed-form values or with an
independent computation: smooth operations, metric fields, interval enclosures
(`test_interval_soundness.rs`), tight bounds, printability, mesh orientation and
topology, STEP export, the meshopt codecs against the reference library's
vectors, and file-format round trips. Shader output is compiled with naga (and
Metal) in CI. Golden hashes only detect change, so they are kept separate from
these tests.

[`docs/oracle-status.md`](docs/oracle-status.md) is generated from `tests/` and
lists every test by status, including tests kept red on purpose
(`#[ignore = "known defect: …"]`) until the implementation is fixed.

[`docs/wiring-status.md`](docs/wiring-status.md) lists public items that
nothing outside the tests calls, matched by name. `scripts/wiring_guard.py`
fails CI when a new one appears without a reason.
[`docs/integration-status.md`](docs/integration-status.md) does the same with
references resolved by rust-analyzer (`scripts/scip_reach.py`), so a same-named
item elsewhere does not count as a caller; CI fails on a new public item that
no example, binding or other module reaches.

[`docs/node-support.md`](docs/node-support.md) lists, for every `SdfNode`
variant, which backends handle it: the tree and interval evaluators, the
bytecode compiler, both JITs, the Metal and Rust emitters, and the C and Python
constructors. `tests/test_node_backend_matrix.rs` fails CI when a cell changes
without the table, and when a variant has no test entry.

`scripts/ci_test_coverage_check.py` fails CI when a test file gated on a feature
is not run by any CI step with that feature, so a feature-gated test cannot
report green by running zero tests.

On every push that changes the library, CI (`.github/workflows/bake.yml`) builds
meshes on the GPU (lavapipe) and the CPU for a few scenes with
[`examples/bake_assets`](examples/bake_assets/main.rs), together with glTF,
`.abm`, `.nanite`, the SDF tree and its bytecode and the collider data (tight
AABB, volume, centre of mass, inertia tensor). It checks the files from disk
(watertight, GPU and CPU meshes agree, vertices on the surface, closed-form
volume and inertia) and keeps them as a workflow artifact.

## Cargo features

<!-- readme-sync: features -->
| Feature | Default | Description |
|---------|:-------:|-------------|
| `cli` | yes | The `alice-sdf` command-line tool (clap). |
| `asdf` | yes | Binary `.asdf` files in the bincode 1 layout through alice-serial's bincode1 (`save_asdf` / `load_asdf`, `io::save` / `io::load` on a `.asdf` path). Turned on by `cli`, `asp`, `ffi` and `python`; without it alice-serial is not built and a `.asdf` path is refused (`.asdf.json` still works). |
| `triangle-cells` | yes | The CPU march evaluates the triangle cells of an ASKC sidecar (s and d_b from its triangles and rim segments). On until the plane records replace every triangle cell; without it a field with kink cells is refused at validation and the march holds no triangle evaluation. |
| `image` | | PNG / JPEG decoding for heightmaps and texture fitting. |
| `texture-fit` | | Fit a bitmap texture with procedural noise formulas. Implies `image` and `cli`. |
| `jit` | | Native evaluation through Cranelift (scalar and 8-wide). |
| `gpu` | | GPU evaluation and WGSL output through wgpu. |
| `gpu-mesh` | | Marching cubes on the GPU. Implies `gpu`. |
| `gpu-slot-guard` | | For this crate's own tests only (its dev-dependency on itself turns it on): a real GPU adapter only when `ALICE_GPU_SLOT` is set, and `ALICE_SDF_TEST_FALLBACK_ADAPTER=1` requires a software adapter. Not for applications. |
| `test-hooks` | | Test-only, not a supported API: for this crate's own tests only (its dev-dependency on itself turns it on): the sheet field's test hooks (a field with a stated device speed, a raised work budget, a slice of a fixed step count, a lower slice limit) and the kink point evaluator. A consumer never turns it on. |
| `volume` | | Bake a field into a 3D texture. Implies `gpu`. |
| `glsl` | | GLSL output (Unity, OpenGL, Vulkan, Shadertoy). |
| `hlsl` | | HLSL output (Unreal Engine, DirectX). |
| `msl` | | Metal Shading Language output, converted from WGSL with naga. On macOS it also runs `GpuEvaluator` on Metal with fast math off, so `a * b + c` keeps two roundings. Implies `gpu`. |
| `blinkscript` | | BlinkScript output for Nuke. Implies `hlsl`. |
| `rust` | | Dependency-free Rust source (`fn sdf`, `fn normal`) bit-identical to `eval_compiled`, for `build.rs`. |
| `all-shaders` | | `gpu`, `glsl`, `hlsl`, `msl` and `blinkscript`. |
| `svo` | | Sparse voxel octree. |
| `svo-gpu` | | Sparse voxel octree with GPU support. Implies `svo` and `gpu`. |
| `destruction` | | Voxel destruction. |
| `terrain` | | Heightmap terrain with erosion and caves. |
| `gi` | | Cone-traced global illumination. Implies `svo`. |
| `aaa` | | `volume`, `gpu-mesh`, `svo-gpu`, `destruction`, `terrain` and `gi`. |
| `ffi` | | C ABI for C, C++, C#, Unity and Unreal Engine. |
| `unity` | | `ffi` and `glsl`. |
| `unreal` | | `ffi`, `hlsl`, `glsl` and `gpu`: what the Unreal Engine plugin calls. |
| `python` | | Python bindings (PyO3 + NumPy). |
| `godot` | | Godot 4 GDExtension. |
| `wasm` | | WebAssembly bindings through `wasm-bindgen` (built for `wasm32` only). |
| `openvdb` | | OpenVDB float grid input and output. |
| `physics` | | SDF colliders and simulation modifiers for [`alice-physics`](https://crates.io/crates/alice-physics), and `LiveSdf`: one editable shape shared by the world's collider, a world participant and a chunked render mesh that re-meshes only the chunks a change reaches. `LiveSdf::apply_world_contacts` turns the contacts the world recorded in the last step into craters, and the world wakes resting bodies when the shape changes. |
| `codec` | | Volume compression with [`alice-codec`](https://crates.io/crates/alice-codec). |
| `sdf-cache` | | Evaluation cache with [`alice-cache`](https://crates.io/crates/alice-cache). |
| `asp` | | ALICE Streaming Protocol packets with [`libasp`](https://crates.io/crates/libasp) (its default features only). |
| `font` | | Glyph outlines from `alice-font`. Inert on crates.io: also needs `--cfg alice_font_bridge` and a local `alice-font`. |

## Bindings

| Target | Where | Notes |
|--------|-------|-------|
| C / C++ | [`include/alice_sdf.h`](include/alice_sdf.h) | `--features ffi` |
| C# / Unity | [`bindings/AliceSdf.cs`](bindings/AliceSdf.cs), [`unity-sdf-universe/`](unity-sdf-universe/README.md) | P/Invoke over the C ABI |
| Unreal Engine 5 / 6 | [`unreal-plugin/`](unreal-plugin/README.md) | `--features unreal` |
| VRChat | [`vrchat-package/`](vrchat-package/README.md) | a VRChat package: SDF surfaces players can walk on and collide with |
| Godot 4 | [`docs/GODOT_GUIDE.md`](docs/GODOT_GUIDE.md) | `--features godot` |
| Python | [`python/`](python/), [`docs/PYTHON_GUIDE.md`](docs/PYTHON_GUIDE.md) | `--features python`; NumPy batch evaluation and mesh export |
| WebAssembly / Three.js | [`docs/WASM_GUIDE.md`](docs/WASM_GUIDE.md), [`npm/`](npm/README.md) | `--features wasm`; the npm package is built from `npm/` (not on the npm registry) |
| iOS / Android | [`mobile/`](mobile/README.md) | XCFramework and Kotlin bindings over the C ABI |
| Bevy, Blender, Houdini, Maya, Nuke, Cinema 4D, OpenXR, visionOS | [`bindings/`](bindings/README.md), [`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md) | reference integrations |

The surfaces the crates declare (`[package.metadata.alice] surfaces` in each `Cargo.toml`):

<!-- surfaces -->
| Surface | Crate | Built in CI |
|---------|-------|-------------|
| rust | `alice-sdf` and the binding / example crates | every job |
| c | `alice-sdf` (`cdylib`, `--features ffi`, `include/alice_sdf.h`) | yes |
| browser | `alice-sdf` (`--features wasm`), `examples/wasm-demo` | yes |
| wasi | `alice-sdf` (`wasm32-wasip1`) | yes |
| python | `alice-sdf` (`--features python`) | yes |
| unity | `alice-sdf` through the c surface (`bindings/AliceSdf.cs`) | the c surface |
| unreal | `alice-sdf` through the c surface (`unreal-plugin/`) | the c surface |
<!-- /surfaces -->

CI checks the C ABI against its consumers: `scripts/abi_decl_check.py` and
`scripts/unreal-abi-check.sh` compare every exported function with the C
header, the C# bindings and the Unreal Engine plugin.

The Text-to-3D server and the ALICE-View viewer are applications built on the
crate; see [`docs/TEXT_TO_3D.md`](docs/TEXT_TO_3D.md).

## Performance

Benchmarks are in [`benches/`](benches/) (criterion):

```sh
cargo bench --bench sdf_eval
cargo bench --bench gpu_vs_cpu --features gpu
```

No numbers are listed here. The figures in older documents were measured
before the evaluators were made bit-exact (which removed fused multiply-adds)
and have not been measured again since. Run the benchmarks on your target
before quoting a number.

## Minimum supported Rust version

Minimum supported Rust version: **1.88** (the `rust-version` in `Cargo.toml`). <!-- readme-sync: msrv -->

A CI job checks the library with exactly this version for the default features
and the docs.rs feature set. Raising the MSRV is a minor-version change, never
a patch.

## Building and testing

```sh
cargo build --release
cargo test
cargo test --features jit --test test_det_parity
cargo test --features "gpu,glsl,gpu-mesh,texture-fit"
```

`scripts/preflight.sh` reproduces the CI checks locally (`--quick` skips the
integration and oracle tests).

## Related crates

| Crate | Role |
|-------|------|
| [alice-det-math](https://github.com/ext-sakamoro/ALICE-DetMath) | the deterministic transcendental functions this crate and ALICE-Physics both use |
| [ALICE-LOL](https://github.com/ext-sakamoro/ALICE-LOL) | a language that parses to the same `SdfNode` tree, with a law verifier (see [Getting started](docs/GETTING_STARTED.md#two-front-ends-this-crates-api-or-the-lol-language)) |
| [ALICE-Physics](https://github.com/ext-sakamoro/ALICE-Physics) | deterministic physics; with the `physics` feature it collides against the same field that is rendered |
| [ALICE-View](https://github.com/ext-sakamoro/ALICE-View) | a real-time viewer for `.asdf` files |

Keep a single version of `alice-det-math` in your dependency graph. Two
versions mean two implementations of the same function, and determinism is
lost. Check with `cargo tree -i alice-det-math`. This release uses
`alice-det-math` 0.5; the `physics` feature needs `alice-physics` 4, which
uses the same 0.5 (the 2.x releases use 0.4). The dependency is pinned to a git
commit of ALICE-Physics with the version requirement `4`.

Release history is in [`CHANGELOG.md`](CHANGELOG.md).

<!-- law-integration:begin law=616619eb636d900e1efd548eebfa0dbc0ee13c3f -->
## ALICE-Law integration

Generated by ALICE-Law `scripts/gen-law-readme-block.py` from ALICE-Law `616619eb636d` and this repository's `alice-law-conformance.toml`; do not edit it by hand.

| | |
|---|---|
| Release train | alice-sdf 7.0.0 (main a8f4ccd0dd2c), law dependency: yes |
| Arithmetic | alice-det-math 0.6.1 from its main branch, arithmetic identifier `6fc214e924c53557f33775df51f1f8dfe2f246d67a9e493d6fb5837d999022f2`; this crate requires `alice-det-math = "0.6"` |
| End to end check | covered (`alice-sdf` 7, from its main branch), values digest `d1a37d5f3bf2590657f8507277f1661ea9f7ea27bb0b492e7952add280f2a414`, the same on aarch64 and x86_64 |

### Conformance (G1-G14)

| gate | status | note |
|---|---|---|
| G1 no-libm-direct | pass | every feature is linted with -D warnings: the python, godot and wasm modules had lint debt that no run compiled (use_self, missing_const_for_fn, missing docs, … |
| G2 ieee-max-min | pass | 96 vector and wasm sites moved to the Law helpers (92 under the Linux feature set, 4 f32 sites in src/wasm.rs). Site classes: (a) bounds built from points … |
| G3 no-outer-fneg-of-fma | pass | pass: the library writes no fused multiply-add anywhere (Rust calls held by clippy, each form with a canary; shader text by the literal scan and the … |
| G4 debug-release-arch-goldens | pass |  |
| G5 release-profile-test-leg | pass |  |
| G6 semantics-id | pass | the identifier does not depend on the enabled features: the physics bridge's values cross into alice-physics, which is G7's boundary, not a pin of this crate. … |
| G7 handshake-carries-id | pass | pass: every enumerated entry is a handshake or a reasoned local, none pending (the counts are in the header of scripts/api_boundary.toml; a pending entry with … |
| G8 persisted-semantics-id | known unmet | Meaning identifiers (A to B by ruling: one id per stored form in the slot it has, no second slot, since the binary STL header and the DDS reserved dwords have … |
| G9 persisted-meaning-change-is-major | known unmet | there is no G8 identifier (see G8), so there is no identifier history to audit; the re-exported in-process SEMANTICS_ID (`src/lib.rs#pub use … |
| G10 no-run-varying-artifacts | pass | the Law path's cache is ExactEvalCache. cache_bridge::SdfEvalCache (feature sdf-cache, not default) stays outside the Law guarantee and says so in its … |
| G11 gate-self-tests | pass | pass: (a) and (b) hold for every pass gate and are checked by machine (conformance/g11.toml, scripts/g11_table.sh: 0 findings), and (c) every shared file … |
| G12 public-repo-text-rules | pass | the CI job fetches ALICE-Law's own scripts/public_text_check.py at the revision named in .github/public-text-pin and refuses it unless its SHA-256 is the one … |
| G13 no-unspecified-order | pass | the hash collections are used only through the wrappers, whose aggregates do not depend on the order (integer counts and sums, Ord maxima, key-ordered … |
| G14 float-environment-invariants | pass | the Cargo.toml comment that suggests target-cpu=native to users is a comment, which the guard blanks; nothing sets it |
| G15 surface-claims | pass | examples/wasm-demo has its own browser exports; the checker credits it by the same repository-wide run step (tests/wasm_node runs the root crate's module, not … |

### Features and the guarantee

| feature | guarantee | note |
|---|---|---|
| `aaa` | not declared |  |
| `all-shaders` | not declared |  |
| `asdf` | not declared |  |
| `asp` | not declared |  |
| `blinkscript` | not declared |  |
| `cli` | not declared |  |
| `codec` | not declared |  |
| `destruction` | not declared |  |
| `ffi` | not declared |  |
| `font` | not declared |  |
| `gi` | not declared |  |
| `glsl` | not declared |  |
| `godot` | not declared |  |
| `gpu` | not declared |  |
| `gpu-mesh` | not declared |  |
| `gpu-slot-guard` | not declared |  |
| `hlsl` | not declared |  |
| `image` | not declared |  |
| `jit` | not declared |  |
| `msl` | not declared |  |
| `openvdb` | not declared |  |
| `physics` | not declared |  |
| `python` | not declared |  |
| `rust` | not declared |  |
| `sdf-cache` | not declared |  |
| `svo` | not declared |  |
| `svo-gpu` | not declared |  |
| `terrain` | not declared |  |
| `test-hooks` | not declared |  |
| `texture-fit` | not declared |  |
| `triangle-cells` | not declared |  |
| `unity` | not declared |  |
| `unreal` | not declared |  |
| `volume` | not declared |  |
| `wasm` | not declared |  |
<!-- law-integration:end -->

## License

`LicenseRef-Proprietary`. The text is [LICENSE-Proprietary](LICENSE-Proprietary).

Enquiries: https://extoria.co.jp/
