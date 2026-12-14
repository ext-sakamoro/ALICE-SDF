# ALICE-SDF Oracle Status

_Generated from `tests/*.rs` (no timestamp: the file changes only when its content does)._

## Summary

| Category | Count |
|----------|-------|
| 🟢 Not ignored | 1674 |
| 🔴 Red by design | 9 |
| ⏱ Gated (runtime / diagnostic / manual) | 11 |
| ⚪ Pending (bare `#[ignore]`) | 0 |
| 🟠 Known defect in one arm (the test runs) | 2 |
| **Total** | **1694** |

`Not ignored` means only that the test carries no `#[ignore]`: this report does not run it.
CI's `cargo test` is what says whether it passes.

## 🔴 Red by design (9)

Oracles kept red on purpose: the implementation is not there yet, and a companion test pins
today's behaviour so CI coverage is not lost. The fix is in `src/`; the expected value is never loosened.

- `a_cap_narrower_than_a_cell_builds_without_error_leaves` (test_sheet_field_plane_curved.rs) — known defect: PLANE-BUILD-CURVED-CAP: a sphere cap of radius 0.2 in cells of 0.3 leaves 2 error leaves at D_MA…
- `a_countersunk_hole_reads_the_ball_inscribed_at_its_rings` (test_validity_air_proof.rs) — known defect: gap prover cannot close tilted walls
- `accepts_within_at_the_geometric_plane_on_the_strip` (test_sheet_field_kink.rs) — src gap: sheet-field-quantised-zero: the stored zero is up to half a quantisation level off the plane
- `the_call_sites_do_not_grow_with_the_lofts_and_stacks` (test_one_call_site.rs) — known defect: B1 lofts/stacks one-call-site pending (sdf b1 one call site)
- `the_compile_memory_does_not_grow_with_the_lofts` (test_gpu_compile_memory.rs) — known defect: B1 lofts/stacks one-call-site pending (sdf b1 one call site)
- `the_compiled_marcher_agrees_with_the_interpreter_near_a_scaled_surface` (test_trace_hit_scale.rs) — known defect: SDF-COMPILED-HIT-SCALE-001: the compiled, SIMD and JIT marchers hit on |d| < eps while the inter…
- `the_normal_is_steady_at_the_99th_percentile_on_a_torso_like_curve_loft` (test_loft_curve_oracle.rs) — known defect: LOFT-NORMAL-P99 — where L(s) jumps (the shrinking top), the band B(s) is narrow and the normal t…
- `the_pipeline_time_does_not_grow_with_the_lofts` (test_one_call_site.rs) — known defect: B1 lofts/stacks one-call-site pending (sdf b1 one call site)
- `torus_on_a_grid_plane_has_no_crossings` (test_dual_contouring_manifold.rs) — known defect: DC-TORUS-CROSS-001: torus(1.0, 0.5) at resolution 32 over ±1.6 has 1 crossing triangle pair in b…

## 🟠 Known defect in one arm (2)

Tests that run and assert, where one arm (a backend, a platform) tolerates a tracked defect
within a derived bound instead of asserting the exact result. The marker is a
`// KNOWN-DEFECT-ARM: known defect: <id>: …` comment in the test's body; the arm returns to the
exact assert by itself once the defect is gone (see the test's doc).

- `a_large_twist_keeps_the_plain_bits_on_the_gpu` (test_union_bound_oracle.rs) — known defect: g3-vulkan-nocontraction: a fusing wgpu driver (Vulkan, Metal through wgpu) is tolerated within c…
- `no_checked_read_leaves_its_proven_range_on_the_gpu` (test_shader_data_bounds.rs) — known defect: g3-vulkan-nocontraction: a fusing wgpu driver (Vulkan, Metal through wgpu) is tolerated within t…

## ⏱ Gated (11)

Correct tests that are too slow for every push, or that print a measurement table.
Run them with `python3 scripts/run_ignored.py` or `cargo test --release -- --ignored`.

- `const_and_variable_arrays_agree_on_a_loft` (test_glsl_array_form.rs) — runs on the macOS lane, where Metal compiles the shader at pipeline creation
- `gradient_norm_at_the_surface` (test_loft_oracle.rs) — measurement: |∇f| at the surface of the bent mm-scale loft (run with --ignored --nocapture)
- `march_steps_of_the_global_bound` (test_loft_oracle.rs) — measurement: march step counts of the global bound (run with --ignored --nocapture)
- `metal_default_fast_math_loses_the_sign_of_zero` (test_msl_metal_oracle.rs) — driver observation: Metal default fast math loses the sign of zero
- `records_on_curved_patches_full_sweep` (test_sheet_field_plane_curved.rs) — measurement: the full curved sweep, about 12 minutes in release (run with --ignored --nocapture)
- `the_alembic_library_reads_the_mesh_and_the_identifier_bit_for_bit` (test_alembic_oracle.rs) — needs the Alembic library programs of tests/oracle (the alembic-oracle CI job)
- `the_alembic_library_refuses_a_broken_header` (test_alembic_oracle.rs) — needs the Alembic library programs of tests/oracle (the alembic-oracle CI job)
- `the_smaller_wgsl_chunks_keep_a_large_height_map_as_close_to_the_cpu` (test_wgsl_chunk_ulp.rs) — runs on the macOS lane: llvmpipe cannot run the form before (a copy of the array per read)
- `the_smaller_wgsl_chunks_keep_the_gpu_as_close_to_the_cpu` (test_wgsl_chunk_ulp.rs) — runs on the macOS lane: llvmpipe cannot run the form before (a copy of the array per read)
- `this_crate_writes_what_the_alembic_library_writes_for_the_same_mesh` (test_alembic_oracle.rs) — needs the Alembic library programs of tests/oracle (the alembic-oracle CI job)
- `write_bincode1_fixtures` (test_bincode1_fixtures.rs) — writes tests/fixtures/bincode1; run only to capture

## 🟢 Not ignored (1674)

Per-file counts (the test names are in `tests/`):

| File | Tests |
|------|-------|
| `test_provenance.rs` | 52 |
| `test_coplanar_faces.rs` | 38 |
| `test_terrain_destruction_oracle.rs` | 28 |
| `test_gi_volume_oracle.rs` | 23 |
| `test_codec_bridge_oracle.rs` | 22 |
| `npr_shader_validate.rs` | 21 |
| `test_live_sdf_oracle.rs` | 21 |
| `test_lod_nanite_meshlet_oracle.rs` | 21 |
| `test_loft_curve_oracle.rs` | 21 |
| `test_smooth_ops_oracle.rs` | 21 |
| `test_tight_aabb_fold_oracle.rs` | 21 |
| `test_loft_oracle.rs` | 20 |
| `test_sheet_field_plane_march.rs` | 20 |
| `test_grid_warp_oracle.rs` | 18 |
| `test_shape_analysis_oracle.rs` | 18 |
| `test_validity_gap.rs` | 18 |
| `test_validity_verdict.rs` | 18 |
| `test_shader_text_provenance.rs` | 17 |
| `test_mesh_winding.rs` | 16 |
| `sdf_semantics_id.rs` | 15 |
| `test_compiled_bytecode_oracle.rs` | 15 |
| `test_io_round_trip.rs` | 15 |
| `test_repeat_cells_oracle.rs` | 15 |
| `test_compiled_evaluation.rs` | 14 |
| `test_degenerate_input_oracle.rs` | 14 |
| `test_gpu_law_parity.rs` | 14 |
| `test_validity_air_proof.rs` | 14 |
| `test_io_format_oracle.rs` | 13 |
| `test_texture_fit_oracle.rs` | 13 |
| `test_union_bound_oracle.rs` | 13 |
| `test_sheet_field_kink.rs` | 12 |
| `test_smooth_blend_oracle.rs` | 12 |
| `test_validity_oracle.rs` | 12 |
| `mesh_bvh_closest_triangle.rs` | 11 |
| `test_binding_oracle.rs` | 11 |
| `test_cache_correctness.rs` | 11 |
| `test_evaluator_opcode_parity.rs` | 11 |
| `test_hlsl_blinkscript_parity.rs` | 11 |
| `test_material_oracle.rs` | 11 |
| `test_mesh_collision_fit_oracle.rs` | 11 |
| `test_polygon_2d_general_oracle.rs` | 11 |
| `test_rendering_pipeline.rs` | 11 |
| `test_repeat_finite_copies.rs` | 11 |
| `test_sheet_field_dispatch.rs` | 11 |
| `test_tight_aabb_levelset_oracle.rs` | 11 |
| `test_domain_modifier_oracle.rs` | 10 |
| `test_metric_field_oracle.rs` | 10 |
| `test_rest_point.rs` | 10 |
| `test_svo_api_oracle.rs` | 10 |
| `test_bincode1_fixtures.rs` | 9 |
| `test_mc_shared_vertex_oracle.rs` | 9 |
| `test_mesh_fidelity.rs` | 9 |
| `test_mesh_query_oracle.rs` | 9 |
| `test_new_transforms.rs` | 9 |
| `test_physics_bridge_determinism.rs` | 9 |
| `test_relaxed_tracing.rs` | 9 |
| `test_sheet_field_oracle.rs` | 9 |
| `test_sheet_field_stream.rs` | 9 |
| `test_validity_mesh_thickness.rs` | 9 |
| `meshopt_reference_vectors.rs` | 8 |
| `sdf2d_filled_outline_oracle.rs` | 8 |
| `test_batch_operations.rs` | 8 |
| `test_bell_pull_oracle.rs` | 8 |
| `test_destruction_api_oracle.rs` | 8 |
| `test_dual_contouring_manifold.rs` | 8 |
| `test_g8_tree_text.rs` | 8 |
| `test_glsl_cpu_shim.rs` | 8 |
| `test_glsl_export_oracle.rs` | 8 |
| `test_gpu_eval_api_oracle.rs` | 8 |
| `test_mesh_reorder_oracle.rs` | 8 |
| `test_node_backend_matrix.rs` | 8 |
| `test_npr_analytic.rs` | 8 |
| `test_point_transform_oracle.rs` | 8 |
| `test_shader_data_bounds.rs` | 8 |
| `test_sheet_field_plane_rim.rs` | 8 |
| `test_tight_aabb_elongate_oracle.rs` | 8 |
| `test_validity_distance_bound.rs` | 8 |
| `test_volume_api_oracle.rs` | 8 |
| `deep_tree_drop.rs` | 7 |
| `test_animation_oracle.rs` | 7 |
| `test_field_fidelity_oracle.rs` | 7 |
| `test_g8_meaning_id.rs` | 7 |
| `test_g8_mesh_import.rs` | 7 |
| `test_gpu_lifecycle_oracle.rs` | 7 |
| `test_grid_warp_from_triangles.rs` | 7 |
| `test_interval_gradient.rs` | 7 |
| `test_node_data_pipelines.rs` | 7 |
| `test_npr_bytecode_oracle.rs` | 7 |
| `test_primitive_closed_form_oracle.rs` | 7 |
| `test_raycast_oracle.rs` | 7 |
| `test_sdf2d_oracle.rs` | 7 |
| `test_shader_no_fused_multiply_add.rs` | 7 |
| `test_shader_precise_temporaries.rs` | 7 |
| `test_sheet_field_plane_band.rs` | 7 |
| `test_sim_bridge_oracle.rs` | 7 |
| `test_smooth_stack_load.rs` | 7 |
| `test_terrain_api_oracle.rs` | 7 |
| `test_validity_through_cut.rs` | 7 |
| `test_autodiff_oracle.rs` | 6 |
| `test_diff_oracle.rs` | 6 |
| `test_gpu_workgroup_size.rs` | 6 |
| `test_hlsl_export_oracle.rs` | 6 |
| `test_jit_dynamic_oracle.rs` | 6 |
| `test_live_sdf_closed_loop.rs` | 6 |
| `test_loft_load.rs` | 6 |
| `test_mesh_cache_model_oracle.rs` | 6 |
| `test_mesh_codec_oracle.rs` | 6 |
| `test_mesh_fit_hull_oracle.rs` | 6 |
| `test_mesh_orientation.rs` | 6 |
| `test_mesh_overdraw_oracle.rs` | 6 |
| `test_mesh_sign_topology.rs` | 6 |
| `test_round_tie_parity.rs` | 6 |
| `test_section_simplicity.rs` | 6 |
| `test_stairs_contract.rs` | 6 |
| `test_trace_hit_scale.rs` | 6 |
| `sdf_node_children.rs` | 5 |
| `test_asp_bridge_oracle.rs` | 5 |
| `test_collision_oracle.rs` | 5 |
| `test_g8_example_text.rs` | 5 |
| `test_mesh_extract_uv_oracle.rs` | 5 |
| `test_mesh_quantization_oracle.rs` | 5 |
| `test_meshopt_filter_oracle.rs` | 5 |
| `test_npr_primitives_oracle.rs` | 5 |
| `test_projective_unfused_oracle.rs` | 5 |
| `test_rust_transpiler_oracle.rs` | 5 |
| `test_sheet_field_band.rs` | 5 |
| `test_sheet_field_coarse_attr.rs` | 5 |
| `test_sheet_field_kink_reader.rs` | 5 |
| `test_sheet_field_nearest.rs` | 5 |
| `test_sheet_field_plane_corner.rs` | 5 |
| `test_sheet_field_resume.rs` | 5 |
| `test_sheet_field_work_budget.rs` | 5 |
| `test_step_export_oracle.rs` | 5 |
| `test_unordered_no_iteration.rs` | 5 |
| `transpile_deep_nest.rs` | 5 |
| `mesh_bvh_sliver.rs` | 4 |
| `sdf2d_wgsl_oracle.rs` | 4 |
| `test_bake_mass_oracle.rs` | 4 |
| `test_constraint_oracle.rs` | 4 |
| `test_det_golden.rs` | 4 |
| `test_dual_contouring_invariants.rs` | 4 |
| `test_eval_grid_oracle.rs` | 4 |
| `test_exact_eval_cache.rs` | 4 |
| `test_gi_api_oracle.rs` | 4 |
| `test_heightmap_tie_continuity.rs` | 4 |
| `test_hlsl_dxc_compile.rs` | 4 |
| `test_law_minmax_ties.rs` | 4 |
| `test_loft_bend_refusal.rs` | 4 |
| `test_material_under_maps.rs` | 4 |
| `test_mesh_cloud_hermite_oracle.rs` | 4 |
| `test_metal_library_from_source_only.rs` | 4 |
| `test_msl_metal_oracle.rs` | 4 |
| `test_neural_mlp_closed_form.rs` | 4 |
| `test_new_modifiers.rs` | 4 |
| `test_sdf_eval_cache_oracle.rs` | 4 |
| `test_section_stack_shader_oracle.rs` | 4 |
| `test_sheet_field_decided.rs` | 4 |
| `test_sheet_field_gpu_parity.rs` | 4 |
| `test_sheet_field_plane_file_second_reader.rs` | 4 |
| `test_sheet_field_plane_lol.rs` | 4 |
| `test_sheet_field_plane_parity.rs` | 4 |
| `test_sheet_field_rim.rs` | 4 |
| `test_sheet_field_window_end.rs` | 4 |
| `test_smooth_stack_shader.rs` | 4 |
| `test_soa_oracle.rs` | 4 |
| `test_soft_shadow_glsl_parity.rs` | 4 |
| `test_svo_query_oracle.rs` | 4 |
| `npr_bytecode_wgsl_validate.rs` | 3 |
| `test_bake_stored_forms.rs` | 3 |
| `test_bvh_box_build.rs` | 3 |
| `test_compile_stack_budget.rs` | 3 |
| `test_csg_multi_oracle.rs` | 3 |
| `test_det_near_zero_probe.rs` | 3 |
| `test_glsl_array_form.rs` | 3 |
| `test_glsl_glslang_precise.rs` | 3 |
| `test_gpu_compile_memory.rs` | 3 |
| `test_gpu_noise_parity.rs` | 3 |
| `test_gpu_submit_limit.rs` | 3 |
| `test_hex_prism_apothem.rs` | 3 |
| `test_jit_sincos_det.rs` | 3 |
| `test_law_nan_operands.rs` | 3 |
| `test_law_scalar_minmax_ties.rs` | 3 |
| `test_llm_schema_oracle.rs` | 3 |
| `test_minmax_signed_zero_probe.rs` | 3 |
| `test_module_array_chunks.rs` | 3 |
| `test_neural_oracle.rs` | 3 |
| `test_one_call_site.rs` | 3 |
| `test_optimize_stats_oracle.rs` | 3 |
| `test_shader_minimal_trees.rs` | 3 |
| `test_sheet_field_attr_normal.rs` | 3 |
| `test_sheet_field_bvh_oracle.rs` | 3 |
| `test_sheet_field_live_bound.rs` | 3 |
| `test_sheet_field_plane_certificate.rs` | 3 |
| `test_validity_small_features.rs` | 3 |
| `float_environment.rs` | 2 |
| `noise_shader_validate.rs` | 2 |
| `test_aabb_unified_oracle.rs` | 2 |
| `test_det_math_clamp_generation.rs` | 2 |
| `test_det_near_zero_parity.rs` | 2 |
| `test_eval_stack_budget.rs` | 2 |
| `test_gpu_dynamic_shape.rs` | 2 |
| `test_instanced_wgsl_gpu_parity.rs` | 2 |
| `test_interval_predicate_oracle.rs` | 2 |
| `test_interval_soundness.rs` | 2 |
| `test_live_sdf_gpu_parity.rs` | 2 |
| `test_node_data_gpu_parity.rs` | 2 |
| `test_npr_bytecode_gpu_parity.rs` | 2 |
| `test_plane_cell_no_stored_state.rs` | 2 |
| `test_shader_integer_wraps.rs` | 2 |
| `test_shader_read_ranges.rs` | 2 |
| `test_sheet_field_far_plane.rs` | 2 |
| `test_sheet_field_graze_budget.rs` | 2 |
| `test_sheet_field_march_steps.rs` | 2 |
| `test_sheet_field_masked_bound.rs` | 2 |
| `test_sheet_field_plane_file.rs` | 2 |
| `test_sheet_field_quantise_zero.rs` | 2 |
| `test_smooth_blend_decode.rs` | 2 |
| `test_stored_variant_index.rs` | 2 |
| `test_tight_aabb_cover_oracle.rs` | 2 |
| `test_transpiler_naga_validate.rs` | 2 |
| `test_unmangled_exports.rs` | 2 |
| `test_wgsl_array_constructor_limit.rs` | 2 |
| `test_wgsl_loop_bounds.rs` | 2 |
| `transpile_deep_tree.rs` | 2 |
| `mesh_sign_sliver.rs` | 1 |
| `test_asdf_roundtrip_parity.rs` | 1 |
| `test_compile_bytecode_golden.rs` | 1 |
| `test_det_parity.rs` | 1 |
| `test_gpu_fallback_adapter.rs` | 1 |
| `test_gpu_fma_contraction.rs` | 1 |
| `test_gpu_guard_on_device.rs` | 1 |
| `test_gpu_readback_volume.rs` | 1 |
| `test_gpu_wait_limit.rs` | 1 |
| `test_lipschitz_golden.rs` | 1 |
| `test_loft_lift_bits.rs` | 1 |
| `test_loft_shader_cpu_agreement.rs` | 1 |
| `test_metadata_order.rs` | 1 |
| `test_sheet_field_admission.rs` | 1 |
| `test_sheet_field_dispatch_abandon.rs` | 1 |
| `test_sheet_field_gpu_readback.rs` | 1 |
| `test_sheet_field_graze.rs` | 1 |
| `test_sheet_field_masked_floor.rs` | 1 |
| `test_sheet_field_plane_curved.rs` | 1 |
| `test_sheet_field_plane_golden.rs` | 1 |
| `test_sheet_field_shallow_approach.rs` | 1 |
| `test_sheet_field_speed_source.rs` | 1 |
| `test_sheet_field_window_end_work.rs` | 1 |
| `test_texture_shader_gpu_parity.rs` | 1 |

---

## Closing an oracle

When an oracle goes green:
1. Remove `#[ignore]` from the test (and the companion test that pins the old behaviour, if the reason says so)
2. Implement the corresponding functionality in `src/`
3. Run `cargo test <test_name>` to verify
