# Wiring debt

Public items that no production code of this crate calls yet, each marked `// ALLOW-UNWIRED: wiring debt <key>, ...`
in the source. A key lists what is not wired and the condition that resolves it; the marker and its row go away
together. A key whose only caller outside the tests is an example keeps its row, without a marker, until its condition is
met.

| Key | Not wired | Resolved when |
|---|---|---|
| `kink-point-evaluator` | `sheet_field::kink::KinkSheet::from_geom`, `KinkSheet::eval_all` and `KinkSheet::eval_attributes`: the exact point evaluator (`s`, `d_b`, unsigned distance, and the UV and author normal of the closest point) a sheet builder uses for its node values, the same code the march runs in a flagged cell. Checked by hand values in `src/sheet_field/kink_build.rs::derived_normals_by_hand_and_the_point_evaluator`. | A builder in this crate writes node values from a sheet's mesh through it. |
| `plane-record-march-cost` | `sheet_field::plane_march::take_record_march_cost` and its parts (`RecordMarchCost`, `take_empty_face_refusals`, `take_reach_zero_refusals`, `take_bracket_accepts`, `take_root_work`): the record march's cost report (refusals at empty-box faces, refusals of a bracket inside one leaf of one sign, accepted bisections per path, cell walks and exact samples). Printed per scene by `tests/test_sheet_field_plane_lol.rs::empty_box_face_refusals_are_counted_per_scene`. No marker: `examples/plane_march_check.rs` calls it, and nothing runs that example on a part yet. | A production run marches a sheet with plane records attached (`attach_planes` is reached from a production path: the record rebuild and gates of the parts, step 1d) and prints this report with its results. |
| `plane-record-attach` | `sheet_field::plane_march::attach_planes` (and through it `PlaneSheet::from_file_sheet`): attaching an ASPL file's plane records to a field's sheets (refusing a foreign, short or mixed file, all or none). Checked by `tests/test_sheet_field_plane_march.rs::attach_refuses_mixed_foreign_and_short_files` and `attach_refused_on_the_second_sheet_leaves_the_first_unchanged`. No marker: `examples/plane_march_check.rs` calls it, and nothing runs that example on a part yet. | Step 1d: the record rebuild and gates of the parts load each part's ASPL through `attach_planes` before marching. |
