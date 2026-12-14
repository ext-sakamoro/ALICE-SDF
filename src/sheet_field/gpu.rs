//! GPU evaluator and marcher for [`SheetField`] (WGSL compute), the same arithmetic and the same BVH walks as
//! the CPU reference.
//!
//! Data: storage buffers for the sheets (box, coarsest cell, level range), the levels (origin, cell, bricks per
//! axis, offsets of its brick index and of each channel's rows / bytes / scale-offset pairs), one `u32` table
//! holding the dense brick indices, the channel rows and the flattened sheet-box BVH (nodes, leaf entries,
//! parent links; see [`crate::mesh::gpu_bvh`]) at bases passed in the uniforms (a device may bind only 8
//! storage buffers to a stage), the channel bytes packed four to a `u32` (WGSL has no byte storage) and the
//! scale-offset pairs. One invocation per point (evaluation) or per ray (march).
//!
//! The union is the BVH walk of [`SheetField::eval`]; the march keeps, per ray, the previous signed value of
//! each sheet whose box holds the current point (found by the BVH walk of [`SheetField::sheets_containing`])
//! in a list compiled per field: [`max_live_for`] of [`live_bound`] entries, at least [`MAX_LIVE_SHEETS`].
//! The bound: a point held by the boxes of a set S of sheets lies in every box of S, so every box of S meets
//! every other box of S (inclusive intersection of the same `f32` boxes the shader tests), and |S| is at most
//! the count of boxes meeting any one of them, itself included; [`live_bound`] is the largest such count over
//! the sheets. The list length is not in the arithmetic, so a field whose bound is at most 64 compiles the same
//! program as the earlier fixed 64 list and gives the same results. A ray that would still need more (it
//! cannot, by the bound) reports [`GpuError`] for the batch (never a guessed answer); a bound over
//! [`MAX_LIVE_CAP`] is refused at upload.

use crate::compiled::real::LawMinMax;
use glam::Vec3;
use wgpu::util::DeviceExt;

use super::{Hit, MarchResult, SheetField, ValidRule};
use crate::compiled::GpuError;
use crate::gpu_context::{GpuContext, Held};

/// The smallest per-ray list of live sheets the march compiles (fields whose [`live_bound`] is at most this).
pub const MAX_LIVE_SHEETS: u32 = 64;
/// The largest per-ray list the march compiles; a field whose [`live_bound`] is over it is refused.
pub const MAX_LIVE_CAP: u32 = 1024;

/// The most levels one sheet may have on the GPU (every loop over a sheet's levels is bounded by it); a field with
/// more is refused at upload.
pub const MAX_SHEET_LEVELS: u32 = 16;
/// The most triangles one kink cell may refer to on the GPU; a field with more is refused at upload.
pub const MAX_KINK_CELL_TRIS: u32 = 256;
/// The most segments one kink cell may refer to on the GPU; a field with more is refused at upload.
pub const MAX_KINK_CELL_SEGS: u32 = 256;
/// The most sheets one uploaded field may have (it bounds the BVH walks: at most 3 visits a node, 2n - 1 nodes).
pub const MAX_FIELD_SHEETS: u32 = 1 << 16;
/// The most steps one march may take (`steps` of [`GpuSheetField::march_batch`]); [`super::decided_steps`] reaches it
/// at a `tmax` of about 10.4 m.
pub const MAX_MARCH_STEPS: u32 = 1 << 20;
/// The most visits of one BVH walk: 3 a node over the most nodes a field may have.
const MAX_BVH_VISITS: u32 = 3 * (2 * MAX_FIELD_SHEETS - 1) + 1;

/// The march kernel's label (listed with its ceiling in the GPU lifecycle census).
pub const MARCH_KERNEL: &str = "sheet field march";

/// The stated maxima of the host values the march's loops are bounded by.
///
/// Each is checked on the host before a dispatch: `steps` by [`GpuSheetField::march_batch`], the budget by
/// [`GpuSheetField::set_work_budget`] (at most [`MARCH_WORK_BUDGET_CAP`]), the visits by the upload's sheet count.
#[must_use]
pub(crate) fn march_maxima() -> crate::gpu_loop_bound::HostMaxima {
    crate::gpu_loop_bound::HostMaxima::from([
        ("U.steps".to_string(), u64::from(MAX_MARCH_STEPS)),
        ("U.bn_visits".to_string(), u64::from(MAX_BVH_VISITS)),
        (
            "U.work_budget".to_string(),
            u64::from(MARCH_WORK_BUDGET_CAP),
        ),
    ])
}

/// The most loop entries between two ticks of the march's work counter (loops one loop body enters directly, calls
/// expanded): stated here, checked against the shader by the counted-loop check.
pub const MARCH_UNIT_LOOPS: u64 = 16;
/// The most loop instances in the march's expanded call tree (each entered at most once after the budget is spent):
/// stated here, checked against the shader by the counted-loop check.
pub const MARCH_LOOP_INSTANCES: u64 = 512;

/// The march kernel's ceiling: every loop iteration ticks the work counter.
///
/// One invocation runs at most `(MARCH_WORK_BUDGET_CAP + MARCH_LOOP_INSTANCES + 1) x (MARCH_UNIT_LOOPS + 1)` loop
/// iterations (the cap is the largest budget the host ever sets, [`MARCH_WORK_BUDGET_CAP`]).
#[must_use]
pub const fn march_ceiling() -> crate::gpu_loop_bound::KernelCeiling {
    crate::gpu_loop_bound::KernelCeiling {
        max_trip_product: (MARCH_WORK_BUDGET_CAP as u64 + MARCH_LOOP_INSTANCES + 1) * (MARCH_UNIT_LOOPS + 1),
        reason: "the sheet march: every loop iteration ticks the per-ray work counter, bounded by the host's budget, at most MARCH_WORK_BUDGET_CAP",
        counter: crate::gpu_loop_bound::WorkCounter {
            tick: "tick",
            budget: "U.work_budget",
        },
    }
}

/// The most sheet boxes that can hold one point of `field`.
///
/// Over the sheets, the count of boxes meeting that sheet's box (inclusive, itself included). See the module docs for why no point is in more boxes.
#[must_use]
pub fn live_bound(field: &SheetField) -> u32 {
    let s = &field.sheets;
    let mut order: Vec<usize> = (0..s.len()).collect();
    order.sort_by(|&a, &b| s[a].lo.x.total_cmp(&s[b].lo.x));
    let mut count = vec![1u32; s.len()];
    // sweep in x: a pair can meet only if their x ranges overlap
    for (i, &a) in order.iter().enumerate() {
        for &b in &order[i + 1..] {
            if s[b].lo.x > s[a].hi.x {
                break;
            }
            if s[a].lo.cmple(s[b].hi).all() && s[b].lo.cmple(s[a].hi).all() {
                count[a] += 1;
                count[b] += 1;
            }
        }
    }
    count.into_iter().max().unwrap_or(0)
}

/// The list size compiled for a bound.
///
/// [`MAX_LIVE_SHEETS`] up to it, then the next power of two up to [`MAX_LIVE_CAP`] (at most 5 programs per process: 64, 128, 256, 512, 1024). Refuses a bound over the cap.
pub fn max_live_for(bound: u32) -> Result<u32, GpuError> {
    if bound > MAX_LIVE_CAP {
        return Err(GpuError::InvalidFormat(format!(
            "sheet field: {bound} sheet boxes can hold one point, over the march's cap {MAX_LIVE_CAP}"
        )));
    }
    Ok(bound.max(MAX_LIVE_SHEETS).next_power_of_two())
}

/// The march program's text for a list of `max_live` live sheets, with a step margin.
///
/// Every step is taken from the union value less `margin` ([`super::kink::KINK_STEP_MARGIN`] for a field with kink
/// cells, 0 otherwise; the CPU `SheetField::step_margin`).
#[must_use]
pub(crate) fn march_shader_margin(max_live: u32, margin: f32) -> String {
    SHADER
        .replace("__STEP_MARGIN__", &format!("{margin:?}"))
        .replace("__MAX_LIVE__", &max_live.to_string())
        .replace("__MIN_STEP__", &format!("{:?}", super::MIN_STEP))
        .replace("__MASKED_FLOOR__", &format!("{:?}", super::MASKED_FLOOR))
        .replace(
            "__MASKED_FLOOR_PER_H__",
            &format!("{:?}", super::MASKED_FLOOR_PER_H),
        )
        .replace(
            "__CELL_WALK_CAP__",
            &format!("{}u", super::cellroot::CELL_WALK_CAP),
        )
        .replace("__MAX_LEVELS__", &MAX_SHEET_LEVELS.to_string())
        .replace("__MAX_KINK_TRIS__", &MAX_KINK_CELL_TRIS.to_string())
        .replace("__MAX_KINK_SEGS__", &MAX_KINK_CELL_SEGS.to_string())
        .replace("__BVH_LEAF__", &super::SHEET_BVH_LEAF.to_string())
}

/// The live-sheet lists of the march program ([`march_shader_scratch`]): name, its region in a ray's scratch slice,
/// and whether its words are `f32` (stored as their bits). `live_sheets`'s own list `LL` and the march's `lv` share
/// region 0: `live_sheets` builds and sorts its list where the march reads it.
#[cfg(test)]
const SCRATCH_LISTS: [(&str, u32, bool); 10] = [
    ("LL", 0, false),
    ("lv", 0, false),
    ("prev_k", 1, false),
    ("prev_g", 2, true),
    ("prev_s", 3, true),
    ("prev_l", 4, true),
    ("cur_k", 5, false),
    ("cur_g", 6, true),
    ("cur_s", 7, true),
    ("cur_l", 8, true),
];

/// Regions of a ray's scratch slice, each `max_live` words.
const SCRATCH_REGIONS: u32 = 9;

/// Words after the last ray's scratch slice that hold [`SCRATCH_GUARD`]; a dispatch that changed any of them wrote
/// outside its slices and its output is refused.
const SCRATCH_GUARD_WORDS: usize = 4;

/// The value of every scratch guard word.
const SCRATCH_GUARD: u32 = 0x5A5A_A5A5;

/// The scratch binding's declaration, present only in the scratch form of the march program.
const SCRATCH_DECL: &str = "@group(0) @binding(8) var<storage, read_write> SCR: array<u32>;";

/// Diagnostics (not for main): the dispatch index of this process, printed with each phase marker
static DIAG_DISPATCH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Diagnostics (not for main): with ALICE_SDF_DIAG_PHASE set, one flushed stderr line per phase of building and
/// running the march (module, pipeline, submit, error scope, poll), so a crash names the phase it happened in
fn diag_phase(what: &str) {
    #[allow(
        clippy::disallowed_methods,
        reason = "wip diagnostic: reads the environment"
    )]
    if std::env::var_os("ALICE_SDF_DIAG_PHASE").is_some() {
        use std::io::Write;
        eprintln!("PHASE {what}");
        let _ = std::io::stderr().flush();
    }
}

/// The scratch form of a march program `local` (the text of [`march_shader_margin`], after any edit): the ten
/// function-local live-sheet lists of `live_sheets` and `march_main` become nine regions of one per-ray slice of a
/// storage binding (`SCR`, binding 8), so the program declares no local array of `max_live` entries.
///
/// The law is unchanged, by these properties (each checked by a test of this module):
/// - every read of a list is at an index below the count already written in the same invocation (`n` in
///   `live_sheets`, `n0`/`n_prev`/`n_cur`/`nl` in `march_main`), so the slice's initial content is never read; the
///   local form's zero initialisation is therefore not needed (a sentinel-filled slice gives the same output words);
/// - every index is below `max_live` (each list write is behind a count checked against `MAX_LIVE`), and the address
///   is still clamped to the region (`min(j, MAX_LIVE - 1)`, one of WGSL's out-of-bounds behaviours for a local
///   array) so no index can reach another region or another ray's slice; guard words after the last slice are
///   checked after every dispatch;
/// - a ray's slice starts at its dispatch index times the slice size (`gid.x`, unique in the dispatch), set after
///   the padding invocations returned, and one invocation's own storage writes and reads are in program order;
/// - `f32` words are stored with `bitcast<u32>` and read with `bitcast<f32>`, so every bit is kept.
///
/// `live_sheets` builds and sorts its list in the `lv` region itself (the local form builds it in `LL` and copies the
/// whole list through the pointer at its end). The two differ only when `live_sheets` returns before that copy: an
/// overflow (`MAX_LIVE + 1`) or an unfinished walk (0, with `walk_unfinished` set), after which the march reads no
/// list entry (it breaks on both), and a point outside the root box (0, nothing written). Each rewrite is counted against the local text; a text whose
/// lists are not where this expects them is an error naming what was not found.
#[cfg(test)]
pub(crate) fn march_shader_scratch(local: &str, max_live: u32) -> Result<String, String> {
    let mut s = local.to_string();
    let once = |s: &mut String, from: &str, to: &str| -> Result<(), String> {
        let n = s.matches(from).count();
        if n != 1 {
            return Err(format!(
                "scratch form: `{from}` found {n} times, expected once"
            ));
        }
        *s = s.replacen(from, to, 1);
        Ok(())
    };
    // the declarations of the ten local lists
    for (name, _, f) in SCRATCH_LISTS {
        let ty = if f { "f32" } else { "u32" };
        once(&mut s, &format!("var {name}: array<{ty}, {max_live}>;"), "")?;
    }
    once(
        &mut s,
        &format!(
            "fn live_sheets(p: vec3<f32>, L: ptr<function, array<u32, {max_live}>>) -> u32 {{"
        ),
        "fn live_sheets(p: vec3<f32>) -> u32 {",
    )?;
    once(&mut s, "    *L = LL;\n", "")?;
    let calls = s.matches(", &lv)").count();
    if calls != 2 {
        return Err(format!(
            "scratch form: {calls} calls of live_sheets(.., &lv), expected 2"
        ));
    }
    s = s.replace(", &lv)", ")");
    once(
        &mut s,
        "fn march_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n    let i = gid.x;\n    if (i >= U.count) { return; }\n",
        "fn march_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n    let i = gid.x;\n    if (i >= U.count) { return; }\n    scr_base = i * (SCR_REGIONS * MAX_LIVE);\n",
    )?;
    // the list accesses, inside live_sheets .. the end of march_main only
    let start = s
        .find("fn live_sheets(")
        .ok_or("scratch form: live_sheets not found")?;
    let head = s
        .find("fn march_main(")
        .ok_or("scratch form: march_main not found")?;
    let end = head
        + matching_brace_end(&s[head..]).ok_or("scratch form: march_main has no closing brace")?;
    let (pre, rest) = s.split_at(start);
    let (body, post) = rest.split_at(end - start);
    let mut body = body.to_string();
    let mut total = 0usize;
    for (name, _, _) in SCRATCH_LISTS {
        let before = count_indexed(&body, name);
        if before == 0 {
            return Err(format!("scratch form: list {name} is never indexed"));
        }
        let (b, sets) = rewrite_indexed(&body, name, true);
        let (b, gets) = rewrite_indexed(&b, name, false);
        if sets + gets != before || count_indexed(&b, name) != 0 {
            return Err(format!(
                "scratch form: list {name}: {before} indexed uses, {sets} writes + {gets} reads rewritten"
            ));
        }
        total += before;
        body = b;
    }
    let mut decl = format!(
        "{SCRATCH_DECL}\nconst SCR_REGIONS: u32 = {SCRATCH_REGIONS}u;\nvar<private> scr_base: u32;\n\
         fn scr_at(r: u32, j: u32) -> u32 {{ return scr_base + r * MAX_LIVE + min(j, MAX_LIVE - 1u); }}\n"
    );
    for (name, r, f) in SCRATCH_LISTS {
        if f {
            decl += &format!(
                "fn {name}_get(j: u32) -> f32 {{ return bitcast<f32>(SCR[scr_at({r}u, j)]); }}\n\
                 fn {name}_set(j: u32, v: f32) {{ SCR[scr_at({r}u, j)] = bitcast<u32>(v); }}\n"
            );
        } else {
            decl += &format!(
                "fn {name}_get(j: u32) -> u32 {{ return SCR[scr_at({r}u, j)]; }}\n\
                 fn {name}_set(j: u32, v: u32) {{ SCR[scr_at({r}u, j)] = v; }}\n"
            );
        }
    }
    let out_decl = "@group(0) @binding(7) var<storage, read_write> OUT: array<vec4<f32>>;\n";
    let mut out = format!("{pre}{body}{post}");
    let n = out.matches(out_decl).count();
    if n != 1 || total == 0 {
        return Err(format!(
            "scratch form: OUT binding found {n} times, {total} list uses"
        ));
    }
    out = out.replacen(out_decl, &format!("{out_decl}{decl}"), 1);
    Ok(out)
}

/// The byte offset just past the brace that closes the first `{` of `s`.
#[cfg(test)]
fn matching_brace_end(s: &str) -> Option<usize> {
    let open = s.find('{')?;
    let mut depth = 0usize;
    for (k, c) in s[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + k + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Where `name[` starts as an indexed use of the list `name` (not part of a longer identifier or a member access).
#[cfg(test)]
fn indexed_at(s: &str, name: &str) -> Vec<usize> {
    let pat = format!("{name}[");
    s.match_indices(&pat)
        .map(|(k, _)| k)
        .filter(|&k| {
            s[..k]
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
        })
        .collect()
}

#[cfg(test)]
fn count_indexed(s: &str, name: &str) -> usize {
    indexed_at(s, name).len()
}

/// `name[e] = v;` (writes) or the remaining `name[e]` (reads) of `s` as the scratch accessors; the count rewritten.
#[cfg(test)]
fn rewrite_indexed(s: &str, name: &str, writes: bool) -> (String, usize) {
    let mut out = String::with_capacity(s.len());
    let mut last = 0usize;
    let mut n = 0usize;
    for k in indexed_at(s, name) {
        if k < last {
            continue;
        }
        let open = k + name.len();
        let Some(close) = s[open..].find(']').map(|c| open + c) else {
            continue;
        };
        let index = &s[open + 1..close];
        let after = &s[close + 1..];
        let trimmed = after.trim_start();
        let is_write = trimmed.starts_with('=') && !trimmed.starts_with("==");
        if writes != is_write {
            continue;
        }
        out.push_str(&s[last..k]);
        if writes {
            let eq = close + 1 + (after.len() - trimmed.len());
            let Some(semi) = s[eq..].find(';').map(|c| eq + c) else {
                out.push_str(&s[k..eq]);
                last = eq;
                continue;
            };
            let value = s[eq + 1..semi].trim();
            out.push_str(&format!("{name}_set({index}, {value});"));
            last = semi + 1;
        } else {
            out.push_str(&format!("{name}_get({index})"));
            last = close + 1;
        }
        n += 1;
    }
    out.push_str(&s[last..]);
    (out, n)
}
const WG: u32 = 64;

/// A BVH walk of point or ray `i` used its visit bound without returning to the root (a malformed tree).
fn unfinished_walk(i: usize) -> GpuError {
    GpuError::InvalidFormat(format!(
        "sheet field: the BVH walk of item {i} took more than 3 visits a node without returning to the root"
    ))
}

/// What the GPU says at one point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSample {
    /// Union unsigned distance.
    pub f: f32,
    /// Union signed companion.
    pub g: f32,
    /// Whether the minimizing sheet's value was replaced by the validity rule.
    pub masked: bool,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SheetInfo {
    lo: [f32; 3],
    hc: f32,
    hi: [f32; 3],
    level_start: u32,
    level_count: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LevelInfo {
    lo: [f32; 3],
    h: f32,
    nb: [u32; 3],
    index_off: u32,
    nch: u32,
    /// Where this level's band masks start (relative to the band table), when a channel is a band.
    band_off: u32,
    _pad: [u32; 2],
    rows_off: [u32; 8],
    q_off: [u32; 8],
    sc_off: [u32; 8],
    /// Nodes per brick axis of each channel (9, a coarse attribute grid, or 0 = band).
    nodes: [u32; 8],
    /// For a band channel: where its row starts are in the band table.
    st_off: [u32; 8],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    n_sheets: u32,
    rule: u32,
    count: u32,
    steps: u32,
    dir: [f32; 3],
    tmax: f32,
    index_base: u32,
    rows_base: u32,
    bn_base: u32,
    bl_base: u32,
    bp_base: u32,
    bn_len: u32,
    /// Where the band table (masks and row starts) starts in the merged `u32` buffer.
    band_base: u32,
    /// [`MARCH_WORK_BUDGET`] or the field's own setting.
    work_budget: u32,
    /// The most visits of one BVH walk (3 a node), at most [`MAX_BVH_VISITS`].
    bn_visits: u32,
    /// Test only (0 in production): a march dispatch stops each ray at the boundary after this many steps.
    slice_steps: u32,
    _pad: [u32; 2],
}

/// Where each table starts in the merged `u32` buffer.
#[derive(Clone, Copy)]
struct Bases {
    band: u32,
    index: u32,
    rows: u32,
    bn: u32,
    bl: u32,
    bp: u32,
    bn_len: u32,
}

/// A [`SheetField`] uploaded to the GPU: its buffers and pipelines, held with the context that made them
/// ([`Held`] drops them before the context).
pub type GpuSheetField = Held<SheetFieldResources>;

/// The buffers and pipelines of a [`GpuSheetField`] (no context of their own).
pub struct SheetFieldResources {
    sheets: wgpu::Buffer,
    levels: wgpu::Buffer,
    ix: wgpu::Buffer,
    qwords: wgpu::Buffer,
    scoff: wgpu::Buffer,
    bases: Bases,
    n_sheets: u32,
    rule: u32,
    eval_pipeline: wgpu::ComputePipeline,
    march_pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// Held from a dispatch's push_error_scope to its pop_error_scope: wgpu keeps one error-scope stack per device, not
    /// per thread, so two fields on the shared device must not interleave there (one per device)
    scope: std::sync::Arc<std::sync::Mutex<()>>,
    max_live: u32,
    /// words of a ray's list scratch slice: `SCRATCH_REGIONS * max_live` for the scratch form of the program
    /// ([`march_shader_scratch`]), 0 for the local form (which binds an unused 16-byte buffer)
    scratch_per_ray: u32,
    control: std::sync::Mutex<DispatchControl>,
    marker: std::sync::atomic::AtomicU32,
}

/// How long one march dispatch is allowed to take: the sizes adapt to keep each dispatch near this.
///
/// This is a bound on dispatch duration, chosen against one measured device: on the GPU it was measured
/// on, a single dispatch that would take about 4.5-4.9 s never returned while the same rays split into
/// dispatches of up to 4.24 s all finished (the cause of that device behaviour is inferred, not measured).
/// Other devices are unmeasured; browsers stop long dispatches sooner.
pub const DISPATCH_TARGET: std::time::Duration = std::time::Duration::from_secs(1);

/// How long a read waits for one march dispatch before it is a [`GpuError::DispatchDidNotFinish`]
/// (a few times [`DISPATCH_TARGET`], below the measured duration where a dispatch never returned).
pub const DISPATCH_WAIT: std::time::Duration = std::time::Duration::from_secs(4);

/// Rays in the first march dispatch of a field; later sizes follow the measured times.
pub const FIRST_DISPATCH: usize = 16_384;

/// The smallest march dispatch.
pub const MIN_DISPATCH: usize = 1_024;

/// The work one ray's march may do, in ticks of its work counter.
///
/// One tick per loop iteration of the march kernel, calls expanded: a step, a sheet sample, a corner read, a BVH
/// visit and a bisection step each tick once.
///
/// The work one ray may do in one march dispatch (its slice). A ray over it after completing at least one step of
/// the dispatch stops at its last completed step boundary and is continued in a later dispatch (see
/// [`MAX_MARCH_SLICES`]); a ray over it with no step completed ends as [`MarchResult::Undecided`], never as a hit
/// (no dispatch could decide it). The status is decided after the ray's last
/// tick, which includes the hit's normal and attribute samples: a ray returns a hit only when that attribute phase
/// also completed within the budget, so a hit never carries a normal or attribute from samples cut short. The value
/// is the same on every device, so a ray's result never depends on the device's speed; a device too slow to run one
/// ray at this budget within the wait bound is refused when a field is uploaded ([`check_device_speed`], with the
/// adapter's measured speed from [`adapter_speeds`]).
///
/// Derived from the worst ray measured on real fields (the per-ray work in [`GpuSheetField::last_march_stats`]): the
/// census over the scanned fields gave at most 670,569 ticks (a head scan, face front view), and 152,473 on a rock scan
/// with kink cells at 1600 x 1600 rays. 2^21 = 2,097,152 is 3.1 times the census worst. A ray grazing a flat sheet
/// takes about 3,000 ticks per mm, so a graze over about 700 mm ends undecided.
pub const MARCH_WORK_BUDGET: u32 = 1 << 21;

/// The largest per-ray work budget the host ever sets.
///
/// [`GpuSheetField::set_work_budget`] keeps a field at or under [`MARCH_WORK_BUDGET`]; only a test hook goes above
/// it. This is the bound the march kernel's loop ceiling ([`march_ceiling`]) and the bounded-loop check's maxima
/// ([`march_maxima`]) are stated for.
///
/// 2^24 = 16,777,216 is 1.85 times the most work measured on a ray the default budget leaves undecided (9,045,629,
/// a ray grazing the 100-sheet stack of the dispatch tests), so such a ray can be run to its decision and its work
/// counted.
pub const MARCH_WORK_BUDGET_CAP: u32 = 1 << 24;

/// The most dispatches one ray of a [`GpuSheetField::march_batch`] call is marched in.
///
/// A ray that runs out of its slice ([`MARCH_WORK_BUDGET`] work in one dispatch) after completing at least one step
/// stops at its last completed step boundary and is continued from there in a later dispatch; a ray still unfinished
/// after this many dispatches ends as [`MarchResult::Undecided`]. This is the time bound of one ray: at most this many
/// dispatches, each within the wait bound ([`DISPATCH_WAIT`]). 16 is about 3.7 times the most slices measured for a
/// ray the one-shot budget leaves undecided (9,045,629 work, 4.3 slices of [`MARCH_WORK_BUDGET`] plus the partial
/// steps each slice redoes).
pub const MAX_MARCH_SLICES: u32 = 16;

/// The half lengths (mm) of the flat sheets the device-speed measurement grazes ([`measure_adapter_speed`]).
///
/// About 30,000 ticks for the first, doubling to about 240,000 for the last. The first is always measured; the second
/// point is the first longer one whose graze takes at least [`SPEED_PROBE_MIN_SECS`], or the last, so a slow device
/// is measured on a short graze that finishes within the dispatch wait and a fast one on the longest.
pub const SPEED_PROBE_HALF_MM: [f32; 4] = [5.0, 10.0, 20.0, 40.0];

/// The time (s) a longer speed-probe graze must take before the measurement stops lengthening it
/// ([`SPEED_PROBE_HALF_MM`]): long enough that the dispatch's fixed cost is small beside it.
pub const SPEED_PROBE_MIN_SECS: f64 = 0.2;

/// Whether a device whose march costs `ns_per_tick` runs one ray at the full [`MARCH_WORK_BUDGET`] within a third of
/// `wait` (the read's wait bound for one dispatch, [`DISPATCH_WAIT`]).
///
/// The third leaves room for the rays that share the ray's dispatch and for the measurement's error. The budget is
/// never scaled to the device: a slower device is refused, so the same ray has the same result everywhere.
///
/// # Errors
///
/// [`GpuError::DeviceTooSlow`] naming both times; [`GpuError::InvalidFormat`] for a speed that is not a finite
/// positive number (not measured).
pub fn check_device_speed(ns_per_tick: f64, wait: std::time::Duration) -> Result<(), GpuError> {
    check_device_speed_at(ns_per_tick, wait, MARCH_WORK_BUDGET)
}

/// Admission by a speed-table row: [`check_device_speed`] on a measured row, refusal on a lower-bound row.
///
/// A lower-bound row ([`AdapterSpeed::lower_bound`]) is always refused, as [`GpuError::DeviceTooSlow`] with
/// `lower_bound` set: the device was too slow to measure within the wait, and a bound cannot show the march's wait
/// bound holds.
///
/// # Errors
///
/// As [`check_device_speed`]; [`GpuError::DeviceTooSlow`] for every lower-bound row.
pub fn check_admission(row: &AdapterSpeed, wait: std::time::Duration) -> Result<(), GpuError> {
    if row.lower_bound {
        let full = row.ns_per_tick * f64::from(MARCH_WORK_BUDGET) * 1e-9;
        let limit = wait.as_secs_f64() / 3.0;
        return Err(GpuError::DeviceTooSlow {
            ns_per_tick: row.ns_per_tick,
            lower_bound: true,
            budget: MARCH_WORK_BUDGET,
            budget_ms: (full * 1e3).ceil() as u64,
            limit_ms: (limit * 1e3).floor() as u64,
        });
    }
    check_device_speed(row.ns_per_tick, wait)
}

/// [`check_device_speed`] for a ray at `budget` ticks.
fn check_device_speed_at(
    ns_per_tick: f64,
    wait: std::time::Duration,
    budget: u32,
) -> Result<(), GpuError> {
    if !(ns_per_tick.is_finite() && ns_per_tick > 0.0) {
        return Err(GpuError::InvalidFormat(format!(
            "sheet field march: device speed {ns_per_tick} ns per tick is not a measured time"
        )));
    }
    let full = ns_per_tick * f64::from(budget) * 1e-9;
    let limit = wait.as_secs_f64() / 3.0;
    if full > limit {
        return Err(GpuError::DeviceTooSlow {
            ns_per_tick,
            lower_bound: false,
            budget,
            budget_ms: (full * 1e3).ceil() as u64,
            limit_ms: (limit * 1e3).floor() as u64,
        });
    }
    Ok(())
}

/// The flat sheet the device-speed probe grazes: `z = 0` over `|x|, |y| <= half`.
fn speed_probe_field(half: f32) -> Result<SheetField, GpuError> {
    use super::build::{level_from_fn, sheet};
    let h = 0.25;
    let nbx = ((2.0 * half + 8.0) / (8.0 * h)).ceil() as u32;
    let lo = Vec3::new(-half - 4.0 + 0.013, -2.0 + 0.021, -1.0 + 0.007);
    let db = move |x: f32, y: f32| {
        let dx = x.abs() - half;
        let dy = y.abs() - half;
        Vec3::new(dx.law_max(0.0), dy.law_max(0.0), 0.0).length() + dx.law_max(dy).law_min(0.0)
    };
    let lv = level_from_fn(
        lo,
        h,
        [nbx, 2, 1],
        |_c, _e| true,
        move |p| vec![p.z, db(p.x, p.y)],
    )
    .map_err(|e| GpuError::InvalidFormat(e.to_string()))?;
    let sh = sheet(vec![lv]).map_err(|e| GpuError::InvalidFormat(e.to_string()))?;
    Ok(SheetField::new(vec![sh], ValidRule::CellV1))
}

/// The command that measures this machine's adapter and prints its row of [`adapter_speeds`].
pub const ADAPTER_SPEED_COMMAND: &str =
    "cargo run --release --features gpu --example sheet_field_adapter_speed -- $(date -u +%F)";

/// The environment variable naming a further speed table file (the same format as the crate's), read at upload.
///
/// The crate's table holds rows for software adapters only; a machine with a hardware GPU keeps its rows in its
/// own file and names it here. With the variable unset only the crate's table is read.
pub const ADAPTER_SPEEDS_VAR: &str = "ALICE_SDF_ADAPTER_SPEEDS";

/// When set, each march call prints its largest dispatch time against the hang guard ([`DISPATCH_WAIT`]) on stderr.
///
/// The line is `dispatch-wait-ratio: <ratio> max <s> s wait <s> s dispatches <n>`, always against [`DISPATCH_WAIT`]
/// and never against a field's own wait (tests shorten that on purpose to force cuts, which would put the ratio over
/// 1 by design). Off by default; CI sets it (to anything) to watch how close a runner's dispatches come to the guard.
pub const DISPATCH_RATIO_LOG_VAR: &str = "ALICE_SDF_DISPATCH_RATIO_LOG";

/// When set (to anything), each sheet-field program compile prints one marker on stderr.
///
/// The marker is `sheet-compile: ok <hash>` or `sheet-compile: refused <hash>`, the hash being the first 16 hex digits
/// of the program text's SHA-256. CI collects the markers of a machine's test runs in their order, so a refused
/// compile's place among all of a machine's compiles can be read (whether refusals come early or late). Off by
/// default; nothing is written to a file.
const COMPILE_LOG_VAR: &str = "ALICE_SDF_COMPILE_LOG";

/// The marker [`COMPILE_LOG_VAR`] asks for.
fn note_compile(source: &str, ok: bool) {
    if std::env::var_os(COMPILE_LOG_VAR).is_none() {
        return;
    }
    use sha2::{Digest, Sha256};
    let hash = Sha256::digest(source.as_bytes());
    let short = hash[..8].iter().fold(String::new(), |mut out, b| {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
        out
    });
    eprintln!(
        "sheet-compile: {} {short}",
        if ok { "ok" } else { "refused" }
    );
}

/// The line a march call logs under [`DISPATCH_RATIO_LOG_VAR`]: against the hang guard [`DISPATCH_WAIT`], whatever wait
/// the field itself was given.
fn logged_ratio_line(stats: &MarchStats) -> Option<String> {
    dispatch_ratio_line(stats, DISPATCH_WAIT)
}

/// The line [`DISPATCH_RATIO_LOG_VAR`] asks for, for the dispatches of `stats` against `wait` (`None` without a
/// dispatch or a positive wait).
#[must_use]
pub fn dispatch_ratio_line(stats: &MarchStats, wait: std::time::Duration) -> Option<String> {
    let w = wait.as_secs_f64();
    if stats.dispatches.is_empty() || w <= 0.0 {
        return None;
    }
    let max = stats
        .dispatches
        .iter()
        .map(|&(_, s)| s)
        // a log ratio: the plain comparison, never a value of the crate's arithmetic
        .fold(0.0_f64, |m, s| if s > m { s } else { m });
    Some(format!(
        "dispatch-wait-ratio: {:.4} max {max:.3} s wait {w:.3} s dispatches {}",
        max / w,
        stats.dispatches.len()
    ))
}

/// The measured march speeds of the software adapters (`src/sheet_field/adapter_speeds.tsv`).
const ADAPTER_SPEEDS_TSV: &str = include_str!("adapter_speeds.tsv");

/// Where an adapter's march speed came from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum SpeedSource {
    /// The crate's own table (`src/sheet_field/adapter_speeds.tsv`).
    #[default]
    CrateTable,
    /// The file [`ADAPTER_SPEEDS_VAR`] named, with its path as given.
    File(String),
    /// Measured on this device by [`measure_adapter_speed`].
    Measured,
}

/// One adapter's measured march speed: its identity as wgpu reports it, the speed, when and how it was measured.
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterSpeed {
    /// PCI vendor id (or the backend's equivalent).
    pub vendor: u32,
    /// PCI device id (or the backend's equivalent).
    pub device: u32,
    /// The backend (`Vulkan`, `Metal`, `Dx12`, `Gl`).
    pub backend: String,
    /// The adapter's name.
    pub name: String,
    /// The driver's description, its version where the backend gives one (empty where it gives none).
    pub driver_info: String,
    /// March time per work tick (see [`measure_adapter_speed`]).
    pub ns_per_tick: f64,
    /// The date it was measured (`YYYY-MM-DD`).
    pub measured: String,
    /// The command that measured it ([`ADAPTER_SPEED_COMMAND`]).
    pub command: String,
    /// Whether `ns_per_tick` is a lower bound, not a measured time: the shortest speed probe did not finish within
    /// [`DISPATCH_WAIT`] ([`speed_lower_bound`]). Written in the table as `>=` before the speed; admission refuses
    /// such a row ([`check_admission`]).
    pub lower_bound: bool,
    /// Where the row came from (not part of the table's line: [`Self::tsv`] does not write it).
    pub source: SpeedSource,
}

impl AdapterSpeed {
    /// The row as a line of `adapter_speeds.tsv`.
    #[must_use]
    pub fn tsv(&self) -> String {
        format!(
            "{:#06x}\t{:#06x}\t{}\t{}\t{}\t{}{:.2}\t{}\t{}",
            self.vendor,
            self.device,
            self.backend,
            self.name,
            self.driver_info,
            if self.lower_bound { ">=" } else { "" },
            self.ns_per_tick,
            self.measured,
            self.command
        )
    }

    fn matches(&self, info: &wgpu::AdapterInfo) -> bool {
        self.vendor == info.vendor
            && self.device == info.device
            && self.backend == format!("{:?}", info.backend)
            && self.name == info.name
            && self.driver_info == info.driver_info
    }
}

/// The rows of a speed table, one tab-separated row per adapter.
///
/// The columns are `vendor device backend name driver_info ns_per_tick measured command`; `#` lines and blank lines
/// are skipped; ids are in hex (`0x10de`) or decimal; a speed written `>=x` is a lower bound
/// ([`AdapterSpeed::lower_bound`]).
///
/// # Errors
///
/// [`GpuError::InvalidFormat`] for a malformed row, a speed that is not finite and positive, or a table with no row
/// (an empty table would refuse every adapter).
pub fn parse_adapter_speeds(text: &str) -> Result<Vec<AdapterSpeed>, GpuError> {
    let bad = |n: usize, why: &str| {
        GpuError::InvalidFormat(format!("adapter speed table line {n}: {why}"))
    };
    let id = |n: usize, f: &str| {
        let v = match f.strip_prefix("0x") {
            Some(h) => u32::from_str_radix(h, 16),
            None => f.parse(),
        };
        v.map_err(|_| bad(n, &format!("id {f:?} is not a number")))
    };
    let mut rows = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let n = i + 1;
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let [vendor, device, backend, name, driver_info, ns, measured, command] = f[..] else {
            return Err(bad(n, &format!("{} fields, not 8", f.len())));
        };
        let (lower_bound, ns) = match ns.strip_prefix(">=") {
            Some(v) => (true, v),
            None => (false, ns),
        };
        let ns_per_tick: f64 = ns
            .parse()
            .map_err(|_| bad(n, &format!("speed {ns:?} is not a number")))?;
        if !(ns_per_tick.is_finite() && ns_per_tick > 0.0) {
            return Err(bad(
                n,
                &format!("speed {ns_per_tick} is not a measured time"),
            ));
        }
        rows.push(AdapterSpeed {
            vendor: id(n, vendor)?,
            device: id(n, device)?,
            backend: backend.to_string(),
            name: name.to_string(),
            driver_info: driver_info.to_string(),
            ns_per_tick,
            measured: measured.to_string(),
            command: command.to_string(),
            lower_bound,
            source: SpeedSource::CrateTable,
        });
    }
    if rows.is_empty() {
        return Err(GpuError::InvalidFormat(
            "adapter speed table: no row".into(),
        ));
    }
    Ok(rows)
}

/// Whether a table text holds any row (a line that is neither blank nor a `#` comment).
fn has_rows(text: &str) -> bool {
    text.lines()
        .any(|l| !(l.trim().is_empty() || l.starts_with('#')))
}

/// The speed tables read at upload: the crate's (`src/sheet_field/adapter_speeds.tsv`, software adapters), then
/// the file [`ADAPTER_SPEEDS_VAR`] names, when it is set.
///
/// # Errors
///
/// As [`parse_adapter_speeds`] for either table that has rows; the named file unreadable, or with no row.
pub fn adapter_speeds() -> Result<Vec<AdapterSpeed>, GpuError> {
    let mut rows = if has_rows(ADAPTER_SPEEDS_TSV) {
        parse_adapter_speeds(ADAPTER_SPEEDS_TSV)?
    } else {
        Vec::new()
    };
    if let Some(path) = std::env::var_os(ADAPTER_SPEEDS_VAR) {
        let text = std::fs::read_to_string(&path).map_err(|e| {
            GpuError::InvalidFormat(format!(
                "{ADAPTER_SPEEDS_VAR} {}: {e}",
                path.to_string_lossy()
            ))
        })?;
        let file = SpeedSource::File(path.to_string_lossy().into_owned());
        rows.extend(
            parse_adapter_speeds(&text)
                .map_err(|e| {
                    GpuError::InvalidFormat(format!(
                        "{ADAPTER_SPEEDS_VAR} {}: {e}",
                        path.to_string_lossy()
                    ))
                })?
                .into_iter()
                .map(|r| AdapterSpeed {
                    source: file.clone(),
                    ..r
                }),
        );
    }
    Ok(rows)
}

/// The row of `rows` for `info`'s adapter: its measured march speed and where the row came from.
///
/// The row whose identity (vendor, device, backend, name and driver) is exactly the adapter's. Never measured at
/// run time, so whether an adapter is admitted does not depend on what else the device is doing.
///
/// # Errors
///
/// [`GpuError::AdapterSpeedUnknown`] when no row is the adapter's, naming [`ADAPTER_SPEED_COMMAND`].
pub fn adapter_speed_row<'a>(
    rows: &'a [AdapterSpeed],
    info: &wgpu::AdapterInfo,
) -> Result<&'a AdapterSpeed, GpuError> {
    rows.iter()
        .find(|r| r.matches(info))
        .ok_or_else(|| GpuError::AdapterSpeedUnknown {
            adapter: format!(
                "{:#06x} {:#06x} {:?} {:?} {:?}",
                info.vendor, info.device, info.backend, info.name, info.driver_info
            ),
            command: ADAPTER_SPEED_COMMAND.to_string(),
            var: ADAPTER_SPEEDS_VAR.to_string(),
        })
}

/// This machine's adapter measured: its row of the speed table, dated `measured` (`YYYY-MM-DD`, given by the
/// caller: the library reads no clock).
///
/// # Errors
///
/// The upload's or the march's error (a first probe that did not finish within [`DISPATCH_WAIT`] gives the
/// lower-bound row instead), or [`GpuError::InvalidFormat`] when the longer graze did not take more work.
pub fn measure_adapter_speed(measured: &str) -> Result<AdapterSpeed, GpuError> {
    match measure_ns_per_tick() {
        Ok((ns, info)) => Ok(speed_row(ns, false, info, measured)),
        Err(f) => {
            let (e, info, first) = *f;
            row_on_failure(e, info, first, measured)
        }
    }
}

/// A measured row of the speed table for `info`'s adapter.
fn speed_row(
    ns_per_tick: f64,
    lower_bound: bool,
    info: wgpu::AdapterInfo,
    measured: &str,
) -> AdapterSpeed {
    AdapterSpeed {
        vendor: info.vendor,
        device: info.device,
        backend: format!("{:?}", info.backend),
        name: info.name,
        driver_info: info.driver_info,
        ns_per_tick,
        measured: measured.to_string(),
        command: ADAPTER_SPEED_COMMAND.to_string(),
        lower_bound,
        source: SpeedSource::Measured,
    }
}

/// The outcome of a failed measurement: the lower-bound row when the first probe did not finish within the wait
/// ([`speed_lower_bound`]) on an adapter that was reached, else the error.
fn row_on_failure(
    e: GpuError,
    info: Option<wgpu::AdapterInfo>,
    first: bool,
    measured: &str,
) -> Result<AdapterSpeed, GpuError> {
    match (speed_lower_bound(&e, first, DISPATCH_WAIT), info) {
        (Some(ns), Some(info)) => Ok(speed_row(ns, true, info, measured)),
        _ => Err(e),
    }
}

/// The march time per work tick a device is at least, when the shortest speed probe did not finish in `wait`.
///
/// It is `Some` when `err` is [`GpuError::DispatchDidNotFinish`] and `first` says it was the first probe, `None`
/// otherwise.
///
/// One ray alone in its dispatch does at most [`MARCH_WORK_BUDGET`] ticks before its slice ends, and the dispatch
/// ran longer than `wait`; at most half of `wait` is the dispatch's fixed cost (it is a few ms on every device
/// measured, against a wait of seconds), so each tick took at least `wait / 2 / MARCH_WORK_BUDGET`. That bound puts
/// the full budget at half the wait or more, over the admission limit of a third: such a device is refused with a
/// stated reason instead of failing to be measured.
#[must_use]
pub fn speed_lower_bound(err: &GpuError, first: bool, wait: std::time::Duration) -> Option<f64> {
    match err {
        GpuError::DispatchDidNotFinish { .. } if first => {
            Some(wait.as_secs_f64() * 1e9 / 2.0 / f64::from(MARCH_WORK_BUDGET))
        }
        _ => None,
    }
}

/// The device's march time per work tick, and the adapter it was measured on (the core of
/// [`measure_adapter_speed`]); on failure the error, the adapter when a probe was uploaded, and whether the first
/// probe failed (a first probe that did not finish within the wait gives the lower-bound row, [`speed_lower_bound`]).
///
/// Run on an idle device: it is the measurement for the speed table ([`ADAPTER_SPEED_COMMAND`]), never taken at
/// upload. One ray alone in its dispatch grazes a probe sheet for its full length, at the first length of
/// [`SPEED_PROBE_HALF_MM`] and at the first longer one that takes at least [`SPEED_PROBE_MIN_SECS`] (or the last);
/// each time is the least of 5 timed runs (after one untimed). The figure is the slope between the two (time over
/// work), so the dispatch's fixed cost (a few ms, which a short ray would count as per-tick time) is left out. A
/// device too slow for the work budget is measured on a short graze and then refused at admission
/// ([`check_device_speed`]), not left unmeasured.
///
/// The error is the upload's or the march's, or [`GpuError::InvalidFormat`] when the longer graze did not take more
/// work.
#[allow(clippy::type_complexity)]
fn measure_ns_per_tick(
) -> Result<(f64, wgpu::AdapterInfo), Box<(GpuError, Option<wgpu::AdapterInfo>, bool)>> {
    let info: std::cell::RefCell<Option<wgpu::AdapterInfo>> = std::cell::RefCell::new(None);
    // (work, least time) of one ray grazing the probe of half length `half` alone in its dispatch
    let graze = |half: f32| -> Result<(u32, f64), GpuError> {
        let g = GpuSheetField::build(&speed_probe_field(half)?, &|src| src)?;
        *info.borrow_mut() = Some(g.context().adapter_info().clone());
        let o = [Vec3::new(-half - 1.0, 0.003, 0.02)];
        let tmax = 2.0 * half + 2.0;
        g.march_batch_decided(&o, Vec3::X, tmax)?;
        let mut best = f64::INFINITY;
        let mut work = 0u32;
        for _ in 0..5 {
            g.march_batch_decided(&o, Vec3::X, tmax)?;
            let st = g.last_march_stats();
            work = st.max_work;
            best = best.law_min(st.dispatches.iter().map(|d| d.1).sum::<f64>());
        }
        Ok((work, best))
    };
    let first = match graze(SPEED_PROBE_HALF_MM[0]) {
        Ok(v) => v,
        Err(e) => return Err(Box::new((e, info.borrow().clone(), true))),
    };
    let mut second = first;
    for &half in &SPEED_PROBE_HALF_MM[1..] {
        second = match graze(half) {
            Ok(v) => v,
            Err(e) => return Err(Box::new((e, info.borrow().clone(), false))),
        };
        if second.1 >= SPEED_PROBE_MIN_SECS {
            break;
        }
    }
    let pts = [first, second];
    let [(w0, t0), (w1, t1)] = pts;
    if w1 <= w0 {
        return Err(Box::new((
            GpuError::InvalidFormat(format!(
                "sheet field march: the speed probe's longer graze took {w1} ticks, not more than the shorter's {w0}"
            )),
            info.borrow().clone(),
            false,
        )));
    }
    // a slope at or under 0 (timer noise on a very fast device) is the shorter ray's whole time per tick instead
    let slope = (t1 - t0) * 1e9 / f64::from(w1 - w0);
    let ns = if slope > 0.0 {
        slope
    } else {
        t0 * 1e9 / f64::from(w0.max(1))
    };
    match info.into_inner() {
        Some(i) => Ok((ns, i)),
        None => Err(Box::new((
            GpuError::InvalidFormat("sheet field march: no speed probe was uploaded".into()),
            None,
            true,
        ))),
    }
}

/// Rounds of re-issue after a march dispatch leaves results unwritten (each round halves the dispatch size); a ray
/// still unwritten after these is a [`GpuError::DispatchLeftUnwritten`].
///
/// Measured: on one device a dispatch that ran about 2 s (or longer, or while another process used the GPU) wrote
/// only part of its rays while the copies after it in the same submit ran; why the device cuts it is not measured.
pub const MAX_REISSUE_ROUNDS: u32 = 8;

/// The dispatch sizes, their times and the per-ray work of the last march call.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MarchStats {
    /// `(rays, seconds)` of each dispatch, in order, re-issues included.
    pub dispatches: Vec<(usize, f64)>,
    /// The summed per-ray work (see [`MARCH_WORK_BUDGET`]) of each dispatch, in the order of `dispatches` (the rays
    /// it wrote; re-issued rays count in the dispatch that wrote them).
    pub dispatch_work: Vec<u64>,
    /// The re-issue round of each dispatch, in the order of `dispatches`: 0 for a first issue, k for the k-th round of
    /// re-issue after a cut (those follow the halving of the cut size, not the size rule of [`next_dispatch`]).
    pub dispatch_round: Vec<u32>,
    /// Where the speed this field's device was admitted with came from (the crate's table, or the file
    /// [`ADAPTER_SPEEDS_VAR`] named, so an override is visible).
    pub speed_source: SpeedSource,
    /// Whether each dispatch, in the order of `dispatches`, continued rays stopped at the end of their slice.
    pub dispatch_resume: Vec<bool>,
    /// Ray slices continued in a later dispatch (a ray counts once per continuation).
    pub resumed_rays: u64,
    /// Per ray of the batch: the dispatches that marched it (1 for a ray decided in its first slice).
    pub ray_slices: Vec<u32>,
    /// Per ray of the batch: its march work, summed over its slices up to each slice's last completed step plus its
    /// last slice's whole work (equal to the work of the same ray marched in one dispatch).
    pub ray_work: Vec<u64>,
    /// Per ray of the batch: the work of the partial steps its slices stopped in (redone in the next slice).
    pub ray_discarded: Vec<u64>,
    /// Rays still unfinished after [`MAX_MARCH_SLICES`] dispatches (returned as undecided).
    pub over_slices: u64,
    /// Dispatches that left some of their rays unwritten (each such ray was issued again in a smaller dispatch).
    pub cut_dispatches: u64,
    /// Rays issued again because a dispatch left them unwritten (a ray counts once per re-issue).
    pub reissued_rays: u64,
    /// The size of the smallest re-issue dispatch (0 when nothing was re-issued).
    pub smallest_reissue: usize,
    /// The largest work of one ray (see [`MARCH_WORK_BUDGET`]).
    pub max_work: u32,
    /// The batch index of a ray with that work (for profiling it; `None` before any ray was read).
    pub max_work_ray: Option<usize>,
    /// Rays whose work was at least half the budget.
    pub over_half_budget: u64,
    /// Rays that ran out of the budget (returned as undecided).
    pub over_budget: u64,
    /// Hits that needed an attribute node outside its band: that attribute is `None` in the hit (as on the CPU).
    /// A field whose kink cells carry the banded attributes ([`super::kink::KinkSheet::covers_band`]) reads 0.
    pub band_misses: u64,
}

#[derive(Debug)]
struct DispatchControl {
    next: usize,
    target: std::time::Duration,
    wait: std::time::Duration,
    work_budget: u32,
    ns_per_tick: f64,
    spread_block: usize,
    /// test only (0 in production): see [`GpuSheetField::set_slice_steps`]
    slice_steps: u32,
    speed_source: SpeedSource,
    max_slices: u32,
    stats: MarchStats,
    /// test only: the next `cut.1` march dispatches use `cut.0` workgroups whatever their size (a dispatch the
    /// device cut short, made on purpose)
    #[cfg(test)]
    cut: (u32, u32),
    /// test only: the word every list scratch slice starts with (0 = the zero-filled buffer of production)
    #[cfg(test)]
    scratch_fill: u32,
    /// test only: each march dispatch's output words, in dispatch order
    #[cfg(test)]
    raw_out: Vec<Vec<u32>>,
}

/// Bytes of a ray's march result in the output binding (4 `vec4<f32>`).
pub const MARCH_OUT_BYTES_PER_RAY: u64 = 64;

/// The most rays one march dispatch may hold on a device.
///
/// The workgroups one dispatch dimension allows times the workgroup size, and the rays whose results fit one storage
/// binding (`binding_limit`, the smaller of the device's
/// largest storage binding and largest buffer, over [`MARCH_OUT_BYTES_PER_RAY`]). Never below one workgroup.
#[must_use]
pub fn dispatch_cap(max_workgroups_per_dim: u32, binding_limit: u64) -> usize {
    let by_groups = u64::from(max_workgroups_per_dim) * u64::from(WG);
    let by_binding = binding_limit / MARCH_OUT_BYTES_PER_RAY;
    usize::try_from(by_groups.min(by_binding).max(u64::from(WG))).unwrap_or(usize::MAX)
}

/// The next dispatch size after one of `rays` took `secs`.
///
/// The rays whose predicted time (at the measured seconds per ray) is the smaller of the target and twice the last
/// dispatch's time, and after a dispatch over the target at most half of it; never below [`MIN_DISPATCH`]. The rays of
/// a march are dispatched in an order spread over the whole batch ([`spread_stride`]), so the seconds per ray of
/// consecutive dispatches stay close and the prediction holds.
#[must_use]
pub fn next_dispatch(rays: usize, secs: f64, target: std::time::Duration) -> usize {
    let t = target.as_secs_f64();
    if rays == 0 || secs <= 0.0 {
        return rays.saturating_mul(2).max(MIN_DISPATCH);
    }
    let per_ray = secs / rays as f64;
    let mut next = (t.law_min(2.0 * secs) / per_ray).floor() as usize;
    if secs > t {
        next = next.min(rays / 2);
    }
    next.max(MIN_DISPATCH)
}

/// Rays in one contiguous block of the march order.
///
/// A block keeps neighbouring rays (neighbouring pixels) together, so the rays of one workgroup touch the same sheets
/// and take similar steps; the blocks are visited in the spread order so that each dispatch still samples the whole
/// batch. Measured on one device and one view (10.24 M rays, a 15-sheet-list body field): single rays in the spread
/// order 144.2 s, contiguous 47.5 s, blocks of 1024 / 4096 / 16384 rays 48.9 / 47.7 / 47.9 s, results byte-identical in
/// all five; 4096 is the smallest block measured within 1 % of contiguous (1024 was 3 % over in one run). The blocks
/// did not make the cost per ray of consecutive dispatches flatter than the contiguous order (mean |ln ratio| 0.36 vs
/// 0.35; single rays 0.11).
pub const SPREAD_BLOCK: usize = 4_096;

/// The march order over `n` rays.
///
/// Contiguous blocks of `block` rays (the last one shorter), the blocks visited in the spread order ([`spread_stride`]
/// over the block count). `block` 0 or at least `n` is the contiguous order. A permutation of `0..n` for every `n` and
/// `block`.
#[must_use]
pub fn spread_blocks(n: usize, block: usize) -> Vec<usize> {
    if block == 0 || block >= n {
        return (0..n).collect();
    }
    let nb = n.div_ceil(block);
    let sb = spread_stride(nb);
    let mut out = Vec::with_capacity(n);
    for k in 0..nb {
        let b = ((k as u128 * sb as u128) % nb as u128) as usize;
        out.extend(b * block..((b + 1) * block).min(n));
    }
    out
}

/// The stride of the spread order over `n` rays.
///
/// Ray `j` of the order is `(j * stride) % n`, a permutation (the stride is coprime with `n`), near `0.618 n` so that
/// consecutive dispatches sample the whole batch.
#[must_use]
pub fn spread_stride(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let gcd = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let mut s = ((n as f64) * 0.618_033_988_749_895).round() as usize % n;
    s = s.max(1);
    while gcd(s, n) != 1 {
        s += 1;
        if s >= n {
            s = 1;
        }
    }
    s
}

/// The bits every output word holds before a dispatch writes it: a signalling NaN with a payload, which no
/// arithmetic of the kernels produces (arithmetic NaNs are quiet)
const NOT_WRITTEN: u32 = 0x7FA5_A5A5;

fn storage_init(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let data: Vec<u8> = if bytes.is_empty() {
        vec![0u8; 4]
    } else {
        bytes.to_vec()
    };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &data,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// A read-write storage buffer holding `words` (the march's list scratch).
fn storage_rw(device: &wgpu::Device, label: &str, words: &[u32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(words),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    })
}

fn bind(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

const fn entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// The device a sheet field runs on: native with the adapter's storage limits; on `wasm32` (no such request there)
/// with the default limits, so a sheet over the default binding is refused at upload by the size check.
#[cfg(not(target_arch = "wasm32"))]
fn sheet_context(label: &str) -> Result<GpuContext, GpuError> {
    GpuContext::request_with_adapter_storage_limits(label)
}

/// [`sheet_context`] on `wasm32`: the default limits.
#[cfg(target_arch = "wasm32")]
fn sheet_context(label: &str) -> Result<GpuContext, GpuError> {
    GpuContext::request(label)
}

/// The largest storage binding a sheet field can use on this machine's GPU, in bytes.
///
/// The adapter's limits as [`GpuContext::request_with_adapter_storage_limits`] requests them (the
/// smaller of the binding and buffer sizes). A chunk of sheets whose channel bytes exceed it cannot be uploaded.
pub fn storage_binding_limit() -> Result<u64, GpuError> {
    let context = sheet_context("ALICE-SDF sheet field limits")?;
    let l = context.device().limits();
    Ok(u64::from(l.max_storage_buffer_binding_size).min(l.max_buffer_size))
}

/// One program text's device and compiled programs, shared by every field that compiles the same text (design: one
/// compile per distinct program text instead of a device and a 4-6 s compile per field). Every [`GpuSheetField::new`]
/// uses it; [`GpuSheetField::new_isolated`] does not.
///
/// Platform constraint: a device never holds two march programs. On the Windows hosted runner's D3D12 (WARP), a
/// second, different march program compiled on a device that already held one corrupted the process heap (exit
/// 0xc0000374, or 0xc0000005) in safe code, single-threaded as well as in parallel; one text per device ran clean
/// (CI run 48780700357, 2026-12-11). Each text therefore gets its own device.
struct SharedSheetResources {
    layout: wgpu::BindGroupLayout,
    /// `eval_main` of the text
    eval: wgpu::ComputePipeline,
    /// `march_main` of the text
    march: wgpu::ComputePipeline,
    /// The device's error-scope lock (see [`SheetFieldResources`])
    scope: std::sync::Arc<std::sync::Mutex<()>>,
}

/// The shared programs by program text. The key is the whole WGSL text after any edit: it carries every compile input
/// (max_live, the step margin, MIN_STEP, the masked floors, the walk cap, the level and kink caps, the BVH leaf, a
/// test's edit), so two fields share a device and a program only when they would compile the same text.
///
/// Lock order: [`SHARED_SHEET_GPU`] before a field's error-scope lock; a dispatch takes the scope lock only, and nothing
/// takes [`SHARED_SHEET_GPU`] while holding a scope lock. Lookup and compile both run under it, so the process compiles
/// at most one march program at a time.
static SHARED_SHEET_GPU: std::sync::Mutex<
    std::collections::BTreeMap<String, Held<SharedSheetResources>>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The first field whose dispatch ended in an abandoned device (the thread's name: the test's name under cargo test)
static FIRST_DEVICE_LOSS: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Compiles of each program text by the shared cache (tests count them per text, so tests running in parallel do not
/// disturb each other's counts)
#[cfg(test)]
static SHARED_COMPILES: std::sync::Mutex<Option<std::collections::BTreeMap<String, usize>>> =
    std::sync::Mutex::new(None);

/// A lock that a panic left poisoned is taken as it is. Every guarded value here is consistent at any panic point (a
/// cache entry is inserted only after its compile returned; the scope lock guards no data), and the recovery is said.
fn lock_recovering<'a, T>(m: &'a std::sync::Mutex<T>, what: &str) -> std::sync::MutexGuard<'a, T> {
    m.lock().unwrap_or_else(|p| {
        eprintln!("sheet field: {what} recovered after a panic while it was held");
        p.into_inner()
    })
}

/// Record the first field whose dispatch abandoned its device, so every later refusal names it.
fn note_first_loss() {
    let mut first = lock_recovering(&FIRST_DEVICE_LOSS, "the first-loss record");
    if first.is_none() {
        *first = Some(
            std::thread::current()
                .name()
                .unwrap_or("an unnamed thread")
                .to_string(),
        );
    }
}

fn first_loss_note() -> String {
    lock_recovering(&FIRST_DEVICE_LOSS, "the first-loss record")
        .as_ref()
        .map_or_else(String::new, |w| format!(" (first lost by {w})"))
}

/// The sheet field's bind group layout and pipeline layout on `device`.
fn sheet_layouts(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout) {
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sheet field layout"),
        entries: &[
            entry(0, wgpu::BufferBindingType::Uniform),
            entry(1, ro),
            entry(2, ro),
            entry(3, ro),
            entry(4, ro),
            entry(5, ro),
            entry(6, ro),
            entry(7, wgpu::BufferBindingType::Storage { read_only: false }),
            // the march's per-ray list scratch ([`march_shader_scratch`]); a program of the local form does not use it
            entry(8, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("sheet field"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    (layout, pl)
}

/// Compile the (eval_main, march_main) pair of `source` on `context`.
///
/// The module and both pipelines are created inside one validation and one internal error scope, held under the
/// device's error-scope lock `scope` (a scope is per device, not per thread): a compile the device refuses (a Metal
/// "Compilation failed", a missing entry point) is a [`GpuError::ShaderCompilation`] naming the device's reason,
/// never a panic of wgpu's uncaptured-error handler, and the caller caches nothing for it, so the next build compiles
/// again. On wasm the scopes cannot be awaited here; there a refusal stays the device's own report.
fn compile_programs(
    context: &GpuContext,
    pl: &wgpu::PipelineLayout,
    source: &str,
    scope: &std::sync::Mutex<()>,
) -> Result<(wgpu::ComputePipeline, wgpu::ComputePipeline), GpuError> {
    let device = context.device();
    #[cfg(not(target_arch = "wasm32"))]
    let held = lock_recovering(scope, "the device's error-scope lock");
    #[cfg(target_arch = "wasm32")]
    let _ = scope;
    #[cfg(not(target_arch = "wasm32"))]
    {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        device.push_error_scope(wgpu::ErrorFilter::Internal);
    }
    let built = compile_unscoped(context, pl, source);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let internal = pollster::block_on(device.pop_error_scope());
        let validation = pollster::block_on(device.pop_error_scope());
        drop(held);
        let refused = internal.or(validation);
        note_compile(source, refused.is_none() && built.is_ok());
        if let Some(e) = refused {
            return Err(GpuError::ShaderCompilation(format!(
                "the sheet field march program was refused by the device: {e}"
            )));
        }
    }
    built
}

/// The module and pipelines of [`compile_programs`], without its error scopes.
fn compile_unscoped(
    context: &GpuContext,
    pl: &wgpu::PipelineLayout,
    source: &str,
) -> Result<(wgpu::ComputePipeline, wgpu::ComputePipeline), GpuError> {
    diag_phase("module start");
    let module = context.shader_module_with_ceiling(
        MARCH_KERNEL,
        wgpu::ShaderSource::Wgsl(source.to_string().into()),
        &march_maxima(),
        march_ceiling(),
    )?;
    diag_phase("module done");
    // diagnostics (not for main): with ALICE_SDF_DIAG_POLL_LOG set, the wall time of each pipeline's creation
    let timed = std::env::var_os("ALICE_SDF_DIAG_POLL_LOG").is_some();
    #[allow(clippy::disallowed_methods)]
    let pipe = |entry_point: &str| {
        let t0 = std::time::Instant::now();
        if timed {
            eprintln!("STEP pipeline {entry_point} start");
        }
        diag_phase(&format!("pipeline {entry_point} start"));
        let p = context
            .device()
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(pl),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        if timed {
            eprintln!(
                "STEP pipeline {entry_point} ms={}",
                t0.elapsed().as_millis()
            );
        }
        diag_phase(&format!("pipeline {entry_point} done"));
        p
    };
    Ok((pipe("eval_main"), pipe("march_main")))
}

type Programs = (
    GpuContext,
    wgpu::BindGroupLayout,
    wgpu::ComputePipeline,
    wgpu::ComputePipeline,
    std::sync::Arc<std::sync::Mutex<()>>,
);

/// The context, layout, program pair and error-scope lock a field is built on: its own device (`isolated`, and always
/// on wasm), or the process's shared device with the program compiled once per text. A shared device that a read
/// abandoned or that the driver lost is dropped from the cache and replaced through [`sheet_context`], which refuses
/// while abandoned work still runs; that refusal names the first field that lost a device.
fn programs_for(source: &str, isolated: bool) -> Result<Programs, GpuError> {
    if isolated || cfg!(target_arch = "wasm32") {
        let context = sheet_context("ALICE-SDF sheet field (isolated)")?;
        let (layout, pl) = sheet_layouts(context.device());
        let scope = std::sync::Arc::new(std::sync::Mutex::new(()));
        let (eval, march) = compile_programs(&context, &pl, source, &scope)?;
        return Ok((context, layout, eval, march, scope));
    }
    let mut shared = lock_recovering(&SHARED_SHEET_GPU, "the shared sheet field program cache");
    let lost = crate::gpu_context::device_lost_in_process();
    if shared
        .get(source)
        .is_some_and(|s| s.context().is_abandoned() || lost)
    {
        shared.remove(source);
    }
    if !shared.contains_key(source) {
        let context = sheet_context("ALICE-SDF sheet field (shared)").map_err(|e| match e {
            GpuError::DeviceCreation(m) => {
                GpuError::DeviceCreation(format!("{m}{}", first_loss_note()))
            }
            other => other,
        })?;
        let (layout, pipeline_layout) = sheet_layouts(context.device());
        let scope = std::sync::Arc::new(std::sync::Mutex::new(()));
        let (eval, march) = compile_programs(&context, &pipeline_layout, source, &scope)?;
        #[cfg(test)]
        {
            let mut c = lock_recovering(&SHARED_COMPILES, "the compile counts");
            *c.get_or_insert_with(std::collections::BTreeMap::new)
                .entry(source.to_string())
                .or_insert(0) += 1;
        }
        shared.insert(
            source.to_string(),
            context.hold(SharedSheetResources {
                layout,
                eval,
                march,
                scope,
            }),
        );
    }
    let s = shared
        .get(source)
        .ok_or_else(|| GpuError::DeviceCreation("the shared sheet field device".to_string()))?;
    // wip branch only: ALICE_SDF_DIAG_COMPILE_PER_FIELD compiles a fresh pipeline pair (and layouts) per field
    if std::env::var_os("ALICE_SDF_DIAG_COMPILE_PER_FIELD").is_some() {
        let (layout, pl) = sheet_layouts(s.context().device());
        let (eval, march) = compile_programs(s.context(), &pl, source, &s.scope)?;
        let fresh = (s.context().clone(), layout, eval, march, s.scope.clone());
        drop(shared);
        return Ok(fresh);
    }
    let out = (
        s.context().clone(),
        s.layout.clone(),
        s.eval.clone(),
        s.march.clone(),
        s.scope.clone(),
    );
    // wip branch only: drop the cache entry so the device lives only as long as its field (the per-field lifetime)
    if std::env::var_os("ALICE_SDF_DIAG_DROP_SHARED").is_some() {
        shared.remove(source);
    }
    drop(shared);
    Ok(out)
}

impl GpuSheetField {
    /// Upload `field` and build the pipelines.
    pub fn new(field: &SheetField) -> Result<Self, GpuError> {
        Self::new_with_mode(field, field.root_mode())
    }

    /// [`Self::new`] for `mode` whatever the field's own. The GPU program runs the cell walk only; any other mode
    /// (the CPU's fixed-step reference) is refused, never run as something else.
    pub fn new_with_mode(field: &SheetField, mode: super::RootMode) -> Result<Self, GpuError> {
        if mode != super::RootMode::CellWalk {
            return Err(GpuError::InvalidFormat(format!(
                "the GPU sheet march runs the cell walk only, not {mode:?}"
            )));
        }
        let g = Self::build(field, &|src| src)?;
        let rows = adapter_speeds()?;
        let row = adapter_speed_row(&rows, g.context().adapter_info())?;
        check_admission(row, DISPATCH_WAIT)?;
        if let Ok(mut c) = g.control.lock() {
            c.ns_per_tick = row.ns_per_tick;
            c.speed_source = row.source.clone();
        }
        Ok(g)
    }

    /// [`Self::new`] on a device of its own, outside the process's shared device and program cache: for a caller
    /// that sets per-device state (a wait bound that may abandon the device, a dispatch the device refuses), so that
    /// state cannot reach any other field.
    pub fn new_isolated(field: &SheetField) -> Result<Self, GpuError> {
        let g = Self::build_on(field, &|src| src, true)?;
        let rows = adapter_speeds()?;
        let row = adapter_speed_row(&rows, g.context().adapter_info())?;
        check_admission(row, DISPATCH_WAIT)?;
        if let Ok(mut c) = g.control.lock() {
            c.ns_per_tick = row.ns_per_tick;
            c.speed_source = row.source.clone();
        }
        Ok(g)
    }

    /// [`Self::new`] on a device whose march time per work tick is `ns_per_tick` in place of the speed table's (a
    /// test gives it to stand for a slower or faster device): refused by [`check_device_speed`] against
    /// [`DISPATCH_WAIT`]. The work budget is [`MARCH_WORK_BUDGET`] whatever the speed.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    // ALLOW-UNWIRED: test hook compiled only with the test-hooks feature, called by the sheet field tests
    pub fn new_with_ns_per_tick(field: &SheetField, ns_per_tick: f64) -> Result<Self, GpuError> {
        check_device_speed(ns_per_tick, DISPATCH_WAIT)?;
        let g = Self::build(field, &|src| src)?;
        if let Ok(mut c) = g.control.lock() {
            c.ns_per_tick = ns_per_tick;
        }
        Ok(g)
    }

    /// Whether this field's device was abandoned by a read that went over its wait (the device is then not used again).
    #[must_use]
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    // ALLOW-UNWIRED: test hook compiled only with the test-hooks feature, called by the sheet field tests
    pub fn device_abandoned(&self) -> bool {
        self.context().is_abandoned()
    }

    /// The march time per work tick this field's device was admitted with (see [`check_device_speed`]).
    #[must_use]
    #[cfg(feature = "test-hooks")]
    // ALLOW-UNWIRED: test hook compiled only with the test-hooks feature, called by the sheet field tests
    pub fn ns_per_tick(&self) -> f64 {
        self.control.lock().map_or(f64::NAN, |c| c.ns_per_tick)
    }

    /// [`Self::new`] with the march shader's text passed through `edit` first (the module's tests use it to break
    /// one property of the shader on purpose).
    fn build(field: &SheetField, edit: &dyn Fn(String) -> String) -> Result<Self, GpuError> {
        Self::build_on(field, edit, false)
    }

    /// [`Self::build`] on a device of its own (`isolated`), or on the process's shared device and program cache.
    fn build_on(
        field: &SheetField,
        edit: &dyn Fn(String) -> String,
        isolated: bool,
    ) -> Result<Self, GpuError> {
        // wip branch only: ALICE_SDF_DIAG_FORCE_ISOLATED builds every field on a device of its own
        let isolated = isolated || std::env::var_os("ALICE_SDF_DIAG_FORCE_ISOLATED").is_some();
        let mut sheets = Vec::new();
        let mut levels = Vec::new();
        let (mut index, mut rows, mut qbytes, mut scoff) = (
            Vec::<i32>::new(),
            Vec::<i32>::new(),
            Vec::<u8>::new(),
            Vec::<f32>::new(),
        );
        let mut bands = Vec::<u32>::new();
        // the kink blocks ([`super::kink`]), appended to the index table last; a sheet's block offset is relative to
        // the kink table until the table's base is known, NONE when the sheet has none
        let mut kinks = Vec::<u32>::new();
        // an empty field has no sheet or level record to bind (a binding smaller than one record fails at dispatch):
        // refused here, typed, before any device work; the CPU answers it (every ray a miss)
        if field.sheets.is_empty() {
            return Err(GpuError::InvalidFormat(
                "sheet field: no sheets to upload (march an empty field on the CPU: every ray misses)".into(),
            ));
        }
        if field.sheets.len() > MAX_FIELD_SHEETS as usize {
            return Err(GpuError::InvalidFormat(format!(
                "sheet field: {} sheets, over the upload's MAX_FIELD_SHEETS {MAX_FIELD_SHEETS}",
                field.sheets.len()
            )));
        }
        for (i, sh) in field.sheets.iter().enumerate() {
            sh.validate()
                .map_err(|e| GpuError::InvalidFormat(format!("sheet field: sheet {i}: {e}")))?;
            if sh.levels.len() > MAX_SHEET_LEVELS as usize {
                return Err(GpuError::InvalidFormat(format!(
                    "sheet field: a sheet with {} levels, over MAX_SHEET_LEVELS {MAX_SHEET_LEVELS}",
                    sh.levels.len()
                )));
            }
            if let Some(ks) = &sh.kink {
                let (t, g) = ks.max_cell_refs();
                if t > MAX_KINK_CELL_TRIS || g > MAX_KINK_CELL_SEGS {
                    return Err(GpuError::InvalidFormat(format!(
                        "sheet field: a kink cell with {t} triangles and {g} segments, over MAX_KINK_CELL_TRIS \
                         {MAX_KINK_CELL_TRIS} / MAX_KINK_CELL_SEGS {MAX_KINK_CELL_SEGS}"
                    )));
                }
            }
            let kink_at = match &sh.kink {
                None => u32::MAX,
                Some(ks) => {
                    let block = ks
                        .gpu_block()
                        .map_err(|e| GpuError::InvalidFormat(format!("sheet field: {e}")))?;
                    // the shader adds the block's own offsets to its start: the end must stay a u32 offset
                    let at = u32::try_from(kinks.len())
                        .ok()
                        .filter(|&at| u32::try_from(u64::from(at) + block.len() as u64).is_ok())
                        .ok_or_else(|| {
                            GpuError::InvalidFormat(format!(
                                "sheet field: kink blocks of {} + {} words, over u32 offsets",
                                kinks.len(),
                                block.len()
                            ))
                        })?;
                    kinks.extend(block);
                    at
                }
            };
            sheets.push(SheetInfo {
                lo: sh.lo.to_array(),
                hc: sh.hc,
                hi: sh.hi.to_array(),
                level_start: levels.len() as u32,
                level_count: sh.levels.len() as u32,
                _pad: [kink_at, 0, 0],
            });
            for lv in &sh.levels {
                if !matches!(lv.channels.len(), 2 | 4 | 7) {
                    return Err(GpuError::InvalidFormat(format!(
                        "sheet field level with {} channels",
                        lv.channels.len()
                    )));
                }
                let mut li = LevelInfo {
                    lo: lv.lo.to_array(),
                    h: lv.h,
                    nb: lv.nb,
                    index_off: index.len() as u32,
                    nch: lv.channels.len() as u32,
                    band_off: bands.len() as u32,
                    _pad: [0; 2],
                    rows_off: [0; 8],
                    q_off: [0; 8],
                    sc_off: [0; 8],
                    nodes: [0; 8],
                    st_off: [0; 8],
                };
                bands.extend_from_slice(&lv.band);
                index.extend_from_slice(&lv.index);
                for (c, ch) in lv.channels.iter().enumerate() {
                    li.rows_off[c] = rows.len() as u32;
                    rows.extend_from_slice(&ch.rows);
                    li.q_off[c] = qbytes.len() as u32;
                    li.nodes[c] = ch.nodes;
                    li.st_off[c] = bands.len() as u32;
                    bands.extend_from_slice(&ch.starts);
                    debug_assert!(
                        ch.nodes == super::BAND
                            || ch.q.len() == ch.scale.len() * (ch.nodes as usize).pow(3)
                    );
                    qbytes.extend_from_slice(&ch.q);
                    li.sc_off[c] = (scoff.len() / 2) as u32;
                    for (s, o) in ch.scale.iter().zip(&ch.offset) {
                        scoff.push(*s);
                        scoff.push(*o);
                    }
                }
                levels.push(li);
            }
        }
        while qbytes.len() % 4 != 0 {
            qbytes.push(0);
        }
        // the merged u32 table: brick indices, channel rows, BVH nodes, leaf entries, parent links
        let bvh = field.index();
        let mut ix: Vec<u32> = Vec::with_capacity(
            index.len()
                + rows.len()
                + bvh.nodes.len()
                + bvh.leaf_entries.len()
                + bvh.parents.len()
                + bands.len()
                + kinks.len(),
        );
        let base = |v: &Vec<u32>| v.len() as u32;
        let b_index = base(&ix);
        ix.extend(index.iter().map(|&x| x as u32));
        let b_rows = base(&ix);
        ix.extend(rows.iter().map(|&x| x as u32));
        let b_bn = base(&ix);
        ix.extend_from_slice(&bvh.nodes);
        let b_bl = base(&ix);
        ix.extend_from_slice(&bvh.leaf_entries);
        let b_bp = base(&ix);
        ix.extend_from_slice(&bvh.parents);
        let b_band = base(&ix);
        ix.extend_from_slice(&bands);
        let b_kink = base(&ix);
        ix.extend_from_slice(&kinks);
        for si in &mut sheets {
            if si._pad[0] != u32::MAX {
                si._pad[0] += b_kink;
            }
        }
        let bases = Bases {
            band: b_band,
            index: b_index,
            rows: b_rows,
            bn: b_bn,
            bl: b_bl,
            bp: b_bp,
            bn_len: bvh.nodes.len() as u32,
        };
        let max_live = max_live_for(live_bound(field))?;
        let source = edit(march_shader_margin(max_live, field.step_margin()));
        let (context, layout, eval_pipeline, march_pipeline, scope) =
            programs_for(&source, isolated)?;
        let device = context.device();
        let max = u64::from(device.limits().max_storage_buffer_binding_size);
        for (name, len) in [
            ("bytes", qbytes.len()),
            ("index table", ix.len() * 4),
            ("scale-offset", scoff.len() * 4),
        ] {
            if len as u64 > max {
                return Err(GpuError::InvalidFormat(format!(
                    "sheet field {name} buffer {len} B exceeds the device limit {max} B"
                )));
            }
        }
        let b_sheets = storage_init(device, "sheet field sheets", bytemuck::cast_slice(&sheets));
        let b_levels = storage_init(device, "sheet field levels", bytemuck::cast_slice(&levels));
        let b_ix = storage_init(device, "sheet field index table", bytemuck::cast_slice(&ix));
        let b_q = storage_init(device, "sheet field bytes", &qbytes);
        let b_sc = storage_init(
            device,
            "sheet field scale-offset",
            bytemuck::cast_slice(&scoff),
        );
        let resources = SheetFieldResources {
            n_sheets: sheets.len() as u32,
            rule: u32::from(field.rule == ValidRule::CellV1),
            sheets: b_sheets,
            levels: b_levels,
            ix: b_ix,
            qwords: b_q,
            scoff: b_sc,
            bases,
            eval_pipeline,
            march_pipeline,
            layout,
            scope,
            max_live,
            scratch_per_ray: if source.contains(SCRATCH_DECL) {
                SCRATCH_REGIONS * max_live
            } else {
                0
            },
            control: std::sync::Mutex::new(DispatchControl {
                next: FIRST_DISPATCH,
                target: DISPATCH_TARGET,
                wait: DISPATCH_WAIT,
                work_budget: MARCH_WORK_BUDGET,
                slice_steps: 0,
                speed_source: SpeedSource::default(),
                max_slices: MAX_MARCH_SLICES,
                ns_per_tick: f64::NAN,
                spread_block: SPREAD_BLOCK,
                stats: MarchStats::default(),
                #[cfg(test)]
                cut: (0, 0),
                #[cfg(test)]
                scratch_fill: 0,
                #[cfg(test)]
                raw_out: Vec::new(),
            }),
            marker: std::sync::atomic::AtomicU32::new(0),
        };
        // wip branch only: ALICE_SDF_DIAG_SHARED_WAIT sets the wait limit on the shared path too
        if isolated || std::env::var_os("ALICE_SDF_DIAG_SHARED_WAIT").is_some() {
            context.set_wait_limit(DISPATCH_WAIT);
        }
        Ok(context.hold(resources))
    }

    fn uniforms(&self, count: u32, steps: u32, dir: Vec3, tmax: f32) -> Uniforms {
        let b = self.bases;
        Uniforms {
            n_sheets: self.n_sheets,
            rule: self.rule,
            count,
            steps,
            dir: dir.to_array(),
            tmax,
            index_base: b.index,
            rows_base: b.rows,
            bn_base: b.bn,
            bl_base: b.bl,
            bp_base: b.bp,
            bn_len: b.bn_len,
            band_base: b.band,
            work_budget: self
                .control
                .lock()
                .map_or(MARCH_WORK_BUDGET, |c| c.work_budget),
            bn_visits: 3 * (b.bn_len / 8) + 1,
            slice_steps: self.control.lock().map_or(0, |c| c.slice_steps),
            _pad: [0; 2],
        }
    }

    fn run(
        &self,
        pipeline: &wgpu::ComputePipeline,
        input: &[[f32; 4]],
        out_vec4s: usize,
        u: Uniforms,
    ) -> Result<Vec<[f32; 4]>, GpuError> {
        self.run_groups(pipeline, input, out_vec4s, u, None)
    }

    /// [`Self::run`] with the workgroup count taken as given when `groups` is set (only the module's tests
    /// do that, to make the device refuse a dispatch past the size check).
    fn run_groups(
        &self,
        pipeline: &wgpu::ComputePipeline,
        input: &[[f32; 4]],
        out_vec4s: usize,
        u: Uniforms,
        groups: Option<u32>,
    ) -> Result<Vec<[f32; 4]>, GpuError> {
        let (out, unwritten) = self.run_groups_raw(pipeline, input, out_vec4s, u, groups)?;
        if let Some(&first) = unwritten.first() {
            return Err(GpuError::BufferMapping(format!(
                "the sheet field dispatch left {} of {} results unwritten (first {first}): its output is not read",
                unwritten.len(),
                u.count
            )));
        }
        Ok(out)
    }

    /// [`Self::run_groups`] returning, with the output, the results the dispatch did not write at all (their first
    /// vec4 still holds [`NOT_WRITTEN`]); the caller decides what to do with them.
    fn run_groups_raw(
        &self,
        pipeline: &wgpu::ComputePipeline,
        input: &[[f32; 4]],
        out_vec4s: usize,
        u: Uniforms,
        groups: Option<u32>,
    ) -> Result<(Vec<[f32; 4]>, Vec<usize>), GpuError> {
        // a dispatch of this field that did not return may still be running: no more work goes to this device
        if self.context().is_abandoned() {
            return Err(GpuError::BufferMapping(
                "an earlier dispatch of this sheet field did not finish: it is not usable, create another".to_string(),
            ));
        }
        let device = self.context().device();
        let queue = self.context().queue();
        // the results read: one per item (`u.count`; the march passes two input vec4s a ray, the evaluation one a point)
        let items = u.count as usize;
        let n = items.max(1);
        // a dispatch over the device's workgroups per dimension is invalid: the submit is dropped and the output
        // would be read unwritten, so it is refused here
        let limit = device.limits().max_compute_workgroups_per_dimension;
        if groups.is_none() && (n as u64).div_ceil(u64::from(WG)) > u64::from(limit) {
            return Err(GpuError::DispatchTooLarge {
                points: n,
                workgroup_size: WG,
                limit,
            });
        }
        // the march's list scratch (scratch form only): one slice of `scratch_per_ray` words a ray of this dispatch, then
        // the guard words; a binding over the device's limits is refused here, before any device work
        let march = std::ptr::from_ref(pipeline) == std::ptr::from_ref(&self.march_pipeline);
        let scratch_words = if march && self.scratch_per_ray > 0 {
            n * self.scratch_per_ray as usize + SCRATCH_GUARD_WORDS
        } else {
            0
        };
        let scratch_bytes = (scratch_words * 4) as u64;
        let scratch_limit = u64::from(device.limits().max_storage_buffer_binding_size)
            .min(device.limits().max_buffer_size);
        if scratch_bytes > scratch_limit {
            return Err(GpuError::InvalidFormat(format!(
                "sheet field march: list scratch of {n} rays ({scratch_bytes} B) exceeds the device's binding limit \
                 {scratch_limit} B"
            )));
        }
        // a validation error (an invalid dispatch, buffer or binding) goes to this scope and becomes an error, instead
        // of the uncaptured-error handler (a panic by default, or nothing when a handler swallows it)
        let scope = lock_recovering(&self.scope, "the device's error-scope lock");
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let b_u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sheet field uniforms"),
            contents: bytemuck::cast_slice(&[u]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let b_in = storage_init(device, "sheet field input", bytemuck::cast_slice(input));
        let out_bytes = (n * out_vec4s * 16) as u64;
        // every output word starts as NOT_WRITTEN (a NaN no arithmetic produces): a zeroed slot would decode as a
        // miss at t 0, so a result the dispatch did not write could pass as an answer; it is refused below instead
        let b_out = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sheet field output"),
            contents: bytemuck::cast_slice(&vec![NOT_WRITTEN; n * out_vec4s * 4]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        // the staging buffer ends with a marker the same submit writes after the dispatch: a submit the device drops
        // (a validation error is reported only to the uncaptured-error handler) leaves it zero, and the read is refused
        let b_scratch = if scratch_words == 0 {
            storage_rw(device, "sheet field list scratch (unused)", &[0u32; 4])
        } else {
            #[cfg(test)]
            let fill = self.control.lock().map_or(0, |c| c.scratch_fill);
            #[cfg(not(test))]
            let fill = 0u32;
            let mut words = vec![fill; scratch_words];
            words[scratch_words - SCRATCH_GUARD_WORDS..].fill(SCRATCH_GUARD);
            storage_rw(device, "sheet field list scratch", &words)
        };
        let guard_off = scratch_bytes.saturating_sub((SCRATCH_GUARD_WORDS * 4) as u64);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sheet field staging"),
            size: out_bytes + 16 + (SCRATCH_GUARD_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sheet field"),
            layout: &self.layout,
            entries: &[
                bind(0, &b_u),
                bind(1, &self.sheets),
                bind(2, &self.levels),
                bind(3, &self.ix),
                bind(4, &self.qwords),
                bind(5, &self.scoff),
                bind(6, &b_in),
                bind(7, &b_out),
                bind(8, &b_scratch),
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sheet field"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sheet field"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups.unwrap_or_else(|| (n as u32).div_ceil(WG)), 1, 1);
        }
        enc.copy_buffer_to_buffer(&b_out, 0, &staging, 0, out_bytes);
        let nonce = self
            .marker
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .wrapping_add(1)
            .max(1);
        let b_mark = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sheet field dispatch marker"),
            contents: bytemuck::cast_slice(&[nonce, 0u32, 0, 0]),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        enc.copy_buffer_to_buffer(&b_mark, 0, &staging, out_bytes, 16);
        if scratch_words > 0 {
            enc.copy_buffer_to_buffer(
                &b_scratch,
                guard_off,
                &staging,
                out_bytes + 16,
                (SCRATCH_GUARD_WORDS * 4) as u64,
            );
        }
        // the GPU's writes -> the CPU's read of the mapped staging buffer (see GpuContext::before_host_read)
        self.context().before_host_read(&mut enc);
        let dispatch = DIAG_DISPATCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        diag_phase(&format!("submit d={dispatch} start"));
        queue.submit(std::iter::once(enc.finish()));
        diag_phase(&format!("submit d={dispatch} done"));
        #[cfg(not(target_arch = "wasm32"))]
        let refused = pollster::block_on(device.pop_error_scope());
        diag_phase(&format!("scope d={dispatch} popped"));
        #[cfg(target_arch = "wasm32")]
        let refused: Option<wgpu::Error> = {
            drop(device.pop_error_scope());
            None
        };
        drop(scope);
        if let Some(e) = refused {
            return Err(GpuError::BufferMapping(format!(
                "the sheet field dispatch was refused by the device: {e}"
            )));
        }
        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        diag_phase(&format!("poll d={dispatch} start"));
        #[cfg(not(target_arch = "wasm32"))]
        let waited = {
            let limit = self.control.lock().map_or(DISPATCH_WAIT, |c| c.wait);
            self.context().wait_for_mapping_within(&receiver, limit)
        };
        #[cfg(target_arch = "wasm32")]
        let waited = self.context().wait_for_mapping(&receiver);
        diag_phase(&format!("poll d={dispatch} done ok={}", waited.is_ok()));
        if let Err(e) = waited {
            if self.context().is_abandoned() {
                note_first_loss();
                let limit_ms = self.control.lock().map_or(0, |c| c.wait.as_millis() as u64);
                return Err(GpuError::DispatchDidNotFinish {
                    rays: items,
                    limit_ms,
                });
            }
            return Err(e);
        }
        let (out, found, guard) = {
            let mapped = slice.get_mapped_range();
            let data: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
            let found = data[n * out_vec4s][0].to_bits();
            let guard = data[n * out_vec4s + 1].map(f32::to_bits);
            (data[..items * out_vec4s].to_vec(), found, guard)
        };
        staging.unmap();
        if found != nonce {
            return Err(GpuError::BufferMapping(format!(
                "the sheet field dispatch did not run (marker {found}, expected {nonce}): its output is not read"
            )));
        }
        if scratch_words > 0 && guard != [SCRATCH_GUARD; SCRATCH_GUARD_WORDS] {
            return Err(GpuError::BufferMapping(format!(
                "the sheet field march wrote past its list scratch (guard words {guard:08x?}): its output is not read"
            )));
        }
        #[cfg(test)]
        if march {
            if let Ok(mut c) = self.control.lock() {
                c.raw_out
                    .push(out.iter().flat_map(|v| v.map(f32::to_bits)).collect());
            }
        }
        // the first vec4 of each result is written by every path of both kernels (eval and march, overflow included)
        let unwritten: Vec<usize> = (0..items)
            .filter(|&k| {
                out[k * out_vec4s]
                    .iter()
                    .any(|w| w.to_bits() == NOT_WRITTEN)
            })
            .collect();
        Ok((out, unwritten))
    }

    /// The dispatch sizes, their times and the per-ray work of the last march call.
    #[must_use]
    pub fn last_march_stats(&self) -> MarchStats {
        self.control
            .lock()
            .map(|c| c.stats.clone())
            .unwrap_or_default()
    }

    /// Another target duration for one march dispatch (sizes adapt toward it).
    pub fn set_dispatch_target(&self, target: std::time::Duration) {
        if let Ok(mut c) = self.control.lock() {
            c.target = target;
        }
    }

    /// Another wait bound for one dispatch; over it, the read is a [`GpuError::DispatchDidNotFinish`] and the
    /// device is not used again.
    pub fn set_dispatch_wait(&self, wait: std::time::Duration) {
        if let Ok(mut c) = self.control.lock() {
            c.wait = wait;
        }
        // a native read takes the limit from this field's control; the context's own limit (one per device, shared)
        // is left alone, so one field cannot change another's (wasm reads through the context's limit, and has no
        // shared device: every wasm field is built isolated)
        #[cfg(target_arch = "wasm32")]
        self.context().set_wait_limit(wait);
    }

    /// Test only: every march dispatch stops each ray at the step boundary after `steps` steps (0 = no such stop, the
    /// production setting), so a ray is continued after every `steps` steps.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    // ALLOW-UNWIRED: test hook compiled only with the test-hooks feature, called by the sheet field tests
    pub fn set_slice_steps(&self, steps: u32) {
        if let Ok(mut c) = self.control.lock() {
            c.slice_steps = steps;
        }
    }

    /// Test only: another limit on the dispatches one ray is marched in (see [`MAX_MARCH_SLICES`]; at least 1).
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    // ALLOW-UNWIRED: test hook compiled only with the test-hooks feature, called by the sheet field tests
    pub fn set_max_march_slices(&self, slices: u32) {
        if let Ok(mut c) = self.control.lock() {
            c.max_slices = slices.max(1);
        }
    }

    /// Another block size of the march order (see [`SPREAD_BLOCK`]; 0 = contiguous).
    pub fn set_spread_block(&self, block: usize) {
        if let Ok(mut c) = self.control.lock() {
            c.spread_block = block;
        }
    }

    /// Another per-ray work budget (see [`MARCH_WORK_BUDGET`]), at most [`MARCH_WORK_BUDGET`] (the kernel's ceiling is
    /// stated for it).
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidFormat`] for a budget over [`MARCH_WORK_BUDGET`].
    pub fn set_work_budget(&self, budget: u32) -> Result<(), GpuError> {
        if u64::from(budget) > u64::from(MARCH_WORK_BUDGET) {
            return Err(GpuError::InvalidFormat(format!(
                "sheet field march: work budget {budget} over MARCH_WORK_BUDGET {MARCH_WORK_BUDGET}"
            )));
        }
        if let Ok(mut c) = self.control.lock() {
            c.work_budget = budget;
        }
        Ok(())
    }

    /// [`Self::set_work_budget`] up to [`MARCH_WORK_BUDGET_CAP`], for a test that counts the work of rays the default
    /// budget leaves undecided. The device must still run one ray at `budget` within a third of the field's wait bound
    /// (raise it first with [`Self::set_dispatch_wait`]): the same rule as [`check_device_speed`], at this budget.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidFormat`] for a budget over [`MARCH_WORK_BUDGET_CAP`] or a field whose device speed was not
    /// measured; [`GpuError::DeviceTooSlow`] when one ray at `budget` does not fit the wait bound.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    // ALLOW-UNWIRED: test hook compiled only with the test-hooks feature, called by the sheet field tests
    pub fn set_work_budget_up_to_cap(&self, budget: u32) -> Result<(), GpuError> {
        if budget > MARCH_WORK_BUDGET_CAP {
            return Err(GpuError::InvalidFormat(format!(
                "sheet field march: work budget {budget} over MARCH_WORK_BUDGET_CAP {MARCH_WORK_BUDGET_CAP}"
            )));
        }
        let (ns, wait) = self
            .control
            .lock()
            .map(|c| (c.ns_per_tick, c.wait))
            .map_err(|_| {
                GpuError::InvalidFormat("sheet field march: control lock poisoned".into())
            })?;
        check_device_speed_at(ns, wait, budget)?;
        if let Ok(mut c) = self.control.lock() {
            c.work_budget = budget;
        }
        Ok(())
    }

    /// The per-ray list size this field's march was compiled with ([`max_live_for`] of [`live_bound`]).
    #[must_use]
    pub fn max_live(&self) -> u32 {
        self.max_live
    }

    /// The union value at each point.
    pub fn eval_batch(&self, points: &[Vec3]) -> Result<Vec<GpuSample>, GpuError> {
        if points.is_empty() {
            return Ok(Vec::new());
        }
        let input: Vec<[f32; 4]> = points.iter().map(|p| [p.x, p.y, p.z, 0.0]).collect();
        let out = self.run(
            &self.eval_pipeline,
            &input,
            1,
            self.uniforms(points.len() as u32, 0, Vec3::ZERO, 0.0),
        )?;
        if let Some(i) = out.iter().position(|o| o[2] == 2.0) {
            return Err(unfinished_walk(i));
        }
        if let Some(i) = out.iter().position(|o| o[2] == 3.0) {
            return Err(GpuError::InvalidFormat(format!(
                "sheet field: the evaluation of point {i} ran over the work budget"
            )));
        }
        Ok(out
            .iter()
            .map(|o| GpuSample {
                f: o[0],
                g: o[1],
                masked: o[2] != 0.0,
            })
            .collect())
    }

    /// [`Self::march_batch`] with the budget from [`super::decided_steps`]: every result is a hit or a miss.
    pub fn march_batch_decided(
        &self,
        origins: &[Vec3],
        dir: Vec3,
        tmax: f32,
    ) -> Result<Vec<MarchResult>, GpuError> {
        let steps =
            super::decided_steps(tmax).map_err(|e| GpuError::InvalidFormat(e.to_string()))?;
        self.march_batch(origins, dir, tmax, steps)
    }

    /// March rays from `origins` along the unit `dir` up to `tmax` with at most `steps` steps.
    ///
    /// The rays go to the GPU in dispatches whose size follows the measured time of the previous one (see
    /// [`DISPATCH_TARGET`] and [`next_dispatch`]); the results do not depend on the sizes. A ray that runs out of its
    /// slice ([`MARCH_WORK_BUDGET`]) after completing a step is continued in a later dispatch from its last completed
    /// step, with the result of a march in one dispatch: one call may issue several dispatches for the same rays,
    /// so its wall time is up to [`MAX_MARCH_SLICES`] times the dispatch wait bound, not one wait. A dispatch that
    /// does not return within the wait bound is a [`GpuError::DispatchDidNotFinish`]. The sizes, times, slices and
    /// per-ray work are in [`Self::last_march_stats`].
    pub fn march_batch(
        &self,
        origins: &[Vec3],
        dir: Vec3,
        tmax: f32,
        steps: u32,
    ) -> Result<Vec<MarchResult>, GpuError> {
        if steps > MAX_MARCH_STEPS {
            return Err(GpuError::InvalidFormat(format!(
                "sheet field march: {steps} steps, over MAX_MARCH_STEPS {MAX_MARCH_STEPS}"
            )));
        }
        if origins.is_empty() {
            return Ok(Vec::new());
        }
        let (target, budget, max_slices) = self
            .control
            .lock()
            .map(|c| (c.target, c.work_budget, c.max_slices))
            .map_err(|_| GpuError::InvalidFormat("sheet field dispatch control poisoned".into()))?;
        let n = origins.len();
        let mut stats = MarchStats {
            speed_source: self
                .control
                .lock()
                .map(|c| c.speed_source.clone())
                .unwrap_or_default(),
            ray_slices: vec![0; n],
            ray_work: vec![0; n],
            ray_discarded: vec![0; n],
            ..MarchStats::default()
        };
        let block = self.control.lock().map_or(SPREAD_BLOCK, |c| c.spread_block);
        let order = spread_blocks(n, block);
        let mut res = vec![MarchResult::Miss; n];
        // each ray's state at its last completed step boundary (all zero for a fresh ray)
        let mut state = vec![RayState::default(); n];
        let mut at = 0;
        while at < n {
            let limits = self.context().device().limits();
            let most = dispatch_cap(
                limits.max_compute_workgroups_per_dimension,
                u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size),
            );
            let size = self
                .control
                .lock()
                .map(|c| c.next)
                .unwrap_or(FIRST_DISPATCH)
                .max(MIN_DISPATCH)
                .min(most)
                .min(n - at);
            let mut pending: Vec<usize> = order[at..at + size].to_vec();
            let mut piece_size = size;
            let mut round = 0u32;
            loop {
                let mut left = Vec::new();
                let mut cont = Vec::new();
                for piece in pending.chunks(piece_size) {
                    let part: Vec<Vec3> = piece.iter().map(|&i| origins[i]).collect();
                    #[allow(
                        clippy::disallowed_methods,
                        reason = "dispatch sizes follow the measured time of the last dispatch; the results do not depend on it (each ray is marched whole in one dispatch)"
                    )]
                    let t0 = std::time::Instant::now();
                    stats.dispatch_round.push(round);
                    stats
                        .dispatch_resume
                        .push(piece.iter().any(|&i| state[i].step > 0));
                    let (unwritten, continued) = self.march_dispatch(
                        &part, piece, dir, tmax, steps, budget, max_slices, &mut res, &mut state,
                        &mut stats,
                    )?;
                    stats.resumed_rays += continued.len() as u64;
                    cont.extend(continued);
                    #[allow(
                        clippy::disallowed_methods,
                        reason = "dispatch sizes follow the measured time of the last dispatch; the results do not depend on it (each ray is marched whole in one dispatch)"
                    )]
                    let secs = t0.elapsed().as_secs_f64();
                    stats.dispatches.push((piece.len(), secs));
                    if round > 0 {
                        stats.smallest_reissue = if stats.smallest_reissue == 0 {
                            piece.len()
                        } else {
                            stats.smallest_reissue.min(piece.len())
                        };
                    }
                    if let Ok(mut c) = self.control.lock() {
                        c.next = if unwritten.is_empty() {
                            next_dispatch(piece.len(), secs, target).min(most)
                        } else {
                            // a dispatch the device cut short: the next ones are at most half of it
                            (piece.len() / 2).max(MIN_DISPATCH).min(c.next)
                        };
                    }
                    if !unwritten.is_empty() {
                        stats.cut_dispatches += 1;
                        stats.reissued_rays += unwritten.len() as u64;
                        left.extend(unwritten);
                    }
                }
                if left.is_empty() {
                    if cont.is_empty() {
                        break;
                    }
                    // rays stopped at the end of their slice continue from their last completed step boundary; every
                    // continued slice completed at least one step, and MAX_MARCH_SLICES bounds the rounds
                    pending = cont;
                    continue;
                }
                round += 1;
                if round > MAX_REISSUE_ROUNDS {
                    self.store_stats(stats);
                    return Err(GpuError::DispatchLeftUnwritten {
                        unwritten: left.len(),
                        rays: size,
                        rounds: MAX_REISSUE_ROUNDS,
                    });
                }
                // the rays left unwritten go again, in dispatches half the size of the cut ones (never below one
                // workgroup)
                piece_size = (piece_size / 2).max(WG as usize);
                left.extend(cont);
                pending = left;
            }
            at += size;
        }
        self.store_stats(stats);
        Ok(res)
    }

    /// Keep `stats` as the last march's, printing its dispatch-wait ratio when [`DISPATCH_RATIO_LOG_VAR`] is set.
    fn store_stats(&self, stats: MarchStats) {
        if let Ok(mut c) = self.control.lock() {
            if std::env::var_os(DISPATCH_RATIO_LOG_VAR).is_some() {
                if let Some(line) = logged_ratio_line(&stats) {
                    eprintln!("{line}");
                }
            }
            c.stats = stats;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn march_dispatch(
        &self,
        origins: &[Vec3],
        index: &[usize],
        dir: Vec3,
        tmax: f32,
        steps: u32,
        budget: u32,
        max_slices: u32,
        res: &mut [MarchResult],
        state: &mut [RayState],
        stats: &mut MarchStats,
    ) -> Result<(Vec<usize>, Vec<usize>), GpuError> {
        // two vec4s a ray: its origin and the step it starts at, then t, tprev and the floor flag of that step (exact
        // floats; a fresh ray's are all zero)
        let mut input: Vec<[f32; 4]> = Vec::with_capacity(2 * origins.len());
        for (p, &i) in origins.iter().zip(index) {
            let s = state[i];
            input.push([p.x, p.y, p.z, s.step as f32]);
            input.push([s.t, s.tprev, if s.floor { 1.0 } else { 0.0 }, 0.0]);
        }
        #[cfg(test)]
        let groups = self.control.lock().ok().and_then(|mut c| {
            (c.cut.1 > 0).then(|| {
                c.cut.1 -= 1;
                c.cut.0
            })
        });
        #[cfg(not(test))]
        let groups = None;
        let (out, _) = self.run_groups_raw(
            &self.march_pipeline,
            &input,
            4,
            self.uniforms(origins.len() as u32, steps, dir, tmax),
            groups,
        )?;
        let (rows, rest) = out.as_chunks::<4>();
        debug_assert!(rest.is_empty(), "4 output words a ray");
        let mut unwritten = Vec::new();
        let mut continued = Vec::new();
        // this dispatch's march work, pushed as its `dispatch_work` row when the dispatch's results are all read (one row
        // a dispatch, in step with `dispatch_round` / `dispatch_resume`)
        let mut work_here = 0u64;
        for (j, r) in rows.iter().enumerate() {
            let i = index[j];
            // a ray's result is 4 stores (the overflow path only the first, and it is refused below): a ray with
            // any of its first vec4's words, or of the others' unless it overflowed, still NOT_WRITTEN was not
            // (fully) written by this dispatch and is issued again
            let poisoned = |v: &[f32; 4]| v.iter().any(|w| w.to_bits() == NOT_WRITTEN);
            let early = matches!(r[0][1] as i32, 3 | 5 | 6); // overflow, unsorted and an unfinished walk write only the first vec4
            if poisoned(&r[0]) || (!early && r[1..].iter().any(poisoned)) {
                unwritten.push(i);
                continue;
            }
            let kind = r[0][1] as i32;
            stats.ray_slices[i] += 1;
            if kind == 7 {
                // stopped at the end of its slice after completing a step: the work to that boundary is the ray's,
                // the partial step after it is redone from the boundary in a later dispatch
                // the kernel's counter includes a continued ray's recompute of its previous list (`base`), which is
                // not march work
                let (spent, base, kept) = (r[1][1].to_bits(), r[1][2].to_bits(), r[1][3].to_bits());
                work_here += u64::from(spent);
                stats.ray_work[i] += u64::from(kept.saturating_sub(base));
                stats.ray_discarded[i] += u64::from(spent.saturating_sub(kept));
                if stats.ray_slices[i] >= max_slices {
                    stats.over_slices += 1;
                    res[i] = MarchResult::Undecided;
                    continue;
                }
                state[i] = RayState {
                    t: r[0][0],
                    tprev: r[0][2],
                    step: r[0][3] as u32,
                    floor: r[1][0] != 0.0,
                };
                continued.push(i);
                continue;
            }
            let work = r[1][3].to_bits();
            // the base of a continued ray (its recompute) is in the third vec4's last word on every full path
            let base = if early { 0 } else { r[2][3].to_bits() };
            stats.ray_work[i] += u64::from(work.saturating_sub(base));
            work_here += u64::from(work);
            if work > stats.max_work || stats.max_work_ray.is_none() {
                stats.max_work = work;
                stats.max_work_ray = Some(i);
            }
            if u64::from(work) * 2 >= u64::from(budget) {
                stats.over_half_budget += 1;
            }
            if kind == 1 && r[0][3] != 0.0 {
                // an attribute the hit needed is outside its band: that attribute is None for this ray (as on the
                // CPU), counted, and the batch goes on
                stats.band_misses += 1;
            }
            res[i] = match kind {
                1 => MarchResult::Hit(Hit {
                    t: r[0][0],
                    sheet: r[0][2] as usize,
                    normal: Vec3::new(r[1][0], r[1][1], r[1][2]),
                    uv: (r[2][2] != 0.0).then_some([r[2][0], r[2][1]]),
                    attr_normal: (r[3][3] != 0.0).then(|| Vec3::new(r[3][0], r[3][1], r[3][2])),
                }),
                0 => MarchResult::Miss,
                2 => MarchResult::Undecided,
                6 => return Err(unfinished_walk(i)),
                5 => {
                    return Err(GpuError::InvalidFormat(format!(
                        "sheet field march: ray {i} met a live-sheet list that is not ascending (the crossing check pairs \
                         the two lists by a merge and would pair the wrong sheets)"
                    )))
                }
                4 => {
                    stats.over_budget += 1;
                    MarchResult::Undecided
                }
                _ => {
                    return Err(GpuError::InvalidFormat(format!(
                        "sheet field march: more than {} sheet boxes hold one point",
                        self.max_live
                    )))
                }
            };
        }
        stats.dispatch_work.push(work_here);
        Ok((unwritten, continued))
    }
}

/// A ray's march state at its last completed step boundary, passed to the dispatch that continues it: all zero for
/// a fresh ray. The previous live list is a function of `tprev` alone and is recomputed by the kernel.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct RayState {
    t: f32,
    tprev: f32,
    step: u32,
    floor: bool,
}

const SHADER: &str = r"
struct SheetInfo { lo: vec3<f32>, hc: f32, hi: vec3<f32>, level_start: u32, level_count: u32, p0: u32, p1: u32, p2: u32 };
struct LevelInfo { lo: vec3<f32>, h: f32, nb: vec3<u32>, index_off: u32, nch: u32, band_off: u32, p1: u32, p2: u32,
                   rows_off: array<vec4<u32>, 2>, q_off: array<vec4<u32>, 2>, sc_off: array<vec4<u32>, 2>,
                   nodes: array<vec4<u32>, 2>, st_off: array<vec4<u32>, 2> };
struct Uniforms { n_sheets: u32, rule: u32, count: u32, steps: u32, dir: vec3<f32>, tmax: f32,
                  index_base: u32, rows_base: u32, bn_base: u32, bl_base: u32, bp_base: u32, bn_len: u32, band_base: u32, work_budget: u32,
                  bn_visits: u32, slice_steps: u32, u_p1: u32, u_p2: u32 };
@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> SHEETS: array<SheetInfo>;
@group(0) @binding(2) var<storage, read> LEVELS: array<LevelInfo>;
@group(0) @binding(3) var<storage, read> IX: array<u32>;
@group(0) @binding(4) var<storage, read> QW: array<u32>;
@group(0) @binding(5) var<storage, read> SC: array<f32>;
@group(0) @binding(6) var<storage, read> INPUT: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> OUT: array<vec4<f32>>;
const LEAF: u32 = 0x80000000u;
const NONE: u32 = 0xffffffffu;

const BRICK: u32 = 8u;
const NODES: u32 = 9u;
const BRICK_NODES: u32 = 729u;
const BAND_WORDS: u32 = 23u;
const HALF_DIAG: f32 = 0.8660254;
const SQRT3: f32 = 1.7320508;
const JUMP_S: f32 = 0.02;
const MASKED_FLOOR: f32 = __MASKED_FLOOR__;
const MASKED_FLOOR_PER_H: f32 = __MASKED_FLOOR_PER_H__;
const MAX_LIVE: u32 = __MAX_LIVE__u;
const MAX_LEVELS: u32 = __MAX_LEVELS__u;
const MAX_CHANNELS: u32 = 8u;
const MAX_KINK_TRIS: u32 = __MAX_KINK_TRIS__u;
const MAX_KINK_SEGS: u32 = __MAX_KINK_SEGS__u;
const BVH_LEAF: u32 = __BVH_LEAF__u;
const MASK_WORDS: u32 = 16u;

// the invocation's work: one tick per loop iteration, whatever the loop; over U.work_budget every loop leaves at its
// next iteration and the result is refused (a march ray reports undecided, an evaluation is an error)
var<private> work: u32;
fn tick() -> bool {
    work = work + 1u;
    return work <= U.work_budget;
}

struct Sample { f: f32, g: f32, inside: bool, masked: bool, uv: vec2<f32>, has_uv: bool, s: f32, db: f32, db_step: f32, an: vec3<f32>, has_an: bool, band_miss: u32, lip: f32 };

fn qbyte(byte_index: u32) -> f32 {
    let w = QW[byte_index >> 2u];
    return f32((w >> ((byte_index & 3u) * 8u)) & 255u);
}

fn box_distance(p: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    return length(max(max(lo - p, p - hi), vec3<f32>(0.0)));
}

fn outside_bound(p: vec3<f32>, s: SheetInfo) -> f32 {
    return max(box_distance(p, s.lo, s.hi), 3.0 * s.hc);
}

// kink cells (the CPU sheet_field::kink): the exact d_b from the cell's triangles and rim segments. A sheet's block
// starts at SheetInfo.p0 in IX (NONE: no kink cells); layout in kink::gpu_layout.
fn kf(i: u32) -> f32 { return bitcast<f32>(IX[i]); }
fn kv(hdr: u32, v: u32) -> vec3<f32> { let b = hdr + IX[hdr + 4u] + 7u * v; return vec3<f32>(kf(b), kf(b + 1u), kf(b + 2u)); }

// closest point of triangle abc to p and its feature: xyz the point, w the feature (0 face, 1 + e edge e = ab, bc, ca,
// 4 + i corner i) (Ericson 5.1.5, line for line with the CPU closest_on_tri; a degenerate triangle by its edges)
fn k_closest(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec4<f32> {
    let ab = b - a;
    let ac = c - a;
    let cr = cross(ab, ac);
    if (dot(cr, cr) <= 0.0) {
        var best = vec4<f32>(a, 4.0);
        var bd = 1e30;
        for (var i = 0u; i < 3u; i = i + 1u) { if (!tick()) { break; }
            var x = a; var y = b;
            if (i == 1u) { x = b; y = c; }
            if (i == 2u) { x = c; y = a; }
            let e = y - x;
            let ee = dot(e, e);
            var t = 0.0;
            if (ee > 0.0) { t = clamp(dot(p - x, e) / ee, 0.0, 1.0); }
            let q = x + e * t;
            let d = dot(p - q, p - q);
            if (d < bd) {
                bd = d;
                var f = 1.0 + f32(i);
                if (t <= 0.0) { f = 4.0 + f32(i); }
                if (t >= 1.0) { f = 4.0 + f32((i + 1u) % 3u); }
                best = vec4<f32>(q, f);
            }
        }
        return best;
    }
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return vec4<f32>(a, 4.0); }
    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return vec4<f32>(b, 5.0); }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { return vec4<f32>(a + ab * (d1 / (d1 - d3)), 1.0); }
    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return vec4<f32>(c, 6.0); }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { return vec4<f32>(a + ac * (d2 / (d2 - d6)), 3.0); }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return vec4<f32>(b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))), 2.0);
    }
    let den = 1.0 / (va + vb + vc);
    return vec4<f32>(a + ab * (vb * den) + ac * (vc * den), 0.0);
}

// the cell record (x = 1 found, y = ref offset, z = triangles | segments << 16, w = flags: 1 exact d_b, 2 exact s) of
// (level li, active brick bk, cell ci) of the sheet whose kink block starts at hdr
fn kink_cell(hdr: u32, li: u32, bk: u32, ci: u32) -> vec4<u32> {
    if (li >= IX[hdr + 9u]) { return vec4<u32>(0u); }
    let soff = IX[hdr + 12u + 2u * li];
    let slen = IX[hdr + 13u + 2u * li];
    if (bk >= slen) { return vec4<u32>(0u); }
    let slot = IX[hdr + soff + bk];
    if (slot == NONE) { return vec4<u32>(0u); }
    let kb = hdr + soff + slen + 17u * slot;
    let wi = ci / 32u;
    let bit = ci % 32u;
    let m = IX[kb + wi];
    if (((m >> bit) & 1u) == 0u) { return vec4<u32>(0u); }
    var below = countOneBits(m & ((1u << bit) - 1u));
    for (var j = 0u; j < MASK_WORDS; j = j + 1u) { if (!tick()) { break; } if (j >= wi) { break; } below = below + countOneBits(IX[kb + j]); }
    let rec = hdr + IX[hdr + 7u] + 3u * (IX[kb + 16u] + below);
    return vec4<u32>(1u, IX[rec], IX[rec + 1u], IX[rec + 2u]);
}

// the exact values at world point pw in the flagged cell rc (kink_cell): x s, y d_b, z the unsigned distance, w the
// flags (the CPU KinkSheet::exact_at, line for line)
// the nearest face (its index) and the closest point (local) of the last kink_exact, for the attributes
var<private> k_face: u32;
var<private> k_q: vec3<f32>;

// barycentric weights of q in triangle abc (the CPU kink::bary, the builder's formula)
fn k_bary(q: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let v0 = b - a; let v1 = c - a; let v2 = q - a;
    let d00 = dot(v0, v0); let d01 = dot(v0, v1); let d11 = dot(v1, v1); let d20 = dot(v2, v0); let d21 = dot(v2, v1);
    let den = d00 * d11 - d01 * d01;
    if (den == 0.0) { return vec3<f32>(1.0, 0.0, 0.0); }
    let v = (d11 * d20 - d01 * d21) / den;
    let w = (d00 * d21 - d01 * d20) / den;
    return vec3<f32>(1.0 - v - w, v, w);
}

fn kink_exact(hdr: u32, rc: vec4<u32>, pw: vec3<f32>) -> vec4<f32> {
    let ntri = rc.z & 0xffffu;
    let nseg = rc.z >> 16u;
    let refs = hdr + IX[hdr + 8u] + rc.y;
    // local coordinates: the origin is a whole number of mm, so p - origin is exact
    let p = pw - vec3<f32>(kf(hdr + 1u), kf(hdr + 2u), kf(hdr + 3u));
    var best = 1e30;
    var fb = NONE;
    var q = vec3<f32>(0.0);
    var feat = 0.0;
    for (var i = 0u; i < MAX_KINK_TRIS; i = i + 1u) { if (!tick()) { break; }
        if (i >= ntri) { break; }
        let fo = hdr + IX[hdr + 5u] + 16u * IX[refs + i];
        let cq = k_closest(p, kv(hdr, IX[fo]), kv(hdr, IX[fo + 1u]), kv(hdr, IX[fo + 2u]));
        let d = length(p - cq.xyz);
        if (d < best) { best = d; fb = fo; q = cq.xyz; feat = cq.w; }
    }
    if (fb == NONE) { k_face = NONE; return vec4<f32>(1e3, 1e3, 1e3, f32(rc.w)); }
    k_face = (fb - (hdr + IX[hdr + 5u])) / 16u;
    k_q = q;
    let r = p - q;
    let ud = length(r);
    let fn_ = vec3<f32>(kf(fb + 3u), kf(fb + 4u), kf(fb + 5u));
    var bnd = false;
    var nb = fn_;
    var ns = fn_;
    if (feat >= 0.5 && feat < 3.5) {
        let e = u32(feat) - 1u;
        bnd = ((IX[fb + 6u] >> e) & 1u) == 1u;
        // edge e (ab, bc, ca) is opposite corner (e + 2) % 3
        let eo = fb + 7u + 3u * ((e + 2u) % 3u);
        ns = vec3<f32>(kf(eo), kf(eo + 1u), kf(eo + 2u));
    } else if (feat >= 3.5) {
        let vb = hdr + IX[hdr + 4u] + 7u * IX[fb + u32(feat) - 4u];
        ns = vec3<f32>(kf(vb + 3u), kf(vb + 4u), kf(vb + 5u));
        if (IX[vb + 6u] == 1u) { bnd = true; nb = ns / max(length(ns), 1e-12); }
    }
    var s = 0.0;
    var db = 0.0;
    if ((rc.w & 2u) != 0u) {
        if (bnd) { s = dot(r, nb); }
        else if (ud >= 1e-12) { let sn = dot(r, ns); s = select(select(0.0, -ud, sn < 0.0), ud, sn > 0.0); }
    }
    if ((rc.w & 1u) != 0u) {
        if (bnd) {
            let sn = dot(r, nb);
            db = sqrt(max(dot(r, r) - sn * sn, 0.0));
        } else {
            var dr = 1e3;
            for (var i = 0u; i < MAX_KINK_SEGS; i = i + 1u) { if (!tick()) { break; }
                if (i >= nseg) { break; }
                let so = hdr + IX[hdr + 6u] + 2u * IX[refs + ntri + i];
                let a = kv(hdr, IX[so]);
                let e = kv(hdr, IX[so + 1u]) - a;
                let ee = dot(e, e);
                var t = 0.0;
                if (ee > 0.0) { t = clamp(dot(q - a, e) / ee, 0.0, 1.0); }
                dr = min(dr, length(q - (a + e * t)));
            }
            db = -max(min(dr, kf(hdr) - ud), 0.0);
        }
    }
    return vec4<f32>(s, db, ud, f32(rc.w));
}

// the exact (s, unsigned distance, 1) at p when p's answering cell of sheet k is an s cell, else z = 0
fn exact_s_here(k: u32, p: vec3<f32>) -> vec3<f32> {
    let sh = SHEETS[k];
    if (sh.p0 == NONE) { return vec3<f32>(0.0); }
    for (var li = 0u; li < MAX_LEVELS; li = li + 1u) { if (!tick()) { break; }
        if (li >= sh.level_count) { break; }
        let lv = LEVELS[sh.level_start + li];
        let u = (p - lv.lo) / lv.h;
        let b = f32(BRICK);
        let bi = floor(u / b);
        if (any(bi < vec3<f32>(0.0)) || any(bi >= vec3<f32>(lv.nb))) { continue; }
        let bu = vec3<u32>(bi);
        let k_ = bitcast<i32>(IX[U.index_base + lv.index_off + (bu.x * lv.nb.y + bu.y) * lv.nb.z + bu.z]);
        if (k_ < 0) { continue; }
        let c = min(vec3<u32>(floor(u - bi * b)), vec3<u32>(BRICK - 1u));
        let rc = kink_cell(sh.p0, li, u32(k_), (c.x * BRICK + c.y) * BRICK + c.z);
        if (rc.x == 0u || (rc.w & 2u) == 0u) { return vec3<f32>(0.0); }
        let e = kink_exact(sh.p0, rc, p);
        return vec3<f32>(e.x, e.z, 1.0);
    }
    return vec3<f32>(0.0);
}

// the first accepted crossing of the exact s in [ta, tb] inside one s cell (the CPU Sheet::exact_cell_root): x 1 root /
// 0 clear / 2 capped, y the root t, z s at the last sample
fn exact_or_sample(k: u32, p: vec3<f32>) -> vec2<f32> {
    let e = exact_s_here(k, p);
    if (e.z == 1.0) { return e.xy; }
    let c = sample_sheet(k, p, 2u);
    return vec2<f32>(c.s, c.f);
}

fn exact_cell_root(k: u32, o: vec3<f32>, d: vec3<f32>, ta: f32, tb: f32, h: f32) -> vec3<f32> {
    let sub = h / 512.0;
    // past the s cell (a sample that rounds into a cell that is not an s cell) the sheet's own sample stands in, so the
    // last sub-step's sign change is still seen (the CPU exact_cell_root)
    let e0 = exact_or_sample(k, o + d * ta);
    var a = ta; var sa = e0.x; var ua = e0.y;
    var n = 0u;
    for (var walk = 0u; walk < 2048u; walk = walk + 1u) { if (!tick()) { break; }
        if (a >= tb) { break; }
        if (n >= 2048u) { return vec3<f32>(2.0, 0.0, sa); }
        n = n + 1u;
        let b = min(a + max(ua - JUMP_S, sub), tb);
        let eb = exact_or_sample(k, o + d * b);
        if ((sa < 0.0) != (eb.x < 0.0)) {
            var l = a; var r = b; var sl = sa;
            for (var it = 0; it < 40; it = it + 1) { if (!tick()) { break; }
                let m = 0.5 * (l + r);
                let em = exact_or_sample(k, o + d * m);
                n = n + 1u;
                if ((em.x < 0.0) == (sl < 0.0)) { l = m; sl = em.x; } else { r = m; }
            }
            let tm = 0.5 * (l + r);
            if (crossing_inside(k, o + d * tm)) { return vec3<f32>(1.0, tm, eb.x); }
        }
        a = b; sa = eb.x; ua = eb.y;
    }
    // every pass evaluates at least once, so n reaches 2048 no later than the pass counter: past the loop is past the cap
    if (a < tb) { return vec3<f32>(2.0, 0.0, sa); }
    return vec3<f32>(0.0, 0.0, sa);
}

// sheet k at p, interpolating the first nmax channels only (2 while marching; attributes once, at the hit)
// whether every component of p is finite: by the exponent bits (a float comparison may be assumed NaN-free)
fn finite3(p: vec3<f32>) -> bool {
    return all((bitcast<vec3<u32>>(p) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u));
}

// +inf at run time: a constant infinity is a shader-creation error, and U.count & 0u keeps this out of constant
// evaluation (the CPU union starts at f32::INFINITY)
fn inf32() -> f32 {
    return bitcast<f32>(0x7f800000u | (U.count & 0u));
}

fn sample_sheet(k: u32, p: vec3<f32>, nmax: u32) -> Sample {
    let sh = SHEETS[k];
    var out: Sample;
    // a point that is not finite is in no brick, as on the CPU (NaN fails both bounds tests and would index brick 0)
    let in_levels = finite3(p);
    for (var li = 0u; li < MAX_LEVELS; li = li + 1u) { if (!tick()) { break; }
        if (li >= sh.level_count || !in_levels) { break; }
        let lv = LEVELS[sh.level_start + li];
        let u = (p - lv.lo) / lv.h;
        let b = f32(BRICK);
        let bi = floor(u / b);
        if (any(bi < vec3<f32>(0.0)) || any(bi >= vec3<f32>(lv.nb))) { continue; }
        let bu = vec3<u32>(bi);
        let k_ = bitcast<i32>(IX[U.index_base + lv.index_off + (bu.x * lv.nb.y + bu.y) * lv.nb.z + bu.z]);
        if (k_ < 0) { continue; }
        let w = u - bi * b;
        let c = min(vec3<u32>(floor(w)), vec3<u32>(BRICK - 1u));
        let t = w - vec3<f32>(c);
        var vals = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        var umin = 1e30;
        var ucorner = -1e30;
        // the attribute channels a corner with weight > 0 needed and the band did not store (bit = channel)
        var band_miss = 0u;
        var q0 = 0.0;
        var q1 = 0.0;
        let nch = min(lv.nch, nmax);
        for (var ci = 0u; ci < MAX_CHANNELS; ci = ci + 1u) { if (!tick()) { break; }
            if (ci >= nch) { break; }
            let row = bitcast<i32>(IX[U.rows_base + lv.rows_off[ci / 4u][ci % 4u] + u32(k_)]);
            var acc = 0.0;
            let nn = lv.nodes[ci / 4u][ci % 4u];
            if (row >= 0 && nn == 0u) {
                // a band: only the nodes in the brick's mask are stored, packed; a node outside it is a miss
                let sc = SC[2u * (lv.sc_off[ci / 4u][ci % 4u] + u32(row))];
                let off = SC[2u * (lv.sc_off[ci / 4u][ci % 4u] + u32(row)) + 1u];
                let mw = U.band_base + lv.band_off + u32(k_) * BAND_WORDS;
                let start = IX[U.band_base + lv.st_off[ci / 4u][ci % 4u] + u32(row)];
                for (var dx = 0u; dx < 2u; dx = dx + 1u) { if (!tick()) { break; }
                    for (var dy = 0u; dy < 2u; dy = dy + 1u) { if (!tick()) { break; }
                        for (var dz = 0u; dz < 2u; dz = dz + 1u) { if (!tick()) { break; }
                            let wx = select(1.0 - t.x, t.x, dx == 1u);
                            let wy = select(1.0 - t.y, t.y, dy == 1u);
                            let wz = select(1.0 - t.z, t.z, dz == 1u);
                            let node = ((c.x + dx) * NODES + (c.y + dy)) * NODES + (c.z + dz);
                            let word = IX[mw + node / 32u];
                            let bit = node % 32u;
                            if (((word >> bit) & 1u) == 0u) { if (wx * wy * wz > 0.0) { band_miss = band_miss | (1u << ci); } continue; }
                            var rank = countOneBits(word & ((1u << bit) - 1u));
                            for (var j = 0u; j < BAND_WORDS; j = j + 1u) { if (!tick()) { break; } if (j >= node / 32u) { break; } rank = rank + countOneBits(IX[mw + j]); }
                            acc = acc + (wx * wy * wz) * (qbyte(lv.q_off[ci / 4u][ci % 4u] + start + rank) * sc + off);
                        }
                    }
                }
            } else if (row >= 0 && nn != NODES) {
                // an attribute on a coarse grid: trilinear on its own nodes (every BRICK / (nn - 1)-th corner)
                let sc = SC[2u * (lv.sc_off[ci / 4u][ci % 4u] + u32(row))];
                let off = SC[2u * (lv.sc_off[ci / 4u][ci % 4u] + u32(row)) + 1u];
                let wc = w / f32(BRICK / (max(nn, 2u) - 1u));
                let cc = min(vec3<u32>(max(floor(wc), vec3<f32>(0.0))), vec3<u32>(max(nn, 2u) - 2u));
                let tc = wc - vec3<f32>(cc);
                let base = lv.q_off[ci / 4u][ci % 4u] + u32(row) * nn * nn * nn;
                for (var dx = 0u; dx < 2u; dx = dx + 1u) { if (!tick()) { break; }
                    for (var dy = 0u; dy < 2u; dy = dy + 1u) { if (!tick()) { break; }
                        for (var dz = 0u; dz < 2u; dz = dz + 1u) { if (!tick()) { break; }
                            let wx = select(1.0 - tc.x, tc.x, dx == 1u);
                            let wy = select(1.0 - tc.y, tc.y, dy == 1u);
                            let wz = select(1.0 - tc.z, tc.z, dz == 1u);
                            let node = ((cc.x + dx) * nn + (cc.y + dy)) * nn + (cc.z + dz);
                            acc = acc + (wx * wy * wz) * (qbyte(base + node) * sc + off);
                        }
                    }
                }
            } else if (row >= 0) {
                let sc = SC[2u * (lv.sc_off[ci / 4u][ci % 4u] + u32(row))];
                let off = SC[2u * (lv.sc_off[ci / 4u][ci % 4u] + u32(row)) + 1u];
                for (var dx = 0u; dx < 2u; dx = dx + 1u) { if (!tick()) { break; }
                    for (var dy = 0u; dy < 2u; dy = dy + 1u) { if (!tick()) { break; }
                        for (var dz = 0u; dz < 2u; dz = dz + 1u) { if (!tick()) { break; }
                            let wx = select(1.0 - t.x, t.x, dx == 1u);
                            let wy = select(1.0 - t.y, t.y, dy == 1u);
                            let wz = select(1.0 - t.z, t.z, dz == 1u);
                            let node = ((c.x + dx) * NODES + (c.y + dy)) * NODES + (c.z + dz);
                            let v = qbyte(lv.q_off[ci / 4u][ci % 4u] + u32(row) * BRICK_NODES + node) * sc + off;
                            acc = acc + (wx * wy * wz) * v;
                            if (ci == 0u) {
                                umin = min(umin, abs(v));
                                let e = t - vec3<f32>(f32(dx), f32(dy), f32(dz));
                                let dist = lv.h * sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
                                ucorner = max(ucorner, abs(v) - dist);
                            }
                        }
                    }
                }
                if (ci == 0u) { q0 = sc; }
                if (ci == 1u) { q1 = sc; }
            }
            vals[ci] = acc;
        }
        if (sh.p0 != NONE && nch >= 2u) {
            let rc = kink_cell(sh.p0, li, u32(k_), (c.x * BRICK + c.y) * BRICK + c.z);
            if (rc.x == 1u) {
                let e = kink_exact(sh.p0, rc, p);
                if ((rc.w & 2u) != 0u) { vals[0] = e.x; }
                if ((rc.w & 1u) != 0u) { vals[1] = e.y; }
                // the attributes of the exact closest point (the CPU Sheet::sample: the face's corners by its weights)
                let hdr = sh.p0;
                if (k_face != NONE && (nch >= 4u)) {
                    let fo = hdr + IX[hdr + 5u] + 16u * k_face;
                    let w3 = k_bary(k_q, kv(hdr, IX[fo]), kv(hdr, IX[fo + 1u]), kv(hdr, IX[fo + 2u]));
                    if (IX[hdr + 10u] != NONE) {
                        let ub = hdr + IX[hdr + 10u] + 6u * k_face;
                        vals[2] = w3.x * kf(ub) + w3.y * kf(ub + 2u) + w3.z * kf(ub + 4u);
                        vals[3] = w3.x * kf(ub + 1u) + w3.y * kf(ub + 3u) + w3.z * kf(ub + 5u);
                        // the UV comes from the kink face, not from the band corners read above
                        band_miss = band_miss & ~0xCu;
                    }
                    if (nch >= 7u && IX[hdr + 11u] != NONE) {
                        let nb = hdr + IX[hdr + 11u] + 9u * k_face;
                        vals[4] = w3.x * kf(nb) + w3.y * kf(nb + 3u) + w3.z * kf(nb + 6u);
                        vals[5] = w3.x * kf(nb + 1u) + w3.y * kf(nb + 4u) + w3.z * kf(nb + 7u);
                        vals[6] = w3.x * kf(nb + 2u) + w3.y * kf(nb + 5u) + w3.z * kf(nb + 8u);
                        band_miss = band_miss & ~0x70u;
                    }
                }
            }
        }
        let s = vals[0];
        let db = max(vals[1], 0.0);
        var f = sqrt(s * s + db * db);
        var g = select(f, -f, s < 0.0);
        out.masked = false;
        if (U.rule == 1u && umin > HALF_DIAG * lv.h + q0) {
            // the per-corner bound (module docs of the CPU sheet field): max over corners of |s_c| - |p - c|
            // the floor never exceeds the distance from a point of a masked cell to the surface (over h/2):
            // SheetField's masked_floor
            f = max(max(umin - q0 - HALF_DIAG * lv.h, ucorner - q0), min(MASKED_FLOOR, MASKED_FLOOR_PER_H * lv.h));
            g = f;
            out.masked = true;
        }
        out.f = f; out.g = g; out.inside = true;
        out.s = s; out.db = vals[1]; out.db_step = q1;
        out.lip = SQRT3 * (1.0 + 2.0 * max(q0, q1) / lv.h);
        out.has_uv = nch >= 4u;
        out.band_miss = band_miss;
        out.has_an = nch >= 7u;
        out.an = vec3<f32>(vals[4], vals[5], vals[6]);
        out.uv = vec2<f32>(vals[2], vals[3]);
        return out;
    }
    let v = outside_bound(p, sh);
    out.f = v; out.g = v; out.inside = false; out.masked = false; out.has_uv = false; out.has_an = false; out.an = vec3<f32>(0.0);
    out.band_miss = 0u;
    out.s = 0.0; out.db = 0.0; out.db_step = 0.0; out.lip = 0.0;
    return out;
}

// a bisected sign change of sheet k's g at p is a crossing of the sheet: answered, unmasked, |s| <= JUMP_S,
// d_b <= step/2 (inside the boundary up to the rounding of the stored d_b), as SheetField::march
// how far a sample is from an accepted crossing (CPU Sample::reach)
fn reach(c: Sample) -> f32 {
    if (c.inside) { return max(abs(c.s), c.db - 0.5 * c.db_step); }
    return c.f;
}

fn crossing_inside(k: u32, p: vec3<f32>) -> bool {
    let c = sample_sheet(k, p, 2u);
    return c.inside && !c.masked && abs(c.s) <= JUMP_S && c.db <= 0.5 * c.db_step;
}

// M2 (CPU cellroot, same rules, f32 in cell units): the cell of sheet k's answering level at p, with the 8 stored s
// corners; x of the result: 0 none answers, 1 a cell (masked in w), lo in yzw of the second
// q: the point's coordinate inside the cell from the lookup's own arithmetic (w - c, in [0, 1] for the cell the lookup
// chose), so the walk's exit cannot be computed against a differently rounded cell origin
struct SCell { found: bool, masked: bool, lo: vec3<f32>, h: f32, c: array<f32, 8>, q: vec3<f32> };
fn s_cell(k: u32, p: vec3<f32>) -> SCell {
    let sh = SHEETS[k];
    var out: SCell;
    // the corners are written into a local array and copied into the result once: FXC (the DX12 path without DXC)
    // cannot address an array inside a struct by a loop index, forces the loop to unroll, and a loop that leaves on
    // tick() cannot be unrolled (error X3511)
    var cc: array<f32, 8>;
    out.found = false;
    for (var li = 0u; li < MAX_LEVELS; li = li + 1u) { if (!tick()) { break; }
        if (li >= sh.level_count) { break; }
        let lv = LEVELS[sh.level_start + li];
        let u = (p - lv.lo) / lv.h;
        let b = f32(BRICK);
        let bi = floor(u / b);
        if (any(bi < vec3<f32>(0.0)) || any(bi >= vec3<f32>(lv.nb))) { continue; }
        let bu = vec3<u32>(bi);
        let k_ = bitcast<i32>(IX[U.index_base + lv.index_off + (bu.x * lv.nb.y + bu.y) * lv.nb.z + bu.z]);
        if (k_ < 0) { continue; }
        let w = u - bi * b;
        let c = min(vec3<u32>(floor(w)), vec3<u32>(BRICK - 1u));
        out.q = clamp(w - vec3<f32>(c), vec3<f32>(0.0), vec3<f32>(1.0));
        let row = bitcast<i32>(IX[U.rows_base + lv.rows_off[0][0] + u32(k_)]);
        var umin = 1e30;
        var q0 = 0.0;
        if (row >= 0) {
            let sc = SC[2u * (lv.sc_off[0][0] + u32(row))];
            let off = SC[2u * (lv.sc_off[0][0] + u32(row)) + 1u];
            q0 = sc;
            for (var i = 0u; i < 8u; i = i + 1u) { if (!tick()) { break; }
                let node = ((c.x + ((i >> 2u) & 1u)) * NODES + (c.y + ((i >> 1u) & 1u))) * NODES + (c.z + (i & 1u));
                let v = qbyte(lv.q_off[0][0] + u32(row) * BRICK_NODES + node) * sc + off;
                cc[i] = v;
                umin = min(umin, abs(v));
            }
        } else {
            for (var i = 0u; i < 8u; i = i + 1u) { if (!tick()) { break; } cc[i] = 0.0; }
            umin = 0.0;
        }
        out.c = cc;
        out.found = true;
        out.masked = U.rule == 1u && umin > HALF_DIAG * lv.h + q0;
        out.h = lv.h;
        out.lo = lv.lo + (bi * b + vec3<f32>(c)) * lv.h;
        return out;
    }
    return out;
}

fn cub(c: vec4<f32>, u: f32) -> f32 { return ((c.w * u + c.z) * u + c.y) * u + c.x; }

fn mulc(a: vec4<f32>, b: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(a.x * b.x, a.y * b.x + a.x * b.y, a.z * b.x + a.y * b.y, a.w * b.x + a.z * b.y);
}

// the first zero with a sign change of c in (0, ue]: x 1 found (u in y), 2 ambiguous, 0 none
fn first_root(c: vec4<f32>, ue: f32) -> vec2<f32> {
    let a = 3.0 * c.w; let b = 2.0 * c.z; let cc = c.y;
    var cuts = array<f32, 4>(0.0, ue, ue, ue);
    var n = 1u;
    if (abs(a) > 0.0) {
        let disc = b * b - 4.0 * a * cc;
        if (disc >= 0.0) {
            let r = sqrt(disc);
            let x0 = min((-b - r) / (2.0 * a), (-b + r) / (2.0 * a));
            let x1 = max((-b - r) / (2.0 * a), (-b + r) / (2.0 * a));
            if (x0 > 0.0 && x0 < ue) { cuts[n] = x0; n = n + 1u; }
            if (x1 > 0.0 && x1 < ue) { cuts[n] = x1; n = n + 1u; }
        }
    } else if (abs(b) > 0.0) {
        let x = -cc / b;
        if (x > 0.0 && x < ue) { cuts[n] = x; n = n + 1u; }
    }
    cuts[n] = ue;
    let scale = abs(c.x) + abs(c.y) + abs(c.z) + abs(c.w);
    for (var j = 0u; j < 3u; j = j + 1u) { if (!tick()) { break; }
        if (j >= n) { break; }
        var l = cuts[j]; var r = cuts[j + 1u];
        let fl = cub(c, l); let fr = cub(c, r);
        if ((fl < 0.0) == (fr < 0.0)) { continue; }
        for (var it = 0u; it < 24u; it = it + 1u) { if (!tick()) { break; }
            let m = 0.5 * (l + r);
            if ((cub(c, m) < 0.0) == (fl < 0.0)) { l = m; } else { r = m; }
        }
        let u = 0.5 * (l + r);
        let sm = cub(c, u - 1.52587890625e-5); let sp = cub(c, u + 1.52587890625e-5);
        if (abs(sm) <= 9.5367431640625e-7 * scale || abs(sp) <= 9.5367431640625e-7 * scale) { return vec2<f32>(2.0, u); }
        if ((sm < 0.0) != (sp < 0.0)) { return vec2<f32>(1.0, u); }
    }
    return vec2<f32>(0.0, 0.0);
}

// the cell walk of sheet k over [ta, tb]: x 1 root at t = y, 0 clear, 3 exhausted; z counts ambiguous roots
fn walk_first_root(k: u32, o: vec3<f32>, d: vec3<f32>, ta: f32, tb: f32) -> vec3<f32> {
    var t = ta;
    var amb = 0.0;
    // the previous cell's exit (t, s, valid), for a sign change across a face (the CPU rule: both |s| <= JUMP_S)
    var prev = vec3<f32>(0.0, 0.0, 0.0);
    var past = false;
    // the hair stepped past the last cell's exit (the CPU walk's last_hair)
    var last_hair = 0.0;
    for (var i = 0u; i < __CELL_WALK_CAP__; i = i + 1u) { if (!tick()) { break; }
        if (t >= tb) {
            // the span ended on a cell face: enter that one next cell for its face rule only (the CPU walk)
            if (past || !(prev.z == 1.0 && prev.x <= tb + last_hair)) { return vec3<f32>(0.0, 0.0, amb); }
            past = true;
        }
        let p = o + d * t;
        let cl = s_cell(k, p);
        if (!cl.found) { t = t + outside_bound(p, SHEETS[k]); prev.z = 0.0; continue; }
        let q0 = cl.q;
        var ux = 1e30;
        // a direction component below PARALLEL (1e-9) is the rounding of a zero: it cannot leave the cell through that
        // face within the walk (the CPU cellroot::PARALLEL)
        // the exit axis's point coordinate over its direction (|p_a| / |d_a|), for the hair past the face (CPU walk)
        var pd = 0.0;
        for (var a = 0; a < 3; a = a + 1) { if (!tick()) { break; }
            var ua = 1e30;
            if (d[a] > 1e-9) { ua = (1.0 - q0[a]) / d[a]; } else if (d[a] < -1e-9) { ua = -q0[a] / d[a]; }
            if (ua < ux) { ux = ua; pd = abs(p[a]) / abs(d[a]); }
        }
        ux = max(ux, 0.0);
        let ue = max(min(ux, (tb - t) / cl.h), 0.0);
        // an s cell: the exact s from the cell's triangles (the CPU walk, line for line)
        let ex = exact_s_here(k, p);
        if (ex.z == 1.0) {
            if (prev.z == 1.0 && ((prev.y < 0.0) != (ex.x < 0.0)) && abs(prev.y) <= JUMP_S && abs(ex.x) <= JUMP_S) {
                var fa = prev.x; var fb = t;
                let gfa = sample_sheet(k, o + d * fa, 2u).g;
                for (var it = 0; it < 30; it = it + 1) { if (!tick()) { break; }
                    let m = 0.5 * (fa + fb);
                    if ((sample_sheet(k, o + d * m, 2u).g < 0.0) == (gfa < 0.0)) { fa = m; } else { fb = m; }
                }
                let tm = 0.5 * (fa + fb);
                if (crossing_inside(k, o + d * tm)) { return vec3<f32>(1.0, tm, amb); }
            }
            let tn = t + ux * cl.h;
            prev.z = 0.0;
            if (!cl.masked && !past) {
                let r = exact_cell_root(k, o, d, t, t + ue * cl.h, cl.h);
                if (r.x == 1.0) { return vec3<f32>(1.0, r.y, amb); }
                if (r.x == 2.0) { amb = amb + 1.0; } else { prev = vec3<f32>(tn, r.z, 1.0); }
            }
            last_hair = max(max(9.5367431640625e-7 * cl.h, 4.0 * 1.1920929e-7 * abs(tn)), 4.0 * 1.1920929e-7 * pd);
            t = tn + last_hair;
            continue;
        }
        var cu = vec4<f32>(0.0);
        for (var c8 = 0u; c8 < 8u; c8 = c8 + 1u) { if (!tick()) { break; }
            var poly = vec4<f32>(1.0, 0.0, 0.0, 0.0);
            poly = mulc(poly, select(vec2<f32>(1.0 - q0.x, -d.x), vec2<f32>(q0.x, d.x), ((c8 >> 2u) & 1u) == 1u));
            poly = mulc(poly, select(vec2<f32>(1.0 - q0.y, -d.y), vec2<f32>(q0.y, d.y), ((c8 >> 1u) & 1u) == 1u));
            poly = mulc(poly, select(vec2<f32>(1.0 - q0.z, -d.z), vec2<f32>(q0.z, d.z), (c8 & 1u) == 1u));
            cu = cu + cl.c[c8] * poly;
        }
        let s_in = cu.x;
        if (prev.z == 1.0 && ((prev.y < 0.0) != (s_in < 0.0)) && abs(prev.y) <= JUMP_S && abs(s_in) <= JUMP_S) {
            var fa = prev.x; var fb = t;
            let gfa = sample_sheet(k, o + d * fa, 2u).g;
            for (var it = 0; it < 30; it = it + 1) { if (!tick()) { break; }
                let m = 0.5 * (fa + fb);
                if ((sample_sheet(k, o + d * m, 2u).g < 0.0) == (gfa < 0.0)) { fa = m; } else { fb = m; }
            }
            let tm = 0.5 * (fa + fb);
            if (crossing_inside(k, o + d * tm)) { return vec3<f32>(1.0, tm, amb); }
        }
        prev = vec3<f32>(t + ux * cl.h, cub(cu, ux), 1.0);
        if (!cl.masked && !past) {
            let r = first_root(cu, ue);
            if (r.x == 1.0) {
                let tr = t + r.y * cl.h;
                if (crossing_inside(k, o + d * tr)) { return vec3<f32>(1.0, tr, amb); }
            } else if (r.x == 2.0) { amb = amb + 1.0; }
        }
        // past the face by a hair that t can carry: 2^-20 h, but at least 4 ulp of t (t is f32 in mm, up to ~1000)
        let tn = t + ux * cl.h;
        last_hair = max(max(9.5367431640625e-7 * cl.h, 4.0 * 1.1920929e-7 * abs(tn)), 4.0 * 1.1920929e-7 * pd);
        t = tn + last_hair;
    }
    if (t >= tb) { return vec3<f32>(0.0, 0.0, amb); }
    return vec3<f32>(3.0, 0.0, amb);
}

fn in_box(k: u32, p: vec3<f32>) -> bool {
    let sh = SHEETS[k];
    return all(p >= sh.lo) && all(p <= sh.hi);
}

struct Union { f: f32, g: f32, k: u32, masked: bool };

fn nlo(i: u32) -> vec3<f32> { return vec3<f32>(bitcast<f32>(IX[U.bn_base + 8u * i]), bitcast<f32>(IX[U.bn_base + 8u * i + 1u]), bitcast<f32>(IX[U.bn_base + 8u * i + 2u])); }
fn nhi(i: u32) -> vec3<f32> { return vec3<f32>(bitcast<f32>(IX[U.bn_base + 8u * i + 4u]), bitcast<f32>(IX[U.bn_base + 8u * i + 5u]), bitcast<f32>(IX[U.bn_base + 8u * i + 6u])); }

// set when a BVH walk used its visit bound without returning to the root (a malformed tree): the result is refused
var<private> walk_unfinished: bool;

// min over sheets, lowest index on ties; a node farther than the best value so far is skipped (as the CPU walk)
fn eval_union(p: vec3<f32>) -> Union {
    var r: Union;
    r.f = inf32(); r.g = r.f; r.k = NONE; r.masked = false;
    // a point that is not finite is in no brick and in no bound (the CPU's outside_lower_bound rule): +inf, no sheet
    if (!finite3(p)) { return r; }
    if (U.bn_len < 8u || U.n_sheets == 0u) { r.k = 0u; return r; }
    var at = 0u;
    var prev = NONE;
    var done = false;
    for (var visit = 0u; visit < U.bn_visits; visit = visit + 1u) { if (!tick()) { break; }
        let a = IX[U.bn_base + 8u * at + 3u];
        let b = IX[U.bn_base + 8u * at + 7u];
        var up = true;
        if ((a & LEAF) != 0u) {
            let first = a & ~LEAF;
            for (var e = 0u; e < BVH_LEAF; e = e + 1u) { if (!tick()) { break; }
                if (e >= b) { break; }
                let j = first + e;
                let k = IX[U.bl_base + j];
                let sh = SHEETS[k];
                var v: f32; var w: f32; var m = false;
                if (box_distance(p, sh.lo, sh.hi) == 0.0) {
                    let s = sample_sheet(k, p, 2u);
                    v = s.f; w = s.g; m = s.masked;
                } else {
                    v = outside_bound(p, sh); w = v;
                }
                if (v < r.f || (v == r.f && k < r.k)) { r.f = v; r.g = w; r.k = k; r.masked = m; }
            }
        } else {
            let dl = box_distance(p, nlo(a), nhi(a));
            let dr = box_distance(p, nlo(b), nhi(b));
            var first = a; var df = dl; var second = b; var ds = dr;
            if (dr < dl) { first = b; df = dr; second = a; ds = dl; }
            if (prev == NONE || prev == IX[U.bp_base + at]) {
                if (df <= r.f) { prev = at; at = first; up = false; }
                else if (ds <= r.f) { prev = at; at = second; up = false; }
            } else if (prev == first && ds <= r.f) { prev = at; at = second; up = false; }
        }
        if (up) {
            if (at == 0u) { done = true; break; }
            prev = at;
            at = IX[U.bp_base + at];
        }
    }
    if (!done) { walk_unfinished = true; }
    if (r.k == NONE) { r.k = 0u; }
    return r;
}

// the sheets whose box holds p, ascending, into L (count returned; MAX_LIVE + 1 means overflow)
fn live_sheets(p: vec3<f32>, L: ptr<function, array<u32, __MAX_LIVE__>>) -> u32 {
    var n = 0u;
    // a local list, copied through the pointer once at the end (FXC cannot address an array behind an inout
    // parameter by a loop index: see s_cell)
    var LL: array<u32, __MAX_LIVE__>;
    if (U.bn_len < 8u || U.n_sheets == 0u) { return 0u; }
    if (!(all(p >= nlo(0u)) && all(p <= nhi(0u)))) { return 0u; }
    var at = 0u;
    var prev = NONE;
    var done = false;
    for (var visit = 0u; visit < U.bn_visits; visit = visit + 1u) { if (!tick()) { break; }
        let a = IX[U.bn_base + 8u * at + 3u];
        let b = IX[U.bn_base + 8u * at + 7u];
        var up = true;
        if ((a & LEAF) != 0u) {
            let first = a & ~LEAF;
            for (var e = 0u; e < BVH_LEAF; e = e + 1u) { if (!tick()) { break; }
                if (e >= b) { break; }
                let j = first + e;
                let k = IX[U.bl_base + j];
                if (in_box(k, p)) {
                    if (n == MAX_LIVE) { return MAX_LIVE + 1u; }
                    LL[n] = k; n = n + 1u;
                }
            }
        } else {
            let in_l = all(p >= nlo(a)) && all(p <= nhi(a));
            let in_r = all(p >= nlo(b)) && all(p <= nhi(b));
            if (prev == NONE || prev == IX[U.bp_base + at]) {
                if (in_l) { prev = at; at = a; up = false; }
                else if (in_r) { prev = at; at = b; up = false; }
            } else if (prev == a && in_r) { prev = at; at = b; up = false; }
        }
        if (up) {
            if (at == 0u) { done = true; break; }
            prev = at;
            at = IX[U.bp_base + at];
        }
    }
    if (!done) { walk_unfinished = true; return 0u; }
    for (var i = 1u; i < MAX_LIVE; i = i + 1u) { if (!tick()) { break; }
        if (i >= n) { break; }
        let x = LL[i];
        var j = i;
        for (var shift = 0u; shift < MAX_LIVE; shift = shift + 1u) { if (!tick()) { break; }
            if (j == 0u || LL[j - 1u] <= x) { break; }
            LL[j] = LL[j - 1u];
            j = j - 1u;
        }
        LL[j] = x;
    }
    *L = LL;
    return n;
}

@compute @workgroup_size(64)
fn eval_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= U.count) { return; }
    let r = eval_union(INPUT[i].xyz);
    OUT[i] = vec4<f32>(r.f, r.g, select(select(select(0.0, 1.0, r.masked), 2.0, walk_unfinished), 3.0, work > U.work_budget), f32(r.k));
}

@compute @workgroup_size(64)
fn march_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= U.count) { return; }
    // a ray is two vec4s: its origin and the step it starts at, then t, tprev and the floor flag of that step (all
    // zero for a fresh ray). A ray stopped at the end of its slice in one dispatch continues here from the last step
    // boundary it completed; the previous live list is a function of tprev alone and is recomputed at o + d * tprev
    // by the same arithmetic the march used there, so the step sequence is the one-shot march's
    let sa = INPUT[2u * i];
    let sb = INPUT[2u * i + 1u];
    let o = sa.xyz;
    let step0 = u32(sa.w);
    let d = U.dir;
    var t = sb.x;
    var tprev = sb.y;
    var pp = o;
    if (step0 > 0u) { pp = o + d * tprev; }
    var prev_k: array<u32, __MAX_LIVE__>;
    var prev_g: array<f32, __MAX_LIVE__>;
    var prev_s: array<f32, __MAX_LIVE__>;
    var prev_l: array<f32, __MAX_LIVE__>;
    var n_prev = 0u;
    var overflow = false;
    var unsorted = false;
    var lv: array<u32, __MAX_LIVE__>;
    let n0 = live_sheets(pp, &lv);
    if (n0 > MAX_LIVE) { overflow = true; }
    else {
        for (var j = 0u; j < MAX_LIVE; j = j + 1u) { if (!tick()) { break; }
            if (j >= n0) { break; }
            if (j > 0u && lv[j] <= lv[j - 1u]) { unsorted = true; }
            let c0 = sample_sheet(lv[j], pp, 2u);
            prev_k[j] = lv[j]; prev_g[j] = c0.g; prev_s[j] = reach(c0); prev_l[j] = c0.lip;
        }
        n_prev = n0;
    }
    // a continued ray's recompute of the previous list is not march work (the one-shot march did it once, as that
    // step's current list): its ticks are reported as the base the host subtracts (only tick() stores the counter).
    // A recompute over the slice leaves the work over it, so the ray makes no progress and is refused below
    var wbase = 0u;
    if (step0 > 0u) { wbase = work; }
    var kind = 2;
    var own = 0u;
    var walk_out = false;
    var floor_step = sb.z != 0.0;
    // the last completed step boundary of this dispatch (the state a continued ray starts from) and the work to it
    var bt = t;
    var btprev = tprev;
    var bstep = step0;
    var bfloor = floor_step;
    var bwork = work;
    var slice_end = false;
    for (var step = step0; step < U.steps; step = step + 1u) { if (!tick()) { break; }
        if (overflow) { break; }
        let p = o + d * t;
        let dd = eval_union(p).f;
        var thit = 1e30;
        var khit = 0u;
        var cur_k: array<u32, __MAX_LIVE__>;
        var cur_g: array<f32, __MAX_LIVE__>;
        var cur_s: array<f32, __MAX_LIVE__>;
        var cur_l: array<f32, __MAX_LIVE__>;
        var n_cur = 0u;
        let nl = live_sheets(p, &lv);
        if (walk_unfinished) { break; }
        if (nl > MAX_LIVE) { overflow = true; break; }
        // both lists are ascending by sheet (live_sheets sorts): one pointer walks the previous list once while the
        // current list is read, so a sheet's previous value is found in O(n_live + n_prev) per step; a list that is
        // not strictly ascending would pair the wrong sheets, so it is refused (kind 5), never marched
        var jp = 0u;
        for (var li = 0u; li < MAX_LIVE; li = li + 1u) { if (!tick()) { break; }
            if (li >= nl) { break; }
            let k = lv[li];
            if (li > 0u && k <= lv[li - 1u]) { unsorted = true; }
            let cs = sample_sheet(k, p, 2u);
            let gc = cs.g;
            cur_k[n_cur] = k; cur_g[n_cur] = gc; cur_s[n_cur] = reach(cs); cur_l[n_cur] = cs.lip; n_cur = n_cur + 1u;
            if (t <= 0.0) { continue; }
            for (var adv = 0u; adv < MAX_LIVE; adv = adv + 1u) { if (!tick()) { break; } if (!(jp < n_prev && prev_k[jp] < k)) { break; } jp = jp + 1u; }
            if (jp >= n_prev || prev_k[jp] != k) { continue; }
            let gp = prev_g[jp];
            if (floor_step) {
                let wr = walk_first_root(k, o, d, tprev, t);
                if (wr.x == 3.0) { kind = 4; walk_out = true; break; }
                if (wr.x == 1.0 && wr.y < thit) { thit = wr.y; khit = k; }
                // a crossing exists when the step's ends have opposite signs, whatever the walk located (the CPU march)
                if (wr.x == 0.0 && ((gc < 0.0) != (gp < 0.0))) {
                    var fa = tprev; var fb = t; var gfa = gp;
                    for (var it = 0; it < 30; it = it + 1) { if (!tick()) { break; }
                        let m = 0.5 * (fa + fb);
                        let gm = sample_sheet(k, o + d * m, 2u).g;
                        if ((gm < 0.0) == (gfa < 0.0)) { fa = m; gfa = gm; } else { fb = m; }
                    }
                    let tm = 0.5 * (fa + fb);
                    if (tm < thit && crossing_inside(k, o + d * tm)) { thit = tm; khit = k; }
                }
                continue;
            }
            // not a floor step: the step stayed inside the free ball, so ends of one sign hold no zero
            if ((gc < 0.0) == (gp < 0.0)) { continue; }
            var a = tprev; var b = t; var ga = gp;
            for (var it = 0; it < 30; it = it + 1) { if (!tick()) { break; }
                let mid = 0.5 * (a + b);
                let gm = sample_sheet(k, o + d * mid, 2u).g;
                if ((gm < 0.0) == (ga < 0.0)) { a = mid; ga = gm; } else { b = mid; }
            }
            let tm = 0.5 * (a + b);
            if (tm < thit && crossing_inside(k, o + d * tm)) { thit = tm; khit = k; }
        }
        if (overflow || walk_out) { break; }
        if (thit < 1e29) { t = thit; own = khit; kind = 1; break; }
        tprev = t;
        for (var j = 0u; j < MAX_LIVE; j = j + 1u) { if (!tick()) { break; } if (j >= n_cur) { break; } prev_k[j] = cur_k[j]; prev_g[j] = cur_g[j]; prev_s[j] = cur_s[j]; prev_l[j] = cur_l[j]; }
        n_prev = n_cur;
        // the step margin (CPU SheetField::step_margin): with kink cells the step is taken from dd less the cover's position
        // bound, so a step is free of every crossing the field can show whatever the rounding of t
        let dd_step = dd - __STEP_MARGIN__;
        floor_step = dd_step < __MIN_STEP__;
        t = t + max(dd_step, __MIN_STEP__);
        if (t >= U.tmax) { kind = 0; break; }
        // a step that ran out of its slice partway (any tick of it refused) is not complete: its crossing check or its
        // list copy may be cut short, so it is no boundary; the boundary stays at the step before and the step is redone
        if (work <= U.work_budget) {
            bt = t; btprev = tprev; bstep = step + 1u; bfloor = floor_step; bwork = work;
            // test only (0 in production): stop after this many steps of the dispatch, at the boundary
            if (U.slice_steps != 0u && bstep - step0 >= U.slice_steps) { slice_end = true; break; }
        }
    }
    var nrm = vec3<f32>(0.0, 0.0, 1.0);
    var uv = vec3<f32>(0.0);
    var an = vec4<f32>(0.0);
    var miss = 0.0;
    if (kind == 1) {
        let p = o + d * t;
        let e = 0.05;
        // normal = gradient of the sheet's side channel s (the distance g bends toward the rim), as SheetField
        let n = vec3<f32>(
            sample_sheet(own, p + vec3<f32>(e, 0.0, 0.0), 2u).s - sample_sheet(own, p - vec3<f32>(e, 0.0, 0.0), 2u).s,
            sample_sheet(own, p + vec3<f32>(0.0, e, 0.0), 2u).s - sample_sheet(own, p - vec3<f32>(0.0, e, 0.0), 2u).s,
            sample_sheet(own, p + vec3<f32>(0.0, 0.0, e), 2u).s - sample_sheet(own, p - vec3<f32>(0.0, 0.0, e), 2u).s);
        if (length(n) > 1e-12) { nrm = normalize(n); }
        let s = sample_sheet(own, p, 8u);
        // a genuine band miss: that attribute is None for this ray (the CPU's too), and the host counts the ray
        if (s.band_miss != 0u) { miss = 1.0; }
        if (s.has_uv && s.inside && (s.band_miss & 0xCu) == 0u) { uv = vec3<f32>(s.uv, 1.0); }
        if (s.has_an && s.inside && (s.band_miss & 0x70u) == 0u && length(s.an) > 1e-12) { an = vec4<f32>(normalize(s.an), 1.0); }
    }
    // STATUS: decided after the last tick of the invocation (the hit's normal and attributes tick too). Over the budget
    // every loop left early, so nothing this invocation computed is trusted: a ray returns Hit only when the attribute
    // phase also completed within the budget, otherwise it is undecided. No call that can tick may follow this block.
    // Out of the slice after at least one completed step: the ray continues in a later dispatch from that boundary
    // (kind 7; the partial step is redone there). Out of it with no step completed: no dispatch can decide it (kind 4).
    if (work > U.work_budget || slice_end) {
        if (bstep > step0) {
            OUT[4u * i] = vec4<f32>(bt, 7.0, btprev, f32(bstep));
            OUT[4u * i + 1u] = vec4<f32>(select(0.0, 1.0, bfloor), bitcast<f32>(work), bitcast<f32>(wbase), bitcast<f32>(bwork));
            OUT[4u * i + 2u] = vec4<f32>(0.0); OUT[4u * i + 3u] = vec4<f32>(0.0);
            return;
        }
        OUT[4u * i] = vec4<f32>(0.0, 4.0, 0.0, 0.0); OUT[4u * i + 1u] = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(work)); OUT[4u * i + 2u] = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(wbase)); OUT[4u * i + 3u] = vec4<f32>(0.0); return;
    }
    if (walk_unfinished) { OUT[4u * i] = vec4<f32>(0.0, 6.0, 0.0, 0.0); return; }
    if (overflow) { OUT[4u * i] = vec4<f32>(0.0, 3.0, 0.0, 0.0); return; }
    if (unsorted) { OUT[4u * i] = vec4<f32>(0.0, 5.0, 0.0, 0.0); return; }
    OUT[4u * i] = vec4<f32>(t, f32(kind), f32(own), miss);
    OUT[4u * i + 1u] = vec4<f32>(nrm, bitcast<f32>(work));
    OUT[4u * i + 2u] = vec4<f32>(uv.xy, uv.z, bitcast<f32>(wbase));
    OUT[4u * i + 3u] = an;
}
";

#[cfg(test)]
mod tests {
    use super::{GpuSheetField, WG};
    use crate::compiled::GpuError;
    use crate::sheet_field::build::{level_from_fn, sheet};
    use crate::sheet_field::MarchResult;
    use crate::sheet_field::{SheetField, ValidRule};
    use glam::Vec3;

    /// A dispatch the device refuses (more workgroups than one dimension may have, sent past the size check)
    /// is reported only to the uncaptured-error handler and the submit is dropped: the read must be an error
    /// (the marker the same submit writes is missing), never values read from an unwritten buffer.
    #[test]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    fn a_dispatch_the_device_refuses_is_an_error_not_unwritten_values() {
        let lv = level_from_fn(
            Vec3::new(-2.0, -2.0, -1.0),
            0.25,
            [2, 2, 1],
            |_c, _e| true,
            |p| vec![p.z, (p.x.abs().max(p.y.abs())) - 1.0],
        )
        .unwrap();
        let f = SheetField::new(vec![sheet(vec![lv]).unwrap()], ValidRule::CellV1);
        let Some(g) = mark(GpuSheetField::new_isolated(&f)) else {
            return;
        };
        let input = vec![[0.0f32, 0.0, 0.5, 0.0]; 64];
        // the same input through the checked path is fine
        let ok = g.run(
            &g.eval_pipeline,
            &input,
            1,
            g.uniforms(64, 0, Vec3::ZERO, 0.0),
        );
        assert!(ok.is_ok(), "{ok:?}");
        let limit = g
            .context()
            .device()
            .limits()
            .max_compute_workgroups_per_dimension;
        let bad = g.run_groups(
            &g.eval_pipeline,
            &input,
            1,
            g.uniforms(64, 0, Vec3::ZERO, 0.0),
            Some(limit + 1),
        );
        assert!(
            bad.is_err(),
            "a refused dispatch was read as values ({} of them)",
            bad.map(|v| v.len()).unwrap_or(0)
        );
        let _ = WG;
    }

    /// 100 overlapping flat squares (a deep live list, so a march does real work) and rays over them.
    fn stack_and_rays(n: usize) -> (SheetField, Vec<Vec3>) {
        let square = |z: f32| {
            let lv = level_from_fn(
                Vec3::new(-8.0 + 0.013, -8.0 + 0.021, z - 1.0 + 0.007),
                0.25,
                [8, 8, 1],
                |_c, _e| true,
                |p| {
                    let (dx, dy) = (p.x.abs() - 5.0, p.y.abs() - 5.0);
                    vec![
                        p.z - z,
                        Vec3::new(dx.max(0.0), dy.max(0.0), 0.0).length() + dx.max(dy).min(0.0),
                    ]
                },
            )
            .unwrap();
            sheet(vec![lv]).unwrap()
        };
        let f = SheetField::new(
            (0..100).map(|k| square(0.01 * k as f32)).collect(),
            ValidRule::CellV1,
        );
        let os = (0..n)
            .map(|i| {
                let (a, b) = (
                    (i % 97) as f32 / 97.0,
                    (i / 97) as f32 / (n / 97 + 1) as f32,
                );
                Vec3::new(-6.0 + 12.0 * a, -6.0 + 12.0 * b, 5.0)
            })
            .collect();
        (f, os)
    }

    std::thread_local! {
        static MARKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// The test's own name (the last part of the thread's name under libtest)
    fn test_name() -> String {
        std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .rsplit("::")
            .next()
            .unwrap_or("unnamed")
            .to_string()
    }

    /// The `gpu-test:` line of this test (src/lib.rs `gpu_test_support`, counted by scripts/gpu_test_count.py), once per
    /// test however many fields it builds: `ran` when a field was built on a device, `skipped` with the reason when
    /// none could be (a failure instead when `ALICE_SDF_REQUIRE_GPU` is set)
    fn mark<T>(built: Result<T, crate::compiled::GpuError>) -> Option<T> {
        match built {
            Ok(g) => {
                if !MARKED.with(|m| m.replace(true)) {
                    println!("gpu-test: ran {}", test_name());
                }
                Some(g)
            }
            Err(e) => {
                assert!(
                    std::env::var("ALICE_SDF_REQUIRE_GPU").is_err(),
                    "ALICE_SDF_REQUIRE_GPU set but no GPU: {e}"
                );
                if !MARKED.with(|m| m.replace(true)) {
                    println!("gpu-test: skipped {}: no GPU: {e}", test_name());
                }
                None
            }
        }
    }

    /// [`gpu_or_skip`] on a device of its own: for a test that fails or poisons its device or dispatch on purpose
    fn gpu_isolated_or_skip(f: &SheetField) -> Option<GpuSheetField> {
        mark(GpuSheetField::new_isolated(f))
    }

    fn gpu_or_skip(f: &SheetField) -> Option<GpuSheetField> {
        mark(GpuSheetField::new(f))
    }

    /// A field built on a device of its own with the march program in the local form (`scratch` false) or the
    /// scratch form ([`super::march_shader_scratch`]), the scratch text then passed through `mutate`.
    fn gpu_form_or_skip(
        f: &SheetField,
        scratch: bool,
        mutate: &dyn Fn(String) -> String,
    ) -> Option<GpuSheetField> {
        let ml = super::max_live_for(super::live_bound(f)).ok()?;
        let edit = move |src: String| {
            if scratch {
                mutate(super::march_shader_scratch(&src, ml).unwrap_or_else(|e| panic!("{e}")))
            } else {
                src
            }
        };
        let g = mark(GpuSheetField::build_on(f, &edit, true))?;
        assert_eq!(
            g.scratch_per_ray > 0,
            scratch,
            "the program's form is not the one asked for"
        );
        // a software device takes longer than the production wait bound for one dispatch of thousands of rays; the
        // wait bound does not change any output word
        g.set_dispatch_wait(std::time::Duration::from_secs(600));
        Some(g)
    }

    /// The march of `os` on `g` (straight down, every ray decided or not) and every output word of its dispatches.
    #[allow(clippy::unwrap_used)]
    fn march_words(g: &GpuSheetField, os: &[Vec3]) -> Result<(String, Vec<u32>), GpuError> {
        g.control.lock().unwrap().raw_out.clear();
        let r = g.march_batch_decided(os, -Vec3::Z, 10.0)?;
        let words = g.control.lock().unwrap().raw_out.concat();
        Ok((format!("{r:?}"), words))
    }

    /// `k` squares stacked `dz` apart (the stack of [`stack_and_rays`] with a count and a spacing).
    #[allow(clippy::unwrap_used)]
    fn square_stack(k: usize, dz: f32) -> SheetField {
        let square = |z: f32| {
            let lv = level_from_fn(
                Vec3::new(-8.0 + 0.013, -8.0 + 0.021, z - 1.0 + 0.007),
                0.25,
                [8, 8, 1],
                |_c, _e| true,
                |p| {
                    let (dx, dy) = (p.x.abs() - 5.0, p.y.abs() - 5.0);
                    vec![
                        p.z - z,
                        Vec3::new(dx.max(0.0), dy.max(0.0), 0.0).length() + dx.max(dy).min(0.0),
                    ]
                },
            )
            .unwrap();
            sheet(vec![lv]).unwrap()
        };
        SheetField::new(
            (0..k).map(|i| square(dz * i as f32)).collect(),
            ValidRule::CellV1,
        )
    }

    /// Same law, checked independently of WARP: on a device where both forms run, the march program with its live
    /// lists in function-local arrays and with them in the per-ray storage scratch give bit-equal output words (every
    /// word of every dispatch, the per-ray work counters included) on each test field. Teeth: one scratch word read
    /// with its sign bit flipped (the sign decides the crossing), and every ray on the same slice (the slice base not set), both change the words.
    /// Oracle: the local form (the production program), not the CPU march.
    #[test]
    fn the_scratch_lists_give_the_local_lists_words_bit_for_bit() {
        let (stack, os) = stack_and_rays(2_000);
        let fields = [
            ("stack of 100", stack),
            ("stack of 64 (max_live exactly)", square_stack(64, 0.001)),
        ];
        let mut compared = 0usize;
        for (name, f) in &fields {
            let Some(local) = gpu_form_or_skip(f, false, &|s| s) else {
                return;
            };
            let scratch = gpu_form_or_skip(f, true, &|s| s).unwrap();
            let (rl, wl) = march_words(&local, &os).unwrap();
            let (rs, ws) = march_words(&scratch, &os).unwrap();
            assert!(rl.contains("Hit"), "{name}: no hits: the scene is wrong");
            assert_eq!(wl.len(), ws.len(), "{name}: output lengths");
            let differ = wl.iter().zip(&ws).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "{name}: {differ} of {} words differ", wl.len());
            assert_eq!(rl, rs, "{name}: march results");
            compared += wl.len();
            println!("SAME_LAW field={name} words={} differ=0", wl.len());
        }
        assert!(compared > 0, "no word compared");
        println!("SAME_LAW compared={compared}");
        let f = &fields[0].1;
        let (_, wl) = march_words(&gpu_form_or_skip(f, false, &|s| s).unwrap(), &os).unwrap();
        let flip = |s: String| {
            let from = "fn prev_g_get(j: u32) -> f32 { return bitcast<f32>(SCR[scr_at(2u, j)]); }";
            assert_eq!(s.matches(from).count(), 1, "mutant anchor");
            s.replace(
                from,
                "fn prev_g_get(j: u32) -> f32 { return bitcast<f32>(SCR[scr_at(2u, j)] ^ 0x80000000u); }",
            )
        };
        let shared = |s: String| {
            let from = "    scr_base = i * (SCR_REGIONS * MAX_LIVE);\n";
            assert_eq!(s.matches(from).count(), 1, "mutant anchor");
            s.replace(from, "")
        };
        for (what, m) in [
            (
                "one scratch word sign-flipped",
                &flip as &dyn Fn(String) -> String,
            ),
            ("every ray on one slice", &shared),
        ] {
            let g = gpu_form_or_skip(f, true, m).unwrap();
            let differ = match march_words(&g, &os) {
                Ok((_, w)) => {
                    w.iter().zip(&wl).filter(|(a, b)| a != b).count() + wl.len().abs_diff(w.len())
                }
                Err(e) => {
                    println!("SAME_LAW mutant {what}: refused: {e}");
                    usize::MAX
                }
            };
            assert!(differ > 0, "mutant {what}: the words are the local form's");
            println!("SAME_LAW mutant {what}: red ({differ} words differ)");
        }
    }

    /// The scratch is never read before it is written in the same ray: a march over a scratch filled with a sentinel
    /// (all ones, a NaN as f32) gives the words of a march over a zero-filled scratch. Tooth: the previous list's count
    /// set to MAX_LIVE (reads past the entries written) makes the two differ.
    /// Oracle: the zero-filled run of the same program (the local form starts its lists at zero).
    #[test]
    fn the_scratch_is_never_read_before_it_is_written() {
        let (f, os) = stack_and_rays(2_000);
        // None only when there is no device (the test is then marked skipped); a march error fails the test
        let run = |fill: u32, m: &dyn Fn(String) -> String| -> Option<Vec<u32>> {
            let g = gpu_form_or_skip(&f, true, m)?;
            g.control.lock().expect("control").scratch_fill = fill;
            Some(
                march_words(&g, &os)
                    .unwrap_or_else(|e| panic!("fill {fill:#x}: {e}"))
                    .1,
            )
        };
        let Some(zero) = run(0, &|s| s) else {
            return;
        };
        let ones = run(u32::MAX, &|s| s).expect("second build");
        assert!(!zero.is_empty(), "no word compared");
        let differ = zero.iter().zip(&ones).filter(|(a, b)| a != b).count();
        assert_eq!(
            (zero.len(), differ),
            (ones.len(), 0),
            "sentinel-filled scratch"
        );
        println!("ZERO_INIT words={} differ=0", zero.len());
        let past = |s: String| {
            let from = "        n_prev = n_cur;\n";
            assert_eq!(s.matches(from).count(), 1, "mutant anchor");
            s.replace(from, "        n_prev = MAX_LIVE;\n")
        };
        let mz = run(0, &past).expect("mutant build");
        let mo = run(u32::MAX, &past).expect("mutant build");
        let differ =
            mz.iter().zip(&mo).filter(|(a, b)| a != b).count() + mz.len().abs_diff(mo.len());
        assert!(
            differ > 0,
            "mutant reading past the written count: zero and sentinel runs agree"
        );
        println!("ZERO_INIT mutant read past count: red ({differ} words differ)");
    }

    /// A field whose live list reaches max_live exactly (64 stacked squares, every ray through all 64 boxes, counted
    /// on the CPU from the sheets' boxes) marches in the scratch form with the guard words after the last ray's slice
    /// unchanged (the dispatch checks them). Tooth: every slice shifted one word up, so the last ray's last list entry
    /// lands on the first guard word, is refused.
    /// Oracle: the CPU box count (live entries), the guard value written before the dispatch.
    #[test]
    fn a_list_of_exactly_max_live_stays_inside_its_scratch_slice() {
        let f = square_stack(64, 0.001);
        assert_eq!(super::live_bound(&f), 64);
        assert_eq!(super::max_live_for(64).unwrap(), 64);
        let os: Vec<Vec3> = (0..640)
            .map(|i| {
                Vec3::new(
                    -4.0 + 8.0 * (i % 32) as f32 / 32.0,
                    -4.0 + 8.0 * (i / 32) as f32 / 20.0,
                    5.0,
                )
            })
            .collect();
        // independent count: the most sheet boxes holding one point of a ray, on a 1e-3 grid in z
        let most = os
            .iter()
            .map(|o| {
                (0..6000)
                    .map(|s| {
                        let p = Vec3::new(o.x, o.y, 5.0 - 1e-3 * s as f32);
                        f.sheets
                            .iter()
                            .filter(|sh| sh.lo.cmple(p).all() && p.cmple(sh.hi).all())
                            .count()
                    })
                    .max()
                    .unwrap_or(0)
            })
            .min()
            .unwrap_or(0);
        assert_eq!(most, 64, "not every ray reaches 64 live sheets");
        let Some(g) = gpu_form_or_skip(&f, true, &|s| s) else {
            return;
        };
        let (r, w) = march_words(&g, &os).unwrap();
        assert!(
            r.contains("Hit") && !w.is_empty(),
            "no hits: the scene is wrong"
        );
        println!(
            "MAX_LIVE_EXACT rays={} words={} guard=intact",
            os.len(),
            w.len()
        );
        let shift = |s: String| {
            let from = "    scr_base = i * (SCR_REGIONS * MAX_LIVE);\n";
            assert_eq!(s.matches(from).count(), 1, "mutant anchor");
            s.replace(from, "    scr_base = i * (SCR_REGIONS * MAX_LIVE) + 1u;\n")
        };
        let m = gpu_form_or_skip(&f, true, &shift).unwrap();
        let e = march_words(&m, &os).expect_err("a slice shifted into the guard was not refused");
        assert!(
            format!("{e}").contains("wrote past its list scratch"),
            "{e}"
        );
        println!("MAX_LIVE_EXACT mutant shifted slice: refused ({e})");
    }

    /// A march whose first dispatch the device cuts short (made here: one workgroup for a dispatch of thousands of
    /// rays) re-issues the unwritten rays and ends with the results, bit for bit, of a march made only of the
    /// smallest dispatches; the cut and the re-issued rays are counted.
    /// Oracle: the march of each ray does not depend on its neighbours or its dispatch (the smallest-dispatch run).
    #[test]
    #[allow(clippy::unwrap_used)]
    fn a_cut_dispatch_is_reissued_and_the_result_is_the_uncut_one() {
        let (f, os) = stack_and_rays(5_000);
        let (Some(a), Some(b)) = (gpu_isolated_or_skip(&f), gpu_isolated_or_skip(&f)) else {
            return;
        };
        a.set_dispatch_target(std::time::Duration::from_nanos(1));
        let small = a.march_batch_decided(&os, -Vec3::Z, 10.0).unwrap();
        let sa = a.last_march_stats();
        assert_eq!(
            (sa.cut_dispatches, sa.reissued_rays, sa.smallest_reissue),
            (0, 0, 0),
            "{sa:?}"
        );
        assert!(
            small.iter().any(|m| matches!(m, MarchResult::Hit(_))),
            "no hits: the scene is wrong"
        );
        b.control.lock().unwrap().cut = (1, 1);
        let cut = b.march_batch_decided(&os, -Vec3::Z, 10.0).unwrap();
        let sb = b.last_march_stats();
        let first = sb.dispatches[0].0;
        assert!(
            first > WG as usize,
            "the first dispatch was not larger than one workgroup: {first}"
        );
        assert_eq!(sb.cut_dispatches, 1, "{sb:?}");
        assert_eq!(sb.reissued_rays, (first - WG as usize) as u64, "{sb:?}");
        let reissues = &sb.dispatches[1..];
        assert!(
            reissues.iter().all(|d| d.0 <= first / 2),
            "a re-issue over half the cut size: {sb:?}"
        );
        assert_eq!(
            reissues.iter().map(|d| d.0).sum::<usize>(),
            os.len() - WG as usize,
            "the re-issues are not exactly the unwritten rays: {sb:?}"
        );
        assert_eq!(
            sb.smallest_reissue,
            reissues.iter().map(|d| d.0).min().unwrap(),
            "{sb:?}"
        );
        let differ = (0..os.len()).filter(|&i| small[i] != cut[i]).count();
        assert_eq!(
            differ,
            0,
            "{differ} of {} rays differ after the re-issue",
            os.len()
        );
    }

    /// A device that cuts every dispatch: after MAX_REISSUE_ROUNDS the march is the typed error naming the rays
    /// left, and every cut is counted (never a result with unwritten slots read as misses).
    #[test]
    #[allow(clippy::unwrap_used)]
    fn a_device_that_always_cuts_is_a_typed_error_after_the_rounds() {
        let (f, os) = stack_and_rays(3_000);
        let Some(g) = gpu_isolated_or_skip(&f) else {
            return;
        };
        // zero workgroups: the dispatch writes nothing, every round
        g.control.lock().unwrap().cut = (0, u32::MAX);
        match g.march_batch_decided(&os, -Vec3::Z, 10.0) {
            Err(GpuError::DispatchLeftUnwritten {
                unwritten,
                rays,
                rounds,
            }) => {
                assert_eq!(rounds, super::MAX_REISSUE_ROUNDS);
                assert_eq!(unwritten, rays, "unwritten {unwritten} of {rays}");
            }
            other => panic!("not the typed error: {other:?}"),
        }
        let st = g.last_march_stats();
        assert!(
            st.cut_dispatches > u64::from(super::MAX_REISSUE_ROUNDS),
            "{st:?}"
        );
        // every round re-issues all the rays it was given: 3000 x the rounds
        assert_eq!(
            st.reissued_rays,
            os.len() as u64 * u64::from(super::MAX_REISSUE_ROUNDS + 1),
            "{st:?}"
        );
        assert!(st.smallest_reissue > 0, "{st:?}");
    }

    /// The crossing check pairs the current and previous live lists by a merge, which needs both ascending: a shader
    /// whose list sort is turned around (descending) must make the march an error, never pair the wrong sheets.
    /// Oracle: the same rays on the unedited shader hit (the scene is deep enough that every ray has several sheets).
    #[test]
    #[allow(clippy::unwrap_used)]
    fn a_live_list_out_of_order_is_an_error_not_a_wrong_pairing() {
        let (f, os) = stack_and_rays(2_000);
        let Some(ok) = gpu_or_skip(&f) else { return };
        let good = ok.march_batch_decided(&os, -Vec3::Z, 10.0).unwrap();
        assert!(
            good.iter().any(|m| matches!(m, MarchResult::Hit(_))),
            "no hits: the scene is wrong"
        );
        let sort = "if (j == 0u || LL[j - 1u] <= x) { break; }";
        let bad = GpuSheetField::build_on(
            &f,
            &|src: String| {
                assert_eq!(src.matches(sort).count(), 1, "the sort line moved");
                src.replace(sort, "if (j == 0u || LL[j - 1u] >= x) { break; }")
            },
            false,
        )
        .unwrap();
        match bad.march_batch_decided(&os, -Vec3::Z, 10.0) {
            Err(e) => assert!(
                e.to_string().contains("not ascending"),
                "another error: {e}"
            ),
            Ok(_) => panic!("a march with descending live lists returned results"),
        }
    }

    /// A dispatch that runs but covers only part of the rays (one workgroup for 3 workgroups of input) leaves the
    /// rest unwritten: the read is an error naming them, never a miss decoded from an untouched slot.
    #[test]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    fn results_a_dispatch_did_not_write_are_an_error_not_misses() {
        let lv = level_from_fn(
            Vec3::new(-2.0, -2.0, -1.0),
            0.25,
            [2, 2, 1],
            |_c, _e| true,
            |p| vec![p.z, (p.x.abs().max(p.y.abs())) - 1.0],
        )
        .unwrap();
        let f = SheetField::new(vec![sheet(vec![lv]).unwrap()], ValidRule::CellV1);
        let Some(g) = mark(GpuSheetField::new_isolated(&f)) else {
            return;
        };
        let n = 3 * WG as usize;
        // two vec4s a ray: the origin and its start step, then t, tprev and the floor flag (a fresh ray)
        let input: Vec<[f32; 4]> = (0..n)
            .flat_map(|_| [[0.3f32, 0.2, 0.5, 0.0], [0.0; 4]])
            .collect();
        let u = g.uniforms(n as u32, 64, -Vec3::Z, 2.0);
        let full = g.run_groups(&g.march_pipeline, &input, 4, u, None).unwrap();
        assert_eq!(full.len(), 4 * n);
        let part = g.run_groups(&g.march_pipeline, &input, 4, u, Some(1));
        match part {
            Err(e) => assert!(
                e.to_string().contains(&format!(
                    "{} of {n} results unwritten (first {WG})",
                    n - WG as usize
                )),
                "{e}"
            ),
            Ok(v) => panic!(
                "{} results read from a dispatch that wrote {WG}",
                v.len() / 4
            ),
        }
    }

    fn compiles_of(text: &str) -> usize {
        super::lock_recovering(&super::SHARED_COMPILES, "the compile counts")
            .as_ref()
            .and_then(|m| m.get(text).copied())
            .unwrap_or(0)
    }

    /// The shared cache compiles one program text once, also when two threads build fields of that text at once (the
    /// lookup and the compile are under one lock). The text is made unique to this test by a comment, so the count is
    /// this test's alone.
    #[test]
    fn two_threads_building_the_same_program_compile_it_once() {
        let (f, _) = stack_and_rays(64);
        let tag = "// program cache test: two threads, one text\n";
        let edit = |src: String| format!("{tag}{src}");
        let built: Vec<Result<GpuSheetField, crate::compiled::GpuError>> =
            std::thread::scope(|sc| {
                let a = sc.spawn(|| GpuSheetField::build_on(&f, &edit, false));
                let b = sc.spawn(|| GpuSheetField::build_on(&f, &edit, false));
                vec![a.join().unwrap(), b.join().unwrap()]
            });
        let built: Vec<GpuSheetField> = built.into_iter().filter_map(mark).collect();
        if built.len() < 2 {
            return;
        }
        let max_live = built[0].max_live;
        let text = edit(super::march_shader_margin(max_live, f.step_margin()));
        assert_eq!(
            compiles_of(&text),
            1,
            "the same program text was compiled more than once"
        );
        assert!(
            built[0].context().same_device(built[1].context()),
            "two fields of one program text are on different devices"
        );
    }

    /// A field whose program text differs only in the march body (an edit that moves every hit 1 mm along the ray)
    /// gets its own program: its hits are the other field's plus 1, and each text was compiled once. The tooth: a cache
    /// keyed by less than the whole text (max_live and the margin, or a prefix) would hand the second field the first's
    /// program, and the hits would be equal.
    /// wip branch only: one WARP diagnostic case per run, chosen by ALICE_SDF_DIAG_CASE (values | eval | one_ray |
    /// probe); every case builds through `build_on` (no admission, so it runs where the speed table has no row) and
    /// prints `gpu-test: ran` and STEP markers. Not for main.
    #[test]
    fn diag_warp_first_march() {
        let Ok(case) = std::env::var("ALICE_SDF_DIAG_CASE") else {
            return;
        };
        let step = |s: &str| {
            use std::io::Write;
            eprintln!("STEP {s}");
            let _ = std::io::stderr().flush();
        };
        step(&format!("start case={case}"));
        let (f, os) = if case == "probe" {
            (
                super::speed_probe_field(4.0).unwrap(),
                vec![Vec3::new(-5.0, 0.003, 0.02)],
            )
        } else {
            let (stack, os) = stack_and_rays(2_000);
            // run 20 arm c: ALICE_SDF_DIAG_FIELD=stack64 marches the 64-sheet stack (max_live exactly 64) with the same rays
            match std::env::var("ALICE_SDF_DIAG_FIELD").as_deref() {
                Ok("stack64") => (square_stack(64, 0.001), os),
                Ok(other) => panic!("ALICE_SDF_DIAG_FIELD={other}: unknown field"),
                Err(_) => (stack, os),
            }
        };
        step(&format!(
            "field sheets={} rays={}",
            f.sheets.len(),
            os.len()
        ));
        for (si, sh) in f.sheets.iter().enumerate() {
            for (li, lv) in sh.levels.iter().enumerate() {
                for (ci, ch) in lv.channels.iter().enumerate() {
                    let kept = ch.rows.iter().filter(|r| **r >= 0).count();
                    step(&format!(
                        "chan sheet={si} level={li} ch={ci} nodes={} rows={} kept={kept} coarse_reached={}",
                        ch.nodes,
                        ch.rows.len(),
                        kept > 0 && ch.nodes != crate::sheet_field::BAND && ch.nodes != crate::sheet_field::NODES as u32
                    ));
                }
            }
        }
        // case a: ALICE_SDF_DIAG_MARCH=empty returns at the top of march_main (the dispatch runs with every binding but
        // no march code)
        // case c' canary: ALICE_SDF_DIAG_MARCH=canary reads IX far past its end once (a known out-of-bounds read that
        // GPU-based validation must report, or its silence on the real march says nothing)
        let mode = std::env::var("ALICE_SDF_DIAG_MARCH").unwrap_or_default();
        let empty = mode == "empty";
        // run 21 positive control: ALICE_SDF_DIAG_MARCH=control writes a fixed value per ray right after the count
        // check, and reads every binding inside a branch on the ray's input that no ray takes (w = 12345; every input
        // here has w = 0), so the compilers keep every resource declaration of the real march
        // run 22: ALICE_SDF_DIAG_MARCH=control_broken is the control's mutant: the same body with one local declared
        // twice, which naga must refuse, so the control's own check has to come out red
        let control_broken = mode == "control_broken";
        let control = mode == "control" || control_broken;
        // run 22: a control that does not reach its exact check (the build refused, an early return, a panic) still
        // writes "compared=0" and exits non-zero, so it is a red result, never a missing one; the check itself sets
        // the counts; an exit happens here only for a control that is not correct
        struct CtrlGuard {
            on: bool,
            counts: std::cell::Cell<Option<(usize, usize)>>,
        }
        impl Drop for CtrlGuard {
            fn drop(&mut self) {
                if !self.on {
                    return;
                }
                let (compared, bad) = self.counts.get().unwrap_or((0, 0));
                if compared > 0 && bad == 0 {
                    return;
                }
                if self.counts.get().is_none() {
                    let line = "CTRL_CMP compared=0 mismatched=0 reason=check-not-reached";
                    eprintln!("STEP {line}");
                    if let Ok(p) = std::env::var("ALICE_SDF_DIAG_RESULT_FILE") {
                        // an earlier result line (an error) is kept after the count
                        let prev = std::fs::read_to_string(&p).unwrap_or_default();
                        let _ = std::fs::write(&p, format!("ran {line} prev=[{}]\n", prev.trim()));
                    }
                }
                eprintln!("STEP control not correct: compared={compared} mismatched={bad}, exit 3");
                std::process::exit(3);
            }
        }
        let ctrl_guard = CtrlGuard {
            on: control,
            counts: std::cell::Cell::new(None),
        };
        let canary = mode == "canary";
        // the debug layer's messages reach the log crate (wgpu-hal's handler): print them
        struct ErrLog;
        impl log::Log for ErrLog {
            fn enabled(&self, m: &log::Metadata) -> bool {
                // and the DX12 backend's debug lines, which name the shader compiler in use
                m.level() <= log::Level::Info
                    || (m.level() <= log::Level::Debug && m.target().starts_with("wgpu_hal::dx12"))
            }
            fn log(&self, r: &log::Record) {
                if self.enabled(r.metadata()) {
                    eprintln!("LOG {} {}: {}", r.level(), r.target(), r.args());
                }
            }
            fn flush(&self) {}
        }
        static LOGGER: ErrLog = ErrLog;
        if log::set_logger(&LOGGER).is_ok() {
            log::set_max_level(log::LevelFilter::Debug);
        }
        let head = "fn march_main(@builtin(global_invocation_id) gid: vec3<u32>) {";
        // case b: ALICE_SDF_DIAG_CUT=<name> ends march_main after one part of its body, writing a value computed from
        // the state so far (kind 99) so the part's work is used and cannot be dropped by the compiler
        let cut = std::env::var("ALICE_SDF_DIAG_CUT").unwrap_or_default();
        let ret = |v: &str| {
            format!("if (gid.x < 0xffffffffu) {{ OUT[4u * i] = vec4<f32>({v}, 99.0, 0.0, 0.0); return; }}")
        };
        // (name, anchor, insert before (false) or after (true) the anchor, value)
        // cuts inside the step loop fire from step ALICE_SDF_DIAG_CUT_STEP on (default 0); the value carries the step
        let cut_step: u32 = std::env::var("ALICE_SDF_DIAG_CUT_STEP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let ret_at = |v: &str| {
            format!(
                "if (step >= {cut_step}u) {{ OUT[4u * i] = vec4<f32>(f32(step) * 1000.0 + ({v}), 99.0, 0.0, 0.0); return; }}"
            )
        };
        let cuts: [(&str, &str, bool, String); 12] = [
            (
                "live0",
                "    let n0 = live_sheets(pp, &lv);\n",
                true,
                ret("f32(n0) + f32(lv[0]) * 0.001"),
            ),
            (
                "prev",
                "    var wbase = 0u;\n",
                false,
                ret("prev_g[0] + prev_s[0] + f32(n_prev)"),
            ),
            (
                "step_eval",
                "        let dd = eval_union(p).f;\n",
                true,
                ret("dd + t"),
            ),
            (
                "step_live",
                "        if (nl > MAX_LIVE) { overflow = true; break; }\n",
                true,
                ret("dd + f32(nl) + f32(lv[0])"),
            ),
            (
                // returns before the step loop on a uniform the compiler cannot know (count >= 1 for any dispatch): the
                // whole loop is still compiled, no step runs; a crash here is at compile / dispatch time, not in the loop
                "loop_gate",
                "    for (var step = step0; step < U.steps; step = step + 1u) { if (!tick()) { break; }\n",
                false,
                "if (U.count != 0u) { OUT[4u * i] = vec4<f32>(t + 0.25, 99.0, 0.0, 0.0); return; }".to_string(),
            ),
            (
                "li_sample",
                "            let cs = sample_sheet(k, p, 2u);\n",
                true,
                ret_at("cs.g"),
            ),
            (
                "jp_walk",
                "            if (jp >= n_prev || prev_k[jp] != k) { continue; }\n",
                false,
                ret_at("f32(jp) + f32(n_prev) * 0.01"),
            ),
            (
                "floor_entry",
                "            if (floor_step) {\n",
                true,
                ret_at("gp + 0.5"),
            ),
            (
                "bisect_entry",
                "            var a = tprev; var b = t; var ga = gp;\n",
                false,
                ret_at("gp"),
            ),
            (
                "iter_end",
                "        tprev = t;\n",
                false,
                ret_at("t + f32(n_cur) * 0.01"),
            ),
            (
                "step_tail",
                "        if (t >= U.tmax) { kind = 0; break; }\n",
                false,
                ret_at("t"),
            ),
            (
                "after_loop",
                "    var nrm = vec3<f32>(0.0, 0.0, 1.0);\n",
                false,
                ret("t + f32(kind) + f32(own)"),
            ),
        ];
        let canary_empty = mode == "canary_empty";
        let edit = move |src: String| {
            let out = if control {
                let count_check = "    let i = gid.x;\n    if (i >= U.count) { return; }\n";
                let at = src.find(head).expect("march_main head");
                assert_eq!(
                    src[at..].find(count_check),
                    Some(head.len() + 1),
                    "march_main does not start with the count check"
                );
                let body = "    let ctl_o = INPUT[2u * i];\n    \
                     var ctl_b = vec4<f32>(0.0);\n    \
                     if (ctl_o.w == 12345.0) {\n        \
                     let ctl_s = SHEETS[i % max(U.n_sheets, 1u)];\n        \
                     let ctl_l = LEVELS[ctl_s.level_start];\n        \
                     ctl_b = vec4<f32>(ctl_s.hc + ctl_l.h + SC[i] + U.tmax, f32(IX[i] ^ QW[i]), f32(ctl_l.rows_off[1].x), 1.0);\n    \
                     }\n    \
                     OUT[4u * i] = vec4<f32>(f32(i), 77.0, ctl_o.x, 0.0);\n    \
                     OUT[4u * i + 1u] = vec4<f32>(0.0);\n    \
                     OUT[4u * i + 2u] = vec4<f32>(0.0);\n    \
                     OUT[4u * i + 3u] = ctl_b;\n    \
                     if (gid.x < 0xffffffffu) { return; }\n";
                let body = if control_broken {
                    format!("    let ctl_o = 0u;\n{body}")
                } else {
                    body.to_string()
                };
                let cut_at = at + head.len() + 1 + count_check.len();
                format!("{}{body}{}", &src[..cut_at], &src[cut_at..])
            } else if empty || canary || canary_empty {
                assert_eq!(
                    src.matches(head).count(),
                    1,
                    "march_main head not found once"
                );
                let body = if empty {
                    "    if (gid.x < 0xffffffffu) { return; }".to_string()
                } else if canary {
                    "    if (gid.x == 0u && IX[0x0ffffff0u] == 0x5a5a5a5au) { OUT[0] = vec4<f32>(1.0); }".to_string()
                } else {
                    "    if (gid.x == 0u) { OUT[0] = vec4<f32>(f32(IX[0x0ffffff0u]), 98.0, 0.0, 0.0); }\n    \
                     if (gid.x < 0xffffffffu) { return; }"
                        .to_string()
                };
                src.replace(head, &format!("{head}\n{body}"))
            } else if let Some((_, anchor, after, v)) = cuts.iter().find(|c| c.0 == cut) {
                let at = src.find(head).expect("march_main head");
                let rel = src[at..]
                    .find(anchor)
                    .unwrap_or_else(|| panic!("cut {cut}: anchor not in march_main"));
                assert_eq!(
                    src[at..].matches(anchor).count(),
                    1,
                    "cut {cut}: anchor not once in march_main"
                );
                let pos = at + rel + if *after { anchor.len() } else { 0 };
                let indent = &anchor[..anchor.len() - anchor.trim_start().len()];
                format!("{}{indent}{v}\n{}", &src[..pos], &src[pos..])
            } else {
                assert!(cut.is_empty(), "unknown cut {cut}");
                src
            };
            // case 2: ALICE_SDF_DIAG_MAX_LIVE=<n> resizes the march's local arrays (the program's max_live) to n
            let mut out = out;
            if let Ok(n) = std::env::var("ALICE_SDF_DIAG_MAX_LIVE") {
                let key = "const MAX_LIVE: u32 = ";
                let at = out.find(key).expect("MAX_LIVE const") + key.len();
                let m: String = out[at..].chars().take_while(char::is_ascii_digit).collect();
                let before = out.matches(&format!("<u32, {m}>")).count()
                    + out.matches(&format!("<f32, {m}>")).count();
                out = out
                    .replace(&format!("{key}{m}u;"), &format!("{key}{n}u;"))
                    .replace(&format!("<u32, {m}>"), &format!("<u32, {n}>"))
                    .replace(&format!("<f32, {m}>"), &format!("<f32, {n}>"));
                eprintln!("STEP max_live {m} -> {n}, {before} arrays resized");
                assert!(before >= 11, "max_live arrays found {before}");
            }
            // run 8: ALICE_SDF_DIAG_KINK=<part> removes one part of kink_exact (the loops run their body once, for
            // the first face or segment; the private writes are dropped), or, for `few`, keeps kink_exact whole but
            // drops its call in sample_sheet, so it is inlined only through exact_s_here (a size control)
            let kink = std::env::var("ALICE_SDF_DIAG_KINK").unwrap_or_default();
            let parts: &[(&str, &str, &str)] = &[
                (
                    "tri_loop",
                    "    for (var i = 0u; i < MAX_KINK_TRIS; i = i + 1u) { if (!tick()) { break; }\n        if (i >= ntri) { break; }\n",
                    "    { let i = 0u;\n",
                ),
                (
                    "seg_loop",
                    "            for (var i = 0u; i < MAX_KINK_SEGS; i = i + 1u) { if (!tick()) { break; }\n                if (i >= nseg) { break; }\n",
                    "            { let i = 0u;\n",
                ),
                (
                    "priv",
                    "    if (fb == NONE) { k_face = NONE; return vec4<f32>(1e3, 1e3, 1e3, f32(rc.w)); }\n    k_face = (fb - (hdr + IX[hdr + 5u])) / 16u;\n    k_q = q;\n",
                    "    if (fb == NONE) { return vec4<f32>(1e3, 1e3, 1e3, f32(rc.w)); }\n",
                ),
                (
                    "few",
                    "            if (rc.x == 1u) {\n                let e = kink_exact(sh.p0, rc, p);\n",
                    "            if (rc.x == 1u) {\n                let e = vec4<f32>(0.0, 0.0, 1e3, f32(rc.w));\n",
                ),
            ];
            if !kink.is_empty() {
                let (_, from, to) = parts
                    .iter()
                    .find(|x| x.0 == kink)
                    .unwrap_or_else(|| panic!("no kink part {kink}"));
                assert_eq!(
                    out.matches(from).count(),
                    1,
                    "kink part {kink}: text not once"
                );
                out = out.replace(from, to);
                eprintln!(
                    "STEP kink {kink}: {} kink_exact call(s) left",
                    out.matches("kink_exact(").count() - 1
                );
            }
            // run 9: ALICE_SDF_DIAG_KINK_RANGE=<part> removes kink_exact's text from a start anchor to an end anchor
            // (the end anchor kept unless the part consumes it) and puts the replacement there
            let range = std::env::var("ALICE_SDF_DIAG_KINK_RANGE").unwrap_or_default();
            let ranges: &[(&str, &str, &str, bool, &str)] = &[
                (
                    "feat",
                    "    if (feat >= 0.5 && feat < 3.5) {\n",
                    "    var s = 0.0;\n    var db = 0.0;\n",
                    false,
                    "",
                ),
                (
                    "sdb",
                    "    if ((rc.w & 2u) != 0u) {\n        if (bnd) { s = dot(r, nb); }",
                    "    return vec4<f32>(s, db, ud, f32(rc.w));\n",
                    false,
                    "",
                ),
                (
                    "tri_only",
                    "    if (fb == NONE) { k_face = NONE;",
                    "    return vec4<f32>(s, db, ud, f32(rc.w));\n",
                    true,
                    "    return vec4<f32>(best, 0.0, length(q), feat);\n",
                ),
            ];
            if !range.is_empty() {
                let (_, a, b, eat, to) = ranges
                    .iter()
                    .find(|x| x.0 == range)
                    .unwrap_or_else(|| panic!("no kink range {range}"));
                assert_eq!(
                    out.matches(a).count(),
                    1,
                    "kink range {range}: start not once"
                );
                assert_eq!(
                    out.matches(b).count(),
                    1,
                    "kink range {range}: end not once"
                );
                let i = out.find(a).unwrap();
                let j = out.find(b).unwrap();
                assert!(i < j, "kink range {range}: end before start");
                let j = if *eat { j + b.len() } else { j };
                eprintln!("STEP kink range {range}: {} chars removed", j - i);
                out = format!("{}{to}{}", &out[..i], &out[j..]);
            }
            // run 10: ALICE_SDF_DIAG_OUT_MUT=1 writes t + 1 for every ray (the CPU comparison must count every hit)
            if std::env::var_os("ALICE_SDF_DIAG_OUT_MUT").is_some() {
                let line = "    OUT[4u * i] = vec4<f32>(t, f32(kind), f32(own), miss);";
                assert_eq!(out.matches(line).count(), 1, "the march output line moved");
                out = out.replace(
                    line,
                    "    OUT[4u * i] = vec4<f32>(t + 1.0, f32(kind), f32(own), miss);",
                );
                eprintln!("STEP out mutant applied");
            }
            // run 23: the function's body as (open brace, close brace) byte offsets, and an identifier replaced
            // as a whole word inside a range (the declaration removal units below work on one function each)
            fn fn_body(src: &str, name: &str) -> (usize, usize) {
                let sig = format!("\nfn {name}(");
                assert_eq!(src.matches(&sig).count(), 1, "fn {name} not once");
                let at = src.find(&sig).unwrap();
                let open = at + src[at..].find('{').unwrap();
                let mut depth = 0usize;
                for (i, ch) in src[open..].char_indices() {
                    match ch {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                return (open, open + i);
                            }
                        }
                        _ => {}
                    }
                }
                panic!("fn {name}: no closing brace");
            }
            fn ident_in(src: &str, lo: usize, hi: usize, from: &str, to: &str) -> (String, usize) {
                let word =
                    |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
                let mut outs = String::with_capacity(src.len() + 64);
                outs.push_str(&src[..lo]);
                let mut n = 0usize;
                let mut i = lo;
                while i < hi {
                    if src[i..].starts_with(from)
                        && !word(src[..i].chars().next_back())
                        && !word(src[i + from.len()..].chars().next())
                    {
                        outs.push_str(to);
                        i += from.len();
                        n += 1;
                    } else {
                        let c = src[i..].chars().next().unwrap();
                        outs.push(c);
                        i += c.len_utf8();
                    }
                }
                outs.push_str(&src[hi..]);
                (outs, n)
            }
            // run 23: ALICE_SDF_DIAG_DECL_OUT=<unit>[,<unit>] takes one local array declaration of the march out of
            // function scope (a module-scope private array, the same element type and length), so its alloca is
            // gone from the DXIL while the code keeps its shape; only the control's never-run code is changed, so
            // only the declarations matter (tail is applied last, below)
            let decl_out: Vec<String> = std::env::var("ALICE_SDF_DIAG_DECL_OUT")
                .unwrap_or_default()
                .split(',')
                .filter(|x| !x.is_empty())
                .map(str::to_string)
                .collect();
            for unit in &decl_out {
                let (func, decl, name) = match unit.as_str() {
                    "arr_vals" => (
                        "sample_sheet",
                        "        var vals = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);\n",
                        "vals",
                    ),
                    "arr_cc" => ("s_cell", "    var cc: array<f32, 8>;\n", "cc"),
                    "tail" => continue,
                    other => panic!("ALICE_SDF_DIAG_DECL_OUT={other}: unknown unit"),
                };
                let (lo, hi) = fn_body(&out, func);
                assert_eq!(
                    out[lo..hi].matches(decl).count(),
                    1,
                    "{unit}: declaration not once in {func}"
                );
                let at = lo + out[lo..hi].find(decl).unwrap();
                let indent = &decl[..decl.len() - decl.trim_start().len()];
                let init = format!("{indent}dcl_{name} = array<f32, 8>();\n");
                let grow = init.len() as isize - decl.len() as isize;
                out = format!("{}{init}{}", &out[..at], &out[at + decl.len()..]);
                let hi = (hi as isize + grow) as usize;
                let (o2, n) = ident_in(&out, lo, hi, name, &format!("dcl_{name}"));
                assert!(n >= 2, "{unit}: {n} uses of {name}");
                let sig = format!("\nfn {func}(");
                out = o2.replacen(
                    &sig,
                    &format!("\nvar<private> dcl_{name}: array<f32, 8>;\n{sig}"),
                    1,
                );
                eprintln!("STEP decl_out {unit}: {name} -> module private, {n} uses");
            }
            // run 10 (b): ALICE_SDF_DIAG_LV_PTR=1 takes the three LEVELS[i] loads through a pointer, so the
            // whole 208-byte level record is not copied into a local (naga 24 needs (*lv).field on a let pointer;
            // march_main's own `lv` array is only used as lv[..] and &lv, so \blv\. names only these three)
            // run 23: or a comma list of the functions whose load goes through the pointer (exact_s_here,
            // sample_sheet, s_cell), so the three copies are separate declaration units
            if let Ok(v) = std::env::var("ALICE_SDF_DIAG_LV_PTR") {
                let load = "let lv = LEVELS[sh.level_start + li];";
                assert_eq!(out.matches(load).count(), 3, "LEVELS loads");
                let funcs: Vec<&str> = if v == "1" {
                    vec!["exact_s_here", "sample_sheet", "s_cell"]
                } else {
                    v.split(',').filter(|x| !x.is_empty()).collect()
                };
                let mut uses = 0usize;
                for func in &funcs {
                    let (lo, hi) = fn_body(&out, func);
                    assert_eq!(
                        out[lo..hi].matches(load).count(),
                        1,
                        "LEVELS load not once in {func}"
                    );
                    let at = lo + out[lo..hi].find(load).unwrap();
                    let ptr = "let lv = &LEVELS[sh.level_start + li];";
                    out = format!("{}{ptr}{}", &out[..at], &out[at + load.len()..]);
                    let hi = hi + 1;
                    // `lv.` as a whole word: march_main's own lv is never followed by a dot
                    let mut s2 = String::with_capacity(out.len() + 256);
                    s2.push_str(&out[..lo]);
                    let b = out.as_bytes();
                    let mut i = lo;
                    let mut n = 0usize;
                    while i < hi {
                        let word_start = !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
                        if word_start && out[i..].starts_with("lv.") {
                            s2.push_str("(*lv).");
                            i += 3;
                            n += 1;
                        } else {
                            let c = out[i..].chars().next().unwrap();
                            s2.push(c);
                            i += c.len_utf8();
                        }
                    }
                    s2.push_str(&out[hi..]);
                    out = s2;
                    assert!(n >= 5, "lv member uses in {func}: {n}");
                    uses += n;
                    eprintln!("STEP lv_ptr {func}: {n} member uses");
                }
                eprintln!("STEP lv_ptr {} loads, {uses} member uses", funcs.len());
            }
            // case 3: ALICE_SDF_DIAG_STUB=<fn>[,<fn>] replaces whole function bodies (the call sites stay), so the
            // compiled program loses that function's code; the stubs return a value of the right type
            for name in std::env::var("ALICE_SDF_DIAG_STUB")
                .unwrap_or_default()
                .split(',')
                .filter(|x| !x.is_empty())
            {
                let body = match name {
                    "walk_first_root" => "return vec3<f32>(0.0, tb, 0.0);",
                    "kink_exact" => "return vec4<f32>(0.0);",
                    "sample_sheet" => "var r: Sample; return r;",
                    "crossing_inside" => "return false;",
                    "k_closest" => "return vec4<f32>(a, 0.0);",
                    _ => panic!("no stub for {name}"),
                };
                let sig = format!("\nfn {name}(");
                assert_eq!(out.matches(&sig).count(), 1, "fn {name} not once");
                let open =
                    out.find(&sig).unwrap() + out[out.find(&sig).unwrap()..].find('{').unwrap();
                let mut depth = 0usize;
                let mut close = open;
                for (i, ch) in out[open..].char_indices() {
                    match ch {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                close = open + i;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                assert!(close > open, "fn {name}: body end not found");
                eprintln!("STEP stub {name}: {} chars removed", close - open);
                out = format!("{}{{ {body} }}{}", &out[..open], &out[close + 1..]);
            }
            // run 11 (x): ALICE_SDF_DIAG_PAD=<n> puts n dependent fma statements into the kink_exact stub; they run
            // on every call, and their value is selected only when pw.x > 3e38 (never for a finite point), so the
            // output is the stub's. Only the program's size changes (kink_exact is inlined about 30 times)
            if let Some(n) = std::env::var("ALICE_SDF_DIAG_PAD")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
            {
                let stub = "fn kink_exact(hdr: u32, rc: vec4<u32>, pw: vec3<f32>) -> vec4<f32> { return vec4<f32>(0.0); }";
                assert_eq!(
                    out.matches(stub).count(),
                    1,
                    "pad: the kink_exact stub not once"
                );
                let mut body = String::from("fn kink_exact(hdr: u32, rc: vec4<u32>, pw: vec3<f32>) -> vec4<f32> {\n    var pad_acc = pw.x;\n");
                for j in 0..n {
                    let c = if j % 2 == 0 { "pw.y" } else { "pw.z" };
                    body.push_str(&format!("    pad_acc = fma(pad_acc, 1.0001, {c});\n"));
                }
                body.push_str("    return vec4<f32>(select(0.0, pad_acc, pw.x > 3.0e38));\n}");
                out = out.replace(stub, &body);
                eprintln!("STEP pad {n} statements in the kink_exact stub");
            }
            // run 11 (y): ALICE_SDF_DIAG_NRM_LOOP=1 takes march_main's six normal samples through one sample_sheet
            // call in a loop of six (the same points, the same subtraction order), so FXC inlines sample_sheet (and
            // the kink_exact inside it) five times fewer; kink_exact itself is untouched
            // run 11c: ALICE_SDF_DIAG_NRM_LOOP=v1 takes the six samples in the same loop without any dynamic index
            // (six scalars set under `if (nq == k)`, the offset chosen per axis with select); v2 is v1 with the loop
            // in a helper fn that march_main calls once; 1 or v3 is the 11b loop above (local arrays, dynamic index)
            if let Ok(variant) = std::env::var("ALICE_SDF_DIAG_NRM_LOOP") {
                let from = concat!(
                    "        let n = vec3<f32>(\n",
                    "            sample_sheet(own, p + vec3<f32>(e, 0.0, 0.0), 2u).s - sample_sheet(own, p - vec3<f32>(e, 0.0, 0.0), 2u).s,\n",
                    "            sample_sheet(own, p + vec3<f32>(0.0, e, 0.0), 2u).s - sample_sheet(own, p - vec3<f32>(0.0, e, 0.0), 2u).s,\n",
                    "            sample_sheet(own, p + vec3<f32>(0.0, 0.0, e), 2u).s - sample_sheet(own, p - vec3<f32>(0.0, 0.0, e), 2u).s);\n",
                );
                // run 11b: the loop's checked bound is U.steps (a host value with a stated maximum), it ticks first
                // like every march loop, and it leaves at 6u + (U.steps >> 31u), which is 6 for every dispatch
                // (steps < 2^31) but which FXC cannot fold, so it cannot unroll the loop back into six copies
                let to = concat!(
                    "        var nrm_sp: array<f32, 6>;\n",
                    "        let nrm_n = 6u + (U.steps >> 31u);\n",
                    "        for (var nq = 0u; nq < U.steps; nq = nq + 1u) { if (!tick()) { break; }\n",
                    "            if (nq >= nrm_n) { break; }\n",
                    "            var noff = vec3<f32>(0.0);\n",
                    "            noff[nq / 2u] = e;\n",
                    "            let np = select(p - noff, p + noff, (nq & 1u) == 0u);\n",
                    "            nrm_sp[nq] = sample_sheet(own, np, 2u).s;\n",
                    "        }\n",
                    "        let n = vec3<f32>(nrm_sp[0] - nrm_sp[1], nrm_sp[2] - nrm_sp[3], nrm_sp[4] - nrm_sp[5]);\n",
                );
                // the scalar loop body of v1 and v2 (`{i}` is the indent): no local array, no dynamic index
                let scalar = |i: &str| {
                    format!(
                        "{i}var nrm_s0 = 0.0; var nrm_s1 = 0.0; var nrm_s2 = 0.0; var nrm_s3 = 0.0; var nrm_s4 = 0.0; var nrm_s5 = 0.0;\n\
                         {i}let nrm_n = 6u + (U.steps >> 31u);\n\
                         {i}for (var nq = 0u; nq < U.steps; nq = nq + 1u) {{ if (!tick()) {{ break; }}\n\
                         {i}    if (nq >= nrm_n) {{ break; }}\n\
                         {i}    let nax = nq / 2u;\n\
                         {i}    let noff = vec3<f32>(select(0.0, e, nax == 0u), select(0.0, e, nax == 1u), select(0.0, e, nax == 2u));\n\
                         {i}    let np = select(p - noff, p + noff, (nq & 1u) == 0u);\n\
                         {i}    let sv = sample_sheet(own, np, 2u).s;\n\
                         {i}    if (nq == 0u) {{ nrm_s0 = sv; }} else if (nq == 1u) {{ nrm_s1 = sv; }} else if (nq == 2u) {{ nrm_s2 = sv; }} \
                         else if (nq == 3u) {{ nrm_s3 = sv; }} else if (nq == 4u) {{ nrm_s4 = sv; }} else {{ nrm_s5 = sv; }}\n\
                         {i}}}\n"
                    )
                };
                let (to, helper) = match variant.as_str() {
                    "1" | "v3" => (to.to_string(), String::new()),
                    // run 11d: v4 is v3 with the offset built by select (only the array write stays dynamic);
                    // v5 is v1 with the offset written at a dynamic vector component (only that write is dynamic)
                    "v4" => {
                        let dynv = "            var noff = vec3<f32>(0.0);\n            noff[nq / 2u] = e;\n";
                        let sel = "            let nax = nq / 2u;\n            \
                                   let noff = vec3<f32>(select(0.0, e, nax == 0u), select(0.0, e, nax == 1u), select(0.0, e, nax == 2u));\n";
                        assert_eq!(to.matches(dynv).count(), 1, "nrm_loop v4: the dynamic offset not once");
                        (to.replace(dynv, sel), String::new())
                    }
                    "v5" => {
                        let body = scalar("        ");
                        let sel = "            let noff = vec3<f32>(select(0.0, e, nax == 0u), select(0.0, e, nax == 1u), select(0.0, e, nax == 2u));\n";
                        let dynv = "            var noff = vec3<f32>(0.0);\n            noff[nax] = e;\n";
                        assert_eq!(body.matches(sel).count(), 1, "nrm_loop v5: the select offset not once");
                        (
                            format!(
                                "{}        let n = vec3<f32>(nrm_s0 - nrm_s1, nrm_s2 - nrm_s3, nrm_s4 - nrm_s5);\n",
                                body.replace(sel, dynv)
                            ),
                            String::new(),
                        )
                    }
                    "v1" => (
                        format!(
                            "{}        let n = vec3<f32>(nrm_s0 - nrm_s1, nrm_s2 - nrm_s3, nrm_s4 - nrm_s5);\n",
                            scalar("        ")
                        ),
                        String::new(),
                    ),
                    "v2" => (
                        "        let n = nrm_samples(own, p, e);\n".to_string(),
                        format!(
                            "\nfn nrm_samples(own: u32, p: vec3<f32>, e: f32) -> vec3<f32> {{\n{}    \
                             return vec3<f32>(nrm_s0 - nrm_s1, nrm_s2 - nrm_s3, nrm_s4 - nrm_s5);\n}}\n",
                            scalar("    ")
                        ),
                    ),
                    _ => panic!("no nrm_loop variant {variant}"),
                };
                assert_eq!(
                    out.matches(from).count(),
                    1,
                    "nrm_loop: the normal block not once"
                );
                let before = out.matches("sample_sheet(").count();
                out = out.replace(from, &to);
                out.push_str(&helper);
                eprintln!(
                    "STEP nrm_loop {variant} sample_sheet calls {before} -> {}",
                    out.matches("sample_sheet(").count()
                );
            }
            // arm b2: ALICE_SDF_DIAG_LIST=scratch takes the march's live lists out of function-local arrays into the
            // per-ray storage scratch (the law-preserving form, checked bit for bit against the local form on lavapipe)
            if std::env::var("ALICE_SDF_DIAG_LIST").as_deref() == Ok("scratch") {
                let key = "const MAX_LIVE: u32 = ";
                let at = out.find(key).expect("MAX_LIVE const") + key.len();
                let m: u32 = out[at..]
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect::<String>()
                    .parse()
                    .expect("MAX_LIVE value");
                out = super::march_shader_scratch(&out, m).unwrap_or_else(|e| panic!("{e}"));
                eprintln!(
                    "STEP list scratch max_live={m} local arrays of {m} left: {}",
                    out.matches(&format!("<u32, {m}>")).count()
                        + out.matches(&format!("<f32, {m}>")).count()
                );
                // run 20 arm c mutants (the lavapipe teeth's two, on WARP): sign = the previous g read with its sign
                // flipped; slice = the per-ray slice base never set (every ray on one slice)
                let (from, to) = match std::env::var("ALICE_SDF_DIAG_LIST_MUT").as_deref() {
                    Err(_) => (String::new(), String::new()),
                    Ok("sign") => (
                        "fn prev_g_get(j: u32) -> f32 { return bitcast<f32>(SCR[scr_at(2u, j)]); }".to_string(),
                        "fn prev_g_get(j: u32) -> f32 { return bitcast<f32>(SCR[scr_at(2u, j)] ^ 0x80000000u); }"
                            .to_string(),
                    ),
                    Ok("slice") => ("    scr_base = i * (SCR_REGIONS * MAX_LIVE);\n".to_string(), String::new()),
                    Ok(other) => panic!("ALICE_SDF_DIAG_LIST_MUT={other}: unknown mutant"),
                };
                if !from.is_empty() {
                    assert_eq!(out.matches(&from).count(), 1, "list mutant anchor");
                    out = out.replace(&from, &to);
                    eprintln!("STEP list mutant applied");
                }
            }
            // run 23: DECL_OUT unit tail (control only) deletes march_main's code after the control's return, so
            // every declaration the march's own code brings goes (the helper functions are then never called)
            if decl_out.iter().any(|u| u == "tail") {
                assert!(control, "decl_out tail needs ALICE_SDF_DIAG_MARCH=control");
                let end = "    if (gid.x < 0xffffffffu) { return; }\n";
                let at = out.find(head).expect("march_main head");
                let from = at + out[at..].find(end).expect("control return") + end.len();
                let (open, close) = fn_body(&out, "march_main");
                assert!(
                    open < from && from <= close,
                    "control return outside march_main"
                );
                eprintln!(
                    "STEP decl_out tail: {} chars of march_main removed",
                    close - from
                );
                out = format!("{}{}", &out[..from], &out[close..]);
            }
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            out.hash(&mut h);
            if let Ok(dir) = std::env::var("ALICE_SDF_DIAG_DUMP_DIR") {
                std::fs::create_dir_all(&dir).expect("dump dir");
                std::fs::write(format!("{dir}/march.wgsl"), &out).expect("dump wgsl");
                #[cfg(windows)]
                {
                    use wgpu::naga;
                    let module = naga::front::wgsl::parse_str(&out).expect("dump: parse");
                    let info = naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .expect("dump: validate");
                    eprintln!("STEP naga validate ok (all flags, all capabilities)");
                    // SM 5.1 for FXC (the default compiler); run 20 arm a: SM 6.0 for DXC, timed on its own
                    for (sm, file) in [
                        (naga::back::hlsl::ShaderModel::V5_1, "march.hlsl"),
                        (naga::back::hlsl::ShaderModel::V6_0, "march_sm60.hlsl"),
                    ] {
                        let opts = naga::back::hlsl::Options {
                            shader_model: sm,
                            ..Default::default()
                        };
                        let mut hlsl = String::new();
                        naga::back::hlsl::Writer::new(&mut hlsl, &opts)
                            .write(&module, &info, None)
                            .expect("dump: hlsl");
                        std::fs::write(format!("{dir}/{file}"), &hlsl).expect("dump hlsl");
                        eprintln!("STEP dump hlsl {file} {} chars", hlsl.len());
                    }
                }
                // run 11: ALICE_SDF_DIAG_DUMP_ONLY=1 stops after the dump, before any shader reaches the device, so
                // FXC's slot count can be printed before the case runs
                if std::env::var_os("ALICE_SDF_DIAG_DUMP_ONLY").is_some() {
                    // run 11b: the crate's own loop checks on the edited text (the march build runs the same call),
                    // so a refused shader shows here, before any case is spent on it
                    match crate::gpu_loop_bound::require_bounded_under(
                        super::MARCH_KERNEL,
                        &wgpu::ShaderSource::Wgsl(out.clone().into()),
                        &super::march_maxima(),
                        Some(super::march_ceiling()),
                    ) {
                        Ok(r) => eprintln!("STEP loop check ok worst={}", r.worst),
                        Err(e) => eprintln!("STEP loop check refused {e}"),
                    }
                    eprintln!("STEP dump only, exit before the device");
                    std::process::exit(0);
                }
            }
            eprintln!(
                "STEP shader hash {:016x} len {} cut={cut:?} mode={mode:?}",
                h.finish(),
                out.len()
            );
            out
        };
        step(&format!(
            "march body empty={empty} canary={canary} canary_empty={canary_empty}"
        ));
        // run 18: a heartbeat while the field (module and pipelines) is built, so a stall inside pipeline creation
        // shows its length in the log, and the build's wall time
        let building = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let beat = {
            let building = std::sync::Arc::clone(&building);
            std::thread::spawn(move || {
                let t0 = std::time::Instant::now();
                while building.load(std::sync::atomic::Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    let s = t0.elapsed().as_secs();
                    if s > 0 && s % 30 == 0 && building.load(std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("STEP building {s}s");
                    }
                }
            })
        };
        let t_build = std::time::Instant::now();
        let g = GpuSheetField::build_on(&f, &edit, false);
        building.store(false, std::sync::atomic::Ordering::Relaxed);
        let _ = beat.join();
        step(&format!(
            "built ok={} build_ms={}",
            g.is_ok(),
            t_build.elapsed().as_millis()
        ));
        // run 15: the layer state as soon as the device exists, so a case that crashes later still records it
        step(&diag_layer_state());
        let Some(g) = mark(g) else { return };
        let limits = g.context().device().limits();
        let most = super::dispatch_cap(
            limits.max_compute_workgroups_per_dimension,
            u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size),
        );
        if let Ok(c) = g.control.lock() {
            step(&format!(
                "values ns_per_tick={} next={} target={:?} wait={:?} work_budget={} max_slices={} slice_steps={} \
                 spread_block={} most={most} max_live={} wg_per_dim={} binding={} buffer={} adapter={:?}",
                c.ns_per_tick,
                c.next,
                c.target,
                c.wait,
                c.work_budget,
                c.max_slices,
                c.slice_steps,
                c.spread_block,
                g.max_live(),
                limits.max_compute_workgroups_per_dimension,
                limits.max_storage_buffer_binding_size,
                limits.max_buffer_size,
                g.context().adapter_info().name,
            ));
        }
        // run 11: ALICE_SDF_DIAG_RESULT_FILE gets one line when the case reached its result; a crash leaves no file
        let mut result = String::new();
        match case.as_str() {
            "eval" => {
                let pts: Vec<Vec3> = os.iter().take(64).map(|o| *o - Vec3::Z).collect();
                step("eval");
                let r = g.eval_batch(&pts);
                step(&format!("evaluated ok={}", r.is_ok()));
            }
            "raw" => {
                // one ray through the march pipeline, its output read raw (a cut writes kind 99 and its value)
                step("raw march one ray");
                let input = [[os[0].x, os[0].y, os[0].z, 0.0], [0.0f32; 4]];
                // ALICE_SDF_DIAG_WAIT_MS: a longer wait for this one dispatch, so a slow march is read, not abandoned
                if let Some(ms) = std::env::var("ALICE_SDF_DIAG_WAIT_MS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                {
                    g.set_dispatch_wait(std::time::Duration::from_millis(ms));
                    step(&format!("wait set {ms} ms"));
                }
                let u = g.uniforms(1, 4096, -Vec3::Z, 10.0);
                let r = g.run(&g.march_pipeline, &input, 4, u);
                match &r {
                    Ok(v) => step(&format!(
                        "raw out0 {:?} bits {:08x}",
                        v[0],
                        v[0][0].to_bits()
                    )),
                    Err(e) => step(&format!("raw error {e}")),
                }
            }
            "cpu" => {
                // run 10 (b): the march output against the CPU march, under the GPU parity test's tolerance
                // (tests/test_sheet_field_gpu_parity.rs: same kind, t within 1e-3, same sheet)
                let k = std::env::var("ALICE_SDF_DIAG_CPU_RAYS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(64usize)
                    .min(os.len());
                if let Some(ms) = std::env::var("ALICE_SDF_DIAG_WAIT_MS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                {
                    g.set_dispatch_wait(std::time::Duration::from_millis(ms));
                    step(&format!("wait set {ms} ms"));
                }
                step(&format!("cpu compare {k} rays"));
                let r = g.march_batch_decided(&os[..k], -Vec3::Z, 10.0);
                match r {
                    Err(e) => {
                        step(&format!("cpu march error {e}"));
                        // run 20: an error is a result line of its own (the judge keeps it apart from a crash)
                        result = format!("ERR {e:?}");
                    }
                    Ok(gpu) => {
                        let steps = crate::sheet_field::decided_steps(10.0).unwrap();
                        let (mut compared, mut hits, mut bad) = (0usize, 0usize, 0usize);
                        for (o, b) in os[..k].iter().zip(&gpu) {
                            let a = f.march(*o, -Vec3::Z, 10.0, steps);
                            compared += 1;
                            let same = match (&a, b) {
                                (MarchResult::Hit(x), MarchResult::Hit(y)) => {
                                    hits += 1;
                                    (x.t - y.t).abs() <= 1e-3 && x.sheet == y.sheet
                                }
                                (x, y) => std::mem::discriminant(x) == std::mem::discriminant(y),
                            };
                            if !same {
                                bad += 1;
                                if bad <= 5 {
                                    step(&format!("cpu mismatch {o:?}: cpu {a:?} gpu {b:?}"));
                                }
                            }
                        }
                        step(&format!(
                            "CPU_CMP compared={compared} hits={hits} mismatched={bad}"
                        ));
                        result =
                            format!("ran CPU_CMP compared={compared} hits={hits} mismatched={bad}");
                    }
                }
            }
            "bytes" => {
                // run 11: the first ALICE_SDF_DIAG_CPU_RAYS rays (default 64) through one march dispatch, every output
                // word written to ALICE_SDF_DIAG_OUT_FILE, so two programs' outputs can be compared byte for byte
                let k = std::env::var("ALICE_SDF_DIAG_CPU_RAYS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(64usize)
                    .min(os.len());
                if let Some(ms) = std::env::var("ALICE_SDF_DIAG_WAIT_MS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                {
                    g.set_dispatch_wait(std::time::Duration::from_millis(ms));
                    step(&format!("wait set {ms} ms"));
                }
                // run 11b: ALICE_SDF_DIAG_HIT_RAYS=1 takes the first k rays the CPU march hits, so the comparison
                // covers hits (the normal is computed only for a hit)
                let rays: Vec<Vec3> = if std::env::var_os("ALICE_SDF_DIAG_HIT_RAYS").is_some() {
                    let steps = crate::sheet_field::decided_steps(10.0).unwrap();
                    os.iter()
                        .copied()
                        .filter(|o| {
                            matches!(f.march(*o, -Vec3::Z, 10.0, steps), MarchResult::Hit(_))
                        })
                        .take(k)
                        .collect()
                } else {
                    os[..k].to_vec()
                };
                let k = rays.len();
                step(&format!("bytes rays chosen {k}"));
                let mut input = Vec::with_capacity(2 * k);
                for o in &rays {
                    input.push([o.x, o.y, o.z, 0.0]);
                    input.push([0.0f32; 4]);
                }
                step(&format!("bytes march {k} rays"));
                let u = g.uniforms(k as u32, 4096, -Vec3::Z, 10.0);
                // run 12d: the uniform as uploaded, word by word, so a stale or unset field shows in the log
                let ub: &[u8] = bytemuck::bytes_of(&u);
                let words: Vec<String> = ub
                    .chunks(4)
                    .map(|w| format!("{:08x}", u32::from_le_bytes([w[0], w[1], w[2], w[3]])))
                    .collect();
                step(&format!(
                    "bytes uniform {} bytes {}",
                    ub.len(),
                    words.join(" ")
                ));
                match g.run(&g.march_pipeline, &input, 4, u) {
                    Ok(v) => {
                        let bytes: Vec<u8> = v
                            .iter()
                            .flatten()
                            .flat_map(|x| x.to_bits().to_le_bytes())
                            .collect();
                        let mut kinds = std::collections::BTreeMap::new();
                        for r in 0..k {
                            *kinds.entry(v[4 * r][1].to_bits()).or_insert(0usize) += 1;
                        }
                        let kinds: Vec<String> = kinds
                            .iter()
                            .map(|(b, c)| format!("{}:{c}", f32::from_bits(*b)))
                            .collect();
                        if let Ok(p) = std::env::var("ALICE_SDF_DIAG_OUT_FILE") {
                            std::fs::write(&p, &bytes).expect("out file");
                        }
                        let line = format!(
                            "BYTES_OUT rays={k} bytes={} kinds={}",
                            bytes.len(),
                            kinds.join(",")
                        );
                        step(&line);
                        result = format!("ran {line}");
                        if control {
                            // the control's exact output: (i, 77, origin x, 0) then three zero vec4s per ray
                            let (mut compared, mut bad) = (0usize, 0usize);
                            for (r, o) in rays.iter().enumerate() {
                                let want =
                                    [[r as f32, 77.0, o.x, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]];
                                for (q, w) in want.iter().enumerate() {
                                    for (a, b) in v[4 * r + q].iter().zip(w) {
                                        compared += 1;
                                        if a.to_bits() != b.to_bits() {
                                            bad += 1;
                                        }
                                    }
                                }
                            }
                            let c = format!("CTRL_CMP compared={compared} mismatched={bad}");
                            step(&c);
                            ctrl_guard.counts.set(Some((compared, bad)));
                            result = format!("ran {c} {line}");
                        }
                    }
                    Err(e) => {
                        step(&format!("bytes error {e}"));
                        result = format!("ERR {e:?}");
                    }
                }
            }
            "one_ray" => {
                step("march one ray");
                let r = g.march_batch_decided(&os[..1], -Vec3::Z, 10.0);
                step(&format!("marched one ray ok={}", r.is_ok()));
            }
            "probe" => {
                step("march probe ray");
                let r = g.march_batch_decided(&os, Vec3::X, 10.0);
                step(&format!("marched probe ray ok={}", r.is_ok()));
            }
            _ => {
                step("march");
                let r = g.march_batch_decided(&os, -Vec3::Z, 10.0);
                step(&format!("marched ok={}", r.is_ok()));
            }
        }
        step(&diag_layer_state());
        if !result.is_empty() {
            result = format!("{result} {}", diag_layer_state());
        }
        step("end");
        if let Ok(p) = std::env::var("ALICE_SDF_DIAG_RESULT_FILE") {
            if !result.is_empty() {
                std::fs::write(&p, format!("{result}\n")).expect("result file");
            }
        }
    }

    /// wip branch only, run 10 (a): a minimal shader with the march's pattern and nothing else. A storage array of
    /// 192-byte records holding five array<vec4<u32>, 2>; one function loads a whole record into a local (naga copies
    /// it field by field) and reads each array with a dynamic index; main calls it ALICE_SDF_DIAG_MIN_N times in a
    /// dependent chain, so FXC inlines N copies. 64 threads; each output is compared with the same chain on the CPU.
    /// ALICE_SDF_DIAG_MIN_MUT=1 adds 1 to every output (the comparison must then count 64 mismatches). Not for main.
    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "wip diagnostic: a module outside the sheet field's checks"
    )]
    fn diag_min_struct_copies() {
        let Some(n) = std::env::var("ALICE_SDF_DIAG_MIN_N")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        else {
            return;
        };
        use wgpu::util::DeviceExt as _;
        let mutant = std::env::var_os("ALICE_SDF_DIAG_MIN_MUT").is_some();
        let step = |s: &str| {
            use std::io::Write;
            eprintln!("STEP {s}");
            let _ = std::io::stderr().flush();
        };
        step(&format!("min start n={n} mutant={mutant}"));
        const M: u32 = 16;
        // record r: lo (4 f32), a..e (5 x 8 u32), nn (4 u32) = 48 words
        let words: Vec<u32> = (0..M)
            .flat_map(|r| {
                (0..48u32).map(move |w| {
                    if w < 4 {
                        (r as f32 + w as f32 * 0.25).to_bits()
                    } else {
                        r.wrapping_mul(2654435761)
                            .wrapping_add(w.wrapping_mul(40503))
                            >> 7
                    }
                })
            })
            .collect();
        let get = |i: u32, k: u32| -> u32 {
            let rec = &words[(i * 48) as usize..(i * 48 + 48) as usize];
            let mut v = 0u32;
            for a in 0..5u32 {
                v = v.wrapping_add(rec[(4 + a * 8 + k) as usize]);
            }
            v.wrapping_add(rec[44])
        };
        let cpu: Vec<u32> = (0..64u32)
            .map(|x| {
                let mut acc = x;
                for _ in 0..n {
                    acc = acc.wrapping_mul(3).wrapping_add(get(acc % M, acc % 8));
                }
                acc
            })
            .collect();
        let mut src = String::from(
            "struct L { lo: vec4<f32>, a: array<vec4<u32>, 2>, b: array<vec4<u32>, 2>, c: array<vec4<u32>, 2>, \
             d: array<vec4<u32>, 2>, e: array<vec4<u32>, 2>, nn: vec4<u32> }\n\
             @group(0) @binding(0) var<storage, read> LV: array<L>;\n\
             @group(0) @binding(1) var<storage, read_write> OUT: array<u32>;\n\
             fn get(i: u32, k: u32) -> u32 {\n\
             \x20   let lv = LV[i];\n\
             \x20   let q = k / 4u; let r = k % 4u;\n\
             \x20   return lv.a[q][r] + lv.b[q][r] + lv.c[q][r] + lv.d[q][r] + lv.e[q][r] + lv.nn.x;\n\
             }\n\
             @compute @workgroup_size(64)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
             \x20   var acc = gid.x;\n",
        );
        for _ in 0..n {
            src.push_str(&format!(
                "    acc = acc * 3u + get(acc % {M}u, acc % 8u);\n"
            ));
        }
        src.push_str(if mutant {
            "    OUT[gid.x] = acc + 1u;\n}\n"
        } else {
            "    OUT[gid.x] = acc;\n}\n"
        });
        struct ErrLog;
        impl log::Log for ErrLog {
            fn enabled(&self, m: &log::Metadata) -> bool {
                m.level() <= log::Level::Info
                    || (m.level() <= log::Level::Debug && m.target().starts_with("wgpu_hal::dx12"))
            }
            fn log(&self, r: &log::Record) {
                if self.enabled(r.metadata()) {
                    eprintln!("LOG {} {}: {}", r.level(), r.target(), r.args());
                }
            }
            fn flush(&self) {}
        }
        static LOGGER: ErrLog = ErrLog;
        if log::set_logger(&LOGGER).is_ok() {
            log::set_max_level(log::LevelFilter::Debug);
        }
        if let Ok(dir) = std::env::var("ALICE_SDF_DIAG_DUMP_DIR") {
            std::fs::create_dir_all(&dir).expect("dump dir");
            std::fs::write(format!("{dir}/min_{n}.wgsl"), &src).expect("dump wgsl");
            #[cfg(windows)]
            {
                use wgpu::naga;
                let module = naga::front::wgsl::parse_str(&src).expect("dump: parse");
                let info = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .expect("dump: validate");
                let opts = naga::back::hlsl::Options {
                    shader_model: naga::back::hlsl::ShaderModel::V5_1,
                    ..Default::default()
                };
                let mut hlsl = String::new();
                naga::back::hlsl::Writer::new(&mut hlsl, &opts)
                    .write(&module, &info, None)
                    .expect("dump: hlsl");
                std::fs::write(format!("{dir}/min_{n}.hlsl"), &hlsl).expect("dump hlsl");
                eprintln!("STEP dump hlsl {} chars", hlsl.len());
            }
        }
        let ctx = match crate::gpu_context::GpuContext::request("diag min struct copies") {
            Ok(c) => c,
            Err(e) => {
                step(&format!("min no device {e}"));
                return;
            }
        };
        eprintln!("gpu-test: ran diag_min_struct_copies");
        let device = ctx.device();
        let queue = ctx.queue();
        step(&format!(
            "min adapter {:?} src {} chars",
            ctx.adapter_info().name,
            src.len()
        ));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diag min"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        step("min module");
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("diag min"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        step("min pipeline");
        let b_lv = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("diag min records"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let b_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag min out"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag min staging"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diag min"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: b_lv.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_out.as_entire_binding(),
                },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("diag min"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("diag min"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&b_out, 0, &staging, 0, 256);
        ctx.before_host_read(&mut enc);
        queue.submit(std::iter::once(enc.finish()));
        step("min submitted");
        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        if let Err(e) = ctx.wait_for_mapping_within(&receiver, std::time::Duration::from_secs(300))
        {
            step(&format!("min wait error {e}"));
            return;
        }
        let got: Vec<u32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        let bad = got.iter().zip(&cpu).filter(|(a, b)| a != b).count();
        step(&format!(
            "MIN_CMP n={n} compared={} mismatched={bad} out0={:08x} cpu0={:08x}",
            got.len(),
            got[0],
            cpu[0]
        ));
    }

    /// wip branch only, run 25: a minimal program for WARP's alloca table. One compute entry point with a chain of
    /// ALICE_SDF_DIAG_REPRO_N function-local variables (`var`), each set from the one before it, of type u32 or, with
    /// ALICE_SDF_DIAG_REPRO_VEC=4, vec4<u32>. Built with -Zi -Od (WGPU_DEBUG=1) each local is an alloca in the DXIL.
    /// 64 threads; every output is compared with the same chain on the CPU (REPRO_CMP in the result file).
    /// With ALICE_SDF_DIAG_DUMP_DIR the WGSL and its HLSL (SM 6.0) are written; ALICE_SDF_DIAG_DUMP_ONLY stops there.
    /// ALICE_SDF_DIAG_REPRO_MUT=1 adds 1 to every output (the comparison must then count 64 mismatches). Not for main.
    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "wip diagnostic: a module outside the sheet field's checks"
    )]
    fn diag_warp_alloca_repro() {
        let Some(n) = std::env::var("ALICE_SDF_DIAG_REPRO_N")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&n| n >= 2)
        else {
            return;
        };
        let vec4 = std::env::var("ALICE_SDF_DIAG_REPRO_VEC").as_deref() == Ok("4");
        let mutant = std::env::var_os("ALICE_SDF_DIAG_REPRO_MUT").is_some();
        let step = |s: &str| {
            use std::io::Write;
            eprintln!("STEP {s}");
            let _ = std::io::stderr().flush();
        };
        let result = |line: &str| {
            if let Ok(f) = std::env::var("ALICE_SDF_DIAG_RESULT_FILE") {
                std::fs::write(f, line).expect("result file");
            }
        };
        step(&format!("repro start n={n} vec4={vec4} mutant={mutant}"));
        // the chain on the CPU: lane l of a0 = x + l, a_i = a_{i-1} * 3 + i; the output sums the lanes
        let cpu: Vec<u32> = (0..64u32)
            .map(|x| {
                let lanes = if vec4 { 4 } else { 1 };
                (0..lanes)
                    .map(|l| {
                        let mut a = x + l;
                        for i in 1..n {
                            a = a.wrapping_mul(3).wrapping_add(i);
                        }
                        a
                    })
                    .fold(0u32, u32::wrapping_add)
            })
            .collect();
        let ty = if vec4 { "vec4<u32>" } else { "u32" };
        let mut src = format!(
            "@group(0) @binding(0) var<storage, read_write> OUT: array<u32>;\n\
             @compute @workgroup_size(64)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
             \x20   var a0: {ty} = {init};\n",
            init = if vec4 {
                "vec4<u32>(gid.x, gid.x + 1u, gid.x + 2u, gid.x + 3u)"
            } else {
                "gid.x"
            }
        );
        for i in 1..n {
            src.push_str(&format!("    var a{i}: {ty} = a{} * 3u + {i}u;\n", i - 1));
        }
        let last = format!("a{}", n - 1);
        let sum = if vec4 {
            format!("{last}.x + {last}.y + {last}.z + {last}.w")
        } else {
            last
        };
        let plus = if mutant { " + 1u" } else { "" };
        src.push_str(&format!("    OUT[gid.x] = {sum}{plus};\n}}\n"));
        if let Ok(dir) = std::env::var("ALICE_SDF_DIAG_DUMP_DIR") {
            std::fs::create_dir_all(&dir).expect("dump dir");
            std::fs::write(format!("{dir}/repro.wgsl"), &src).expect("dump wgsl");
            std::fs::write(format!("{dir}/march.wgsl"), &src).expect("dump wgsl");
            use wgpu::naga;
            let module = naga::front::wgsl::parse_str(&src).expect("dump: parse");
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .expect("dump: validate");
            eprintln!("STEP naga validate ok (all flags, all capabilities)");
            // the dump's loop gate: the repro's text has no loop statement, so there is no loop to bound
            let loops = ["loop", "for (", "while "]
                .iter()
                .map(|k| src.matches(k).count())
                .sum::<usize>();
            assert_eq!(loops, 0, "the repro grew a loop");
            eprintln!("STEP loop check ok (no loop statement in the repro, counted {loops})");
            #[cfg(windows)]
            {
                let opts = naga::back::hlsl::Options {
                    shader_model: naga::back::hlsl::ShaderModel::V6_0,
                    ..Default::default()
                };
                let mut hlsl = String::new();
                naga::back::hlsl::Writer::new(&mut hlsl, &opts)
                    .write(&module, &info, None)
                    .expect("dump: hlsl");
                std::fs::write(format!("{dir}/march_sm60.hlsl"), &hlsl).expect("dump hlsl");
                eprintln!("STEP dump hlsl march_sm60.hlsl {} chars", hlsl.len());
            }
            #[cfg(not(windows))]
            let _ = &info;
            if std::env::var_os("ALICE_SDF_DIAG_DUMP_ONLY").is_some() {
                return;
            }
        }
        let ctx = match crate::gpu_context::GpuContext::request("diag alloca repro") {
            Ok(c) => c,
            Err(e) => {
                step(&format!("repro no device {e}"));
                result(&format!("ERR no device {e}"));
                return;
            }
        };
        eprintln!("gpu-test: ran diag_warp_alloca_repro");
        let device = ctx.device();
        let queue = ctx.queue();
        step(&format!(
            "repro adapter {:?} src {} chars",
            ctx.adapter_info().name,
            src.len()
        ));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diag repro"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("diag repro"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        eprintln!("PHASE pipeline repro done");
        let b_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag repro out"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag repro staging"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diag repro"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: b_out.as_entire_binding(),
            }],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("diag repro"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("diag repro"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&b_out, 0, &staging, 0, 256);
        ctx.before_host_read(&mut enc);
        eprintln!("PHASE submit d=0 start");
        queue.submit(std::iter::once(enc.finish()));
        eprintln!("PHASE submit d=0 done");
        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        if let Err(e) = ctx.wait_for_mapping_within(&receiver, std::time::Duration::from_secs(300))
        {
            step(&format!("repro wait error {e}"));
            result(&format!("ERR wait {e}"));
            return;
        }
        let got: Vec<u32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        let bad = got.iter().zip(&cpu).filter(|(a, b)| a != b).count();
        let line = format!(
            "REPRO_CMP n={n} vec4={vec4} compared={} hits={} mismatched={bad} out0={:08x} cpu0={:08x}",
            got.len(),
            got.len(),
            got[0],
            cpu[0]
        );
        step(&line);
        result(&format!("ran {line}"));
    }

    /// wip branch only, run 13: how many separately indexed local arrays WARP's shader JIT translates correctly.
    /// ALICE_SDF_DIAG_IX_N function-local array<u32, 2>, each written and read at a dynamic index in one dependent
    /// chain, so a /Od FXC build declares one indexable temp per array. 64 threads; every output is compared with the
    /// same chain on the CPU (the outcome is the comparison, not whether the dispatch returned).
    /// ALICE_SDF_DIAG_IX_MUT=1 adds 1 to every output (the comparison must then count 64 mismatches). Not for main.
    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "wip diagnostic: a module outside the sheet field's checks"
    )]
    fn diag_warp_indexable_sweep() {
        let Some(n) = std::env::var("ALICE_SDF_DIAG_IX_N")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
        else {
            return;
        };
        use wgpu::util::DeviceExt as _;
        let mutant = std::env::var_os("ALICE_SDF_DIAG_IX_MUT").is_some();
        let step = |s: &str| {
            use std::io::Write;
            eprintln!("STEP {s}");
            let _ = std::io::stderr().flush();
        };
        step(&format!("ix start n={n} mutant={mutant}"));
        let cpu: Vec<u32> = (0..64u32)
            .map(|x| {
                let mut acc = x;
                for i in 0..n {
                    let mut a = [0u32; 2];
                    a[(acc & 1) as usize] = acc.wrapping_add(i);
                    acc = acc
                        .wrapping_mul(3)
                        .wrapping_add(a[((acc >> 1) & 1) as usize]);
                }
                acc
            })
            .collect();
        let mut src = String::from(
            "@group(0) @binding(0) var<storage, read_write> OUT: array<u32>;\n\
             @compute @workgroup_size(64)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
             \x20   var acc = gid.x;\n",
        );
        for i in 0..n {
            src.push_str(&format!(
                "    var a{i} = array<u32, 2>(0u, 0u);\n    a{i}[acc & 1u] = acc + {i}u;\n    acc = acc * 3u + a{i}[(acc >> 1u) & 1u];\n"
            ));
        }
        src.push_str(if mutant {
            "    OUT[gid.x] = acc + 1u;\n}\n"
        } else {
            "    OUT[gid.x] = acc;\n}\n"
        });
        struct ErrLog;
        impl log::Log for ErrLog {
            fn enabled(&self, m: &log::Metadata) -> bool {
                m.level() <= log::Level::Info
                    || (m.level() <= log::Level::Debug && m.target().starts_with("wgpu_hal::dx12"))
            }
            fn log(&self, r: &log::Record) {
                if self.enabled(r.metadata()) {
                    eprintln!("LOG {} {}: {}", r.level(), r.target(), r.args());
                }
            }
            fn flush(&self) {}
        }
        static LOGGER: ErrLog = ErrLog;
        if log::set_logger(&LOGGER).is_ok() {
            log::set_max_level(log::LevelFilter::Debug);
        }
        if let Ok(dir) = std::env::var("ALICE_SDF_DIAG_DUMP_DIR") {
            std::fs::create_dir_all(&dir).expect("dump dir");
            std::fs::write(format!("{dir}/ix_{n}.wgsl"), &src).expect("dump wgsl");
            #[cfg(windows)]
            {
                use wgpu::naga;
                let module = naga::front::wgsl::parse_str(&src).expect("dump: parse");
                let info = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .expect("dump: validate");
                let opts = naga::back::hlsl::Options {
                    shader_model: naga::back::hlsl::ShaderModel::V5_1,
                    ..Default::default()
                };
                let mut hlsl = String::new();
                naga::back::hlsl::Writer::new(&mut hlsl, &opts)
                    .write(&module, &info, None)
                    .expect("dump: hlsl");
                std::fs::write(format!("{dir}/ix_{n}.hlsl"), &hlsl).expect("dump hlsl");
                eprintln!("STEP dump hlsl {} chars", hlsl.len());
            }
            if std::env::var_os("ALICE_SDF_DIAG_DUMP_ONLY").is_some() {
                step("dump only: no device");
                return;
            }
        }
        let ctx = match crate::gpu_context::GpuContext::request("diag indexable sweep") {
            Ok(c) => c,
            Err(e) => {
                step(&format!("ix no device {e}"));
                return;
            }
        };
        eprintln!("gpu-test: ran diag_warp_indexable_sweep");
        let device = ctx.device();
        let queue = ctx.queue();
        step(&format!(
            "ix adapter {:?} src {} chars",
            ctx.adapter_info().name,
            src.len()
        ));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diag ix"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("diag ix"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        step("ix pipeline");
        // filled with a value no chain returns for every thread, so an unwritten output counts as a mismatch
        let b_out = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("diag ix out"),
            contents: bytemuck::cast_slice(&[0xdead_beef_u32; 64]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag ix staging"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diag ix"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: b_out.as_entire_binding(),
            }],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("diag ix"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("diag ix"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&b_out, 0, &staging, 0, 256);
        ctx.before_host_read(&mut enc);
        queue.submit(std::iter::once(enc.finish()));
        step("ix submitted");
        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        if let Err(e) = ctx.wait_for_mapping_within(&receiver, std::time::Duration::from_secs(300))
        {
            step(&format!("ix wait error {e}"));
            return;
        }
        let got: Vec<u32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        let bad = got.iter().zip(&cpu).filter(|(a, b)| a != b).count();
        let distinct = got.iter().collect::<std::collections::BTreeSet<_>>().len();
        step(&format!(
            "IX_CMP n={n} compared={} mismatched={bad} distinct={distinct} out0={:08x} cpu0={:08x}",
            got.len(),
            got[0],
            cpu[0]
        ));
        if let Ok(path) = std::env::var("ALICE_SDF_DIAG_RESULT_FILE") {
            let _ = std::fs::write(
                path,
                format!("IX_CMP n={n} compared={} mismatched={bad}", got.len()),
            );
        }
    }

    /// wip branch only, run 14: which shader structure makes WARP's shader JIT go wrong. ALICE_SDF_DIAG_BIS =
    /// "L,D,F,A,R": L top-level loops in sequence, each D loops deep with a trip count of 1 or 2 read from the running
    /// value at loop entry; the innermost body runs A dependent steps on a fresh function-local array<u32, 2> indexed
    /// dynamically, inline (F=0) or through a helper function (F=1); R scalars are live from the start to the end
    /// (register pressure). 64 threads; every output is compared with the same structure run on the CPU, and the
    /// output is pre-filled so a word the shader never wrote counts as a mismatch. ALICE_SDF_DIAG_BIS_MUT=1 adds 1 to
    /// every output (the comparison must then count 64 mismatches). Not for main.
    /// wip branch only, run 15: whether the D3D12 debug layer's module is loaded in this process, and the validation
    /// flags requested through the environment, printed per case so each repeat records the layer state it ran under.
    #[allow(
        clippy::disallowed_methods,
        reason = "wip diagnostic: reads the environment and the loaded modules"
    )]
    fn diag_layer_state() -> String {
        #[cfg(windows)]
        let loaded = {
            #[link(name = "kernel32")]
            extern "system" {
                fn GetModuleHandleW(name: *const u16) -> *mut core::ffi::c_void;
            }
            let name: Vec<u16> = "D3D12SDKLayers.dll\0".encode_utf16().collect();
            // SAFETY: a NUL-terminated UTF-16 name; the call only looks up an already loaded module
            let h = unsafe { GetModuleHandleW(name.as_ptr()) };
            if h.is_null() {
                "0"
            } else {
                "1"
            }
        };
        #[cfg(not(windows))]
        let loaded = "n/a";
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| "unset".to_string());
        format!(
            "LAYER sdk_layers_loaded={loaded} WGPU_VALIDATION={} WGPU_GPU_BASED_VALIDATION={} WGPU_DEBUG={} debug_assertions={}",
            env("WGPU_VALIDATION"),
            env("WGPU_GPU_BASED_VALIDATION"),
            env("WGPU_DEBUG"),
            cfg!(debug_assertions)
        )
    }

    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "wip diagnostic: a module outside the sheet field's checks"
    )]
    fn diag_warp_structure_bisect() {
        let Ok(spec) = std::env::var("ALICE_SDF_DIAG_BIS") else {
            return;
        };
        let v: Vec<u32> = spec
            .split(',')
            .map(|x| x.trim().parse().expect("ALICE_SDF_DIAG_BIS: L,D,F,A,R"))
            .collect();
        assert_eq!(v.len(), 5, "ALICE_SDF_DIAG_BIS: L,D,F,A,R");
        let (l_n, d_n, helper, a_n, r_n) = (v[0], v[1], v[2] != 0, v[3], v[4]);
        assert!(l_n >= 1 && d_n >= 1 && a_n >= 1, "L, D and A start at 1");
        use wgpu::util::DeviceExt as _;
        let mutant = std::env::var_os("ALICE_SDF_DIAG_BIS_MUT").is_some();
        let step = |s: &str| {
            use std::io::Write;
            eprintln!("STEP {s}");
            let _ = std::io::stderr().flush();
        };
        step(&format!(
            "bis start L={l_n} D={d_n} F={} A={a_n} R={r_n} mutant={mutant}",
            u32::from(helper)
        ));
        // the CPU side of the same structure
        let body = |mut acc: u32, i: u32| -> u32 {
            for j in 0..a_n {
                let mut a = [0u32; 2];
                a[(acc & 1) as usize] = acc.wrapping_add(i).wrapping_add(j);
                acc = acc
                    .wrapping_mul(3)
                    .wrapping_add(a[((acc >> 1) & 1) as usize]);
            }
            acc
        };
        fn nest(acc: &mut u32, level: u32, d_n: u32, l: u32, body: &dyn Fn(u32, u32) -> u32) {
            let bound = ((*acc >> level) & 1) + 1;
            for k in 0..bound {
                if level + 1 == d_n {
                    *acc = body(*acc, l.wrapping_mul(16).wrapping_add(k));
                } else {
                    nest(acc, level + 1, d_n, l, body);
                }
            }
        }
        let cpu: Vec<u32> = (0..64u32)
            .map(|x| {
                let mut acc = x;
                let mut r: Vec<u32> = (0..r_n).map(|j| x ^ j.wrapping_mul(2654435761)).collect();
                for l in 0..l_n {
                    nest(&mut acc, 0, d_n, l, &body);
                    if r_n > 0 {
                        let j = (l % r_n) as usize;
                        r[j] = r[j].wrapping_mul(5).wrapping_add(acc);
                    }
                }
                for rj in &r {
                    acc ^= *rj;
                }
                acc
            })
            .collect();
        // the shader
        let mut body_src = String::new();
        for j in 0..a_n {
            body_src.push_str(&format!(
                "    {{ var a = array<u32, 2>(0u, 0u); a[acc & 1u] = acc + i + {j}u; acc = acc * 3u + a[(acc >> 1u) & 1u]; }}\n"
            ));
        }
        let mut src =
            String::from("@group(0) @binding(0) var<storage, read_write> OUT: array<u32>;\n");
        if helper {
            src.push_str(&format!("fn body(acc_in: u32, i: u32) -> u32 {{\n    var acc = acc_in;\n{body_src}    return acc;\n}}\n"));
        }
        src.push_str(
            "@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n    var acc = gid.x;\n",
        );
        for j in 0..r_n {
            src.push_str(&format!(
                "    var r{j} = gid.x ^ {}u;\n",
                j.wrapping_mul(2654435761)
            ));
        }
        for l in 0..l_n {
            let mut open = String::new();
            for d in 0..d_n {
                open.push_str(&format!(
                    "    let b{d}_{l} = ((acc >> {d}u) & 1u) + 1u;\n    for (var k{d} = 0u; k{d} < b{d}_{l}; k{d} = k{d} + 1u) {{\n"
                ));
            }
            src.push_str(&open);
            let i = format!("{}u + k{}", l.wrapping_mul(16), d_n - 1);
            if helper {
                src.push_str(&format!("    acc = body(acc, {i});\n"));
            } else {
                src.push_str(&format!("    {{ let i = {i};\n{body_src}    }}\n"));
            }
            for _ in 0..d_n {
                src.push_str("    }\n");
            }
            if r_n > 0 {
                let j = l % r_n;
                src.push_str(&format!("    r{j} = r{j} * 5u + acc;\n"));
            }
        }
        for j in 0..r_n {
            src.push_str(&format!("    acc = acc ^ r{j};\n"));
        }
        src.push_str(if mutant {
            "    OUT[gid.x] = acc + 1u;\n}\n"
        } else {
            "    OUT[gid.x] = acc;\n}\n"
        });
        if let Ok(dir) = std::env::var("ALICE_SDF_DIAG_DUMP_DIR") {
            std::fs::create_dir_all(&dir).expect("dump dir");
            let tag = spec.replace(',', "_");
            std::fs::write(format!("{dir}/bis_{tag}.wgsl"), &src).expect("dump wgsl");
            {
                use wgpu::naga;
                let module = naga::front::wgsl::parse_str(&src).expect("dump: parse");
                let info = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .expect("dump: validate");
                #[cfg(windows)]
                {
                    let opts = naga::back::hlsl::Options {
                        shader_model: naga::back::hlsl::ShaderModel::V5_1,
                        ..Default::default()
                    };
                    let mut hlsl = String::new();
                    naga::back::hlsl::Writer::new(&mut hlsl, &opts)
                        .write(&module, &info, None)
                        .expect("dump: hlsl");
                    std::fs::write(format!("{dir}/bis_{tag}.hlsl"), &hlsl).expect("dump hlsl");
                    eprintln!("STEP dump hlsl {} chars", hlsl.len());
                }
                #[cfg(not(windows))]
                let _ = info;
            }
            if std::env::var_os("ALICE_SDF_DIAG_DUMP_ONLY").is_some() {
                step("dump only: no device");
                return;
            }
        }
        let ctx = match crate::gpu_context::GpuContext::request("diag structure bisect") {
            Ok(c) => c,
            Err(e) => {
                step(&format!("bis no device {e}"));
                return;
            }
        };
        eprintln!("gpu-test: ran diag_warp_structure_bisect");
        step(&diag_layer_state());
        let device = ctx.device();
        let queue = ctx.queue();
        step(&format!(
            "bis adapter {:?} src {} chars",
            ctx.adapter_info().name,
            src.len()
        ));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diag bis"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let t_pipe = std::time::Instant::now();
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("diag bis"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        step(&format!("bis pipeline ms={}", t_pipe.elapsed().as_millis()));
        let b_out = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("diag bis out"),
            contents: bytemuck::cast_slice(&[0xdead_beef_u32; 64]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diag bis staging"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diag bis"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: b_out.as_entire_binding(),
            }],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("diag bis"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("diag bis"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&b_out, 0, &staging, 0, 256);
        ctx.before_host_read(&mut enc);
        queue.submit(std::iter::once(enc.finish()));
        step("bis submitted");
        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        // run 16: the wait comes from ALICE_SDF_DIAG_WAIT_MS (default 300 s); a thread prints a heartbeat every 30 s
        // so a log shows whether the device was still working, and a wait that runs out writes a TIMEOUT line
        // (inconclusive: slow or hung, not a wrong result)
        let wait_ms: u64 = std::env::var("ALICE_SDF_DIAG_WAIT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(300_000);
        let waiting = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let beat = {
            let waiting = std::sync::Arc::clone(&waiting);
            std::thread::spawn(move || {
                let t0 = std::time::Instant::now();
                while waiting.load(std::sync::atomic::Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    let s = t0.elapsed().as_secs();
                    if s > 0 && s % 30 == 0 && waiting.load(std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("STEP bis waiting {s}s");
                    }
                }
            })
        };
        let waited =
            ctx.wait_for_mapping_within(&receiver, std::time::Duration::from_millis(wait_ms));
        waiting.store(false, std::sync::atomic::Ordering::Relaxed);
        let _ = beat.join();
        if let Err(e) = waited {
            step(&format!("bis wait error {e}"));
            if let Ok(path) = std::env::var("ALICE_SDF_DIAG_RESULT_FILE") {
                let _ = std::fs::write(
                    path,
                    format!(
                        "TIMEOUT spec={spec} waited_ms={wait_ms} {}",
                        diag_layer_state()
                    ),
                );
            }
            return;
        }
        step("bis poll returned");
        let got: Vec<u32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        let bad = got.iter().zip(&cpu).filter(|(a, b)| a != b).count();
        let distinct = got.iter().collect::<std::collections::BTreeSet<_>>().len();
        let line = format!(
            "BIS_CMP spec={spec} compared={} mismatched={bad} distinct={distinct} out0={:08x} cpu0={:08x} {}",
            got.len(),
            got[0],
            cpu[0],
            diag_layer_state()
        );
        step(&line);
        if let Ok(path) = std::env::var("ALICE_SDF_DIAG_RESULT_FILE") {
            let _ = std::fs::write(path, line);
        }
    }

    #[test]
    fn a_different_program_text_gets_its_own_program() {
        let (f, os) = stack_and_rays(2_000);
        // wip branch only: ALICE_SDF_DIAG_EDIT selects the program edits (asis | none | tags | body); STEP markers on stderr
        let edit = std::env::var("ALICE_SDF_DIAG_EDIT").unwrap_or_else(|_| "asis".to_string());
        let (use_tags, use_body) = match edit.as_str() {
            "none" => (false, false),
            "tags" => (true, false),
            "body" => (false, true),
            _ => (true, true),
        };
        let step = |s: &str| {
            use std::io::Write;
            eprintln!("STEP {s}");
            let _ = std::io::stderr().flush();
        };
        step(&format!("start edit={edit}"));
        let tag_a = if use_tags {
            "// program cache test: key A\n"
        } else {
            ""
        };
        let tag_b = if use_tags {
            "// program cache test: key B\n"
        } else {
            ""
        };
        let out = "    OUT[4u * i] = vec4<f32>(t, f32(kind), f32(own), miss);";
        let a = GpuSheetField::build_on(&f, &|src: String| format!("{tag_a}{src}"), false);
        step(&format!("built a ok={}", a.is_ok()));
        let b = GpuSheetField::build_on(
            &f,
            &|src: String| {
                assert_eq!(src.matches(out).count(), 1, "the march output line moved");
                let body = if use_body {
                    src.replace(
                        out,
                        "    OUT[4u * i] = vec4<f32>(t + 1.0, f32(kind), f32(own), miss);",
                    )
                } else {
                    src
                };
                format!("{tag_b}{body}")
            },
            false,
        );
        step(&format!("built b ok={}", b.is_ok()));
        let (Some(a), Some(b)) = (mark(a), mark(b)) else {
            return;
        };
        // wip branch only: ALICE_SDF_DIAG_SMALL_DISPATCH marches in the smallest dispatches (as a_cut_dispatch does)
        if std::env::var_os("ALICE_SDF_DIAG_SMALL_DISPATCH").is_some() {
            a.set_dispatch_target(std::time::Duration::from_nanos(1));
            b.set_dispatch_target(std::time::Duration::from_nanos(1));
        }
        // the platform constraint (SharedSheetResources): a device never holds two march programs
        assert!(
            !a.context().same_device(b.context()),
            "two program texts share one device"
        );
        step("march a");
        let ra = a.march_batch_decided(&os, -Vec3::Z, 10.0).unwrap();
        step("marched a; march b");
        let rb = b.march_batch_decided(&os, -Vec3::Z, 10.0).unwrap();
        step("marched b");
        let mut hits = 0;
        for (x, y) in ra.iter().zip(&rb) {
            if let (MarchResult::Hit(p), MarchResult::Hit(q)) = (x, y) {
                hits += 1;
                if use_body {
                    assert_eq!(
                        q.t,
                        p.t + 1.0,
                        "the second field ran the first field's program"
                    );
                } else {
                    assert_eq!(q.t, p.t, "same program, different t");
                }
            }
        }
        assert!(hits > 0, "no hits: the scene is wrong");
        step("drop b");
        drop(b);
        step("drop a");
        drop(a);
        step("end");
    }

    /// Diagnostic (wip branch only): two compiles of march programs on one device, bypassing the shared cache. `kind`:
    /// `same` = the same text twice, `comment` = texts that differ by a leading comment, `body` = texts whose march
    /// body differs. Prints `DIAG <kind> ok` after both compiles and a dispatch on each program's device.
    fn diag_two_compiles(kind: &str) {
        let (f, os) = stack_and_rays(2_000);
        let Ok(context) = super::sheet_context("diag") else {
            println!("DIAG {kind} no device");
            return;
        };
        println!("DIAG {kind} adapter {:?}", context.adapter_info());
        let base = super::march_shader_margin(super::MAX_LIVE_SHEETS, f.step_margin());
        let out = "    OUT[4u * i] = vec4<f32>(t, f32(kind), f32(own), miss);";
        let second = match kind {
            "same" => base.clone(),
            "comment" => format!("// diag second\n{base}"),
            _ => base.replace(
                out,
                "    OUT[4u * i] = vec4<f32>(t + 1.0, f32(kind), f32(own), miss);",
            ),
        };
        let (_layout, pl) = super::sheet_layouts(context.device());
        let scope = std::sync::Mutex::new(());
        let a = super::compile_programs(&context, &pl, &base, &scope);
        println!(
            "DIAG {kind} first compile {}",
            if a.is_ok() { "ok" } else { "err" }
        );
        let b = super::compile_programs(&context, &pl, &second, &scope);
        println!(
            "DIAG {kind} second compile {}",
            if b.is_ok() { "ok" } else { "err" }
        );
        let _ = os;
        drop((a, b));
        println!("DIAG {kind} ok");
    }

    #[test]
    #[ignore = "diagnostic (wip branch only)"]
    fn diag_same_text_twice_on_one_device() {
        diag_two_compiles("same");
    }

    #[test]
    #[ignore = "diagnostic (wip branch only)"]
    fn diag_comment_only_second_text_on_one_device() {
        diag_two_compiles("comment");
    }

    #[test]
    #[ignore = "diagnostic (wip branch only)"]
    fn diag_body_different_second_text_on_one_device() {
        diag_two_compiles("body");
    }

    /// A program the device refuses to compile (here an entry point renamed, which parses and passes the loop check
    /// but has no `eval_main` for its pipeline) is a typed [`GpuError::ShaderCompilation`] naming the device's refusal,
    /// not a panic of wgpu's uncaptured-error handler (a hosted-runner "Compilation failed" on 2026-12-11 panicked
    /// inside the program cache's lock). Nothing is cached for it: the same text is refused again, and a
    /// clean build on the same shared device afterwards compiles and marches.
    #[test]
    fn a_program_the_device_refuses_is_a_typed_error_and_is_not_cached() {
        let (f, os) = stack_and_rays(2_000);
        let step = |s: &str| {
            use std::io::Write;
            eprintln!("STEP {s}");
            let _ = std::io::stderr().flush();
        };
        step("start refused");
        let Some(clean) = mark(GpuSheetField::build_on(&f, &|src: String| src, false)) else {
            return;
        };
        step("built clean; march clean");
        let reference = clean.march_batch_decided(&os, -Vec3::Z, 10.0).unwrap();
        step("marched clean");
        let bad = |src: String| {
            assert_eq!(
                src.matches("fn eval_main(").count(),
                1,
                "the eval entry point moved"
            );
            format!(
                "// program refused test\n{}",
                src.replace("fn eval_main(", "fn eval_main_renamed(")
            )
        };
        for attempt in 0..2 {
            step(&format!("refused build attempt {attempt}"));
            match GpuSheetField::build_on(&f, &bad, false) {
                Err(GpuError::ShaderCompilation(m)) => assert!(
                    m.contains("refused by the device"),
                    "attempt {attempt}: refused, but not by the device's error scope: {m}"
                ),
                Err(e) => panic!("attempt {attempt}: another error than a refused compile: {e}"),
                Ok(_) => panic!("attempt {attempt}: a program without eval_main was built"),
            }
        }
        step("refused done; build again");
        let again = GpuSheetField::build_on(&f, &|src: String| src, false).unwrap();
        step("built again; march again");
        assert_eq!(
            again.march_batch_decided(&os, -Vec3::Z, 10.0).unwrap(),
            reference,
            "a clean build after a refused one marches differently"
        );
    }

    /// Two threads dispatch on the shared device at once, one valid and one the device refuses (a workgroup count over
    /// the limit). wgpu keeps one error-scope stack per device, so without the device's scope lock one thread can pop
    /// the other's scope: the refusal lands on the valid side, or the invalid one reads as values. Counted over many
    /// rounds; 0 on the wrong side is the pass.
    #[test]
    fn a_refused_dispatch_on_the_shared_device_fails_only_its_own_side() {
        let (f, _) = stack_and_rays(64);
        let (Some(good), Some(bad)) = (gpu_or_skip(&f), gpu_or_skip(&f)) else {
            return;
        };
        let limit = good
            .context()
            .device()
            .limits()
            .max_compute_workgroups_per_dimension;
        let input = vec![[0.0f32, 0.0, 0.5, 0.0]; 64];
        let rounds = 200;
        let (wrong_good, wrong_bad) = std::thread::scope(|sc| {
            let g = sc.spawn(|| {
                (0..rounds)
                    .filter(|_| {
                        good.run(
                            &good.eval_pipeline,
                            &input,
                            1,
                            good.uniforms(64, 0, Vec3::ZERO, 0.0),
                        )
                        .is_err()
                    })
                    .count()
            });
            let b = sc.spawn(|| {
                (0..rounds)
                    .filter(|_| {
                        bad.run_groups(
                            &bad.eval_pipeline,
                            &input,
                            1,
                            bad.uniforms(64, 0, Vec3::ZERO, 0.0),
                            Some(limit + 1),
                        )
                        .is_ok()
                    })
                    .count()
            });
            (g.join().unwrap(), b.join().unwrap())
        });
        assert_eq!(
            (wrong_good, wrong_bad),
            (0, 0),
            "rounds on the wrong side over {rounds}: valid side refused, refused side read as values"
        );
    }

    /// Every test that fails or poisons a device or a dispatch on purpose (a cut, a refused workgroup count, a zero wait)
    /// builds on a device of its own: a check over this module's tests and the abandon test file. A test that touches
    /// one of those hooks and calls the shared constructor fails it; 0 such tests found fails it too.
    #[test]
    fn tests_that_fail_a_device_use_their_own_device() {
        let sources = [
            ("src/sheet_field/gpu.rs", include_str!("gpu.rs")),
            (
                "tests/test_sheet_field_dispatch_abandon.rs",
                include_str!("../../tests/test_sheet_field_dispatch_abandon.rs"),
            ),
        ];
        let hooks = [
            ".cut = ",
            "run_groups(",
            "set_dispatch_wait(Duration::ZERO)",
            "set_dispatch_wait(std::time::Duration::ZERO)",
        ];
        // the one test whose subject is a refused dispatch on the shared device (the error-scope lock): it must be there
        let on_the_shared_device_by_design =
            ["a_refused_dispatch_on_the_shared_device_fails_only_its_own_side"];
        let shared = [
            "gpu_or_skip(&f)",
            "GpuSheetField::new(&f)",
            "GpuSheetField::new(&",
        ];
        let mut seen = 0;
        let mut bad = Vec::new();
        for (file, src) in sources {
            for body in src
                .split("\n    fn ")
                .skip(1)
                .chain(src.split("\nfn ").skip(1))
            {
                let body = body.split("\n    }\n").next().unwrap_or(body);
                let name = body.split('(').next().unwrap_or("?");
                if name == "tests_that_fail_a_device_use_their_own_device"
                    || on_the_shared_device_by_design.contains(&name)
                {
                    continue;
                }
                if hooks.iter().any(|h| body.contains(h)) {
                    seen += 1;
                    if shared.iter().any(|c| body.contains(c)) {
                        bad.push(format!("{file}: {name}"));
                    }
                }
            }
        }
        assert!(
            seen >= 4,
            "only {seen} tests use a device-failing hook: the scan read nothing"
        );
        assert!(
            bad.is_empty(),
            "tests that fail a device on the shared one: {bad:?}"
        );
    }
}

#[cfg(test)]
mod shader_validate {
    /// The march program parses and validates on the CPU (naga), before any device runs it.
    #[test]
    fn the_march_program_validates_without_a_device() {
        let src = super::march_shader_margin(super::MAX_LIVE_SHEETS, 0.0);
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    fn parsed(src: &str) -> wgpu::naga::Module {
        crate::gpu_loop_bound::parse_source(&wgpu::ShaderSource::Wgsl(src.into()))
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Every loop of every compiled march (each list size, with and without the kink margin) has its own bound and
    /// ticks the work counter, and the counted bound is under the stated ceiling, which is over the budget cap (the
    /// largest budget the host sets, above the default budget).
    #[test]
    fn the_march_counts_every_loop_under_its_stated_ceiling() {
        let c = super::march_ceiling();
        assert!(u64::from(super::MARCH_WORK_BUDGET) <= u64::from(super::MARCH_WORK_BUDGET_CAP));
        assert!(u64::from(super::MARCH_WORK_BUDGET_CAP) <= c.max_trip_product);
        let mut compared = 0;
        let mut ml = super::MAX_LIVE_SHEETS;
        while ml <= super::MAX_LIVE_CAP {
            for margin in [0.0, crate::sheet_field::kink::KINK_STEP_MARGIN] {
                let m = parsed(&super::march_shader_margin(ml, margin));
                let loops = crate::gpu_loop_bound::check_module(&m, &super::march_maxima());
                assert!(loops.unbounded.is_empty(), "{ml}: {:?}", loops.unbounded);
                let r = crate::gpu_loop_bound::check_counted(&m, &super::march_maxima(), c.counter);
                assert!(r.problems.is_empty(), "{ml}: {:?}", r.problems);
                assert_eq!(r.budget, u64::from(super::MARCH_WORK_BUDGET_CAP));
                assert!(r.instances <= super::MARCH_LOOP_INSTANCES, "{ml}: {r:?}");
                assert!(r.unit <= super::MARCH_UNIT_LOOPS, "{ml}: {r:?}");
                assert!(r.bound <= c.max_trip_product, "{ml}: {r:?}");
                compared += 1;
            }
            ml *= 2;
        }
        assert_eq!(compared, 10);
    }

    /// The scratch form of every compiled march (each list size, both margins) validates, keeps every loop bounded
    /// and counted under the same ceiling, declares no local array of max_live entries and indexes no list directly
    /// (every one of the local form's list uses became an accessor call). Tooth: a local text whose list is not where
    /// the rewrite expects it is refused, naming it.
    #[test]
    fn the_scratch_form_validates_and_holds_no_local_list() {
        let c = super::march_ceiling();
        let mut compared = 0;
        let mut ml = super::MAX_LIVE_SHEETS;
        while ml <= super::MAX_LIVE_CAP {
            for margin in [0.0, crate::sheet_field::kink::KINK_STEP_MARGIN] {
                let local = super::march_shader_margin(ml, margin);
                let s =
                    super::march_shader_scratch(&local, ml).unwrap_or_else(|e| panic!("{ml}: {e}"));
                let module = wgpu::naga::front::wgsl::parse_str(&s)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    wgpu::naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|e| panic!("{ml}: {e:?}"));
                let m = parsed(&s);
                let loops = crate::gpu_loop_bound::check_module(&m, &super::march_maxima());
                assert!(loops.unbounded.is_empty(), "{ml}: {:?}", loops.unbounded);
                let r = crate::gpu_loop_bound::check_counted(&m, &super::march_maxima(), c.counter);
                assert!(r.problems.is_empty(), "{ml}: {:?}", r.problems);
                assert!(r.bound <= c.max_trip_product, "{ml}: {r:?}");
                for ty in ["u32", "f32"] {
                    let a = format!("array<{ty}, {ml}>");
                    assert_eq!(
                        s.matches(&a).count(),
                        0,
                        "{ml}: {a} left in the scratch form"
                    );
                    assert!(
                        local.matches(&a).count() > 0,
                        "{ml}: the local form has no {a}"
                    );
                }
                let uses: usize = super::SCRATCH_LISTS
                    .iter()
                    .map(|(n, _, _)| local.matches(&format!("{n}[")).count())
                    .sum();
                let calls = s.matches("_get(").count() + s.matches("_set(").count();
                // each accessor is also declared once (a get and a set a list)
                assert_eq!(
                    calls,
                    uses + 2 * super::SCRATCH_LISTS.len(),
                    "{ml}: accessor calls"
                );
                compared += 1;
            }
            ml *= 2;
        }
        assert_eq!(compared, 10);
        let local = super::march_shader_margin(super::MAX_LIVE_SHEETS, 0.0);
        let moved = local.replacen(
            "var prev_g: array<f32, 64>;",
            "var prev_gg: array<f32, 64>;",
            1,
        );
        let e = super::march_shader_scratch(&moved, 64).expect_err("a moved list was rewritten");
        assert!(e.contains("prev_g"), "{e}");
    }

    /// A sheet with more levels than the GPU loops are bounded by is refused at upload, before any device.
    #[test]
    #[allow(clippy::unwrap_used)]
    fn a_sheet_over_the_level_maximum_is_refused_before_any_device() {
        use crate::sheet_field::build::{level_from_fn, sheet};
        let lv = || {
            level_from_fn(
                glam::Vec3::new(-2.0, -2.0, -1.0),
                0.25,
                [2, 2, 1],
                |_c, _e| true,
                |p| vec![p.z, (p.x.abs().max(p.y.abs())) - 1.0],
            )
            .unwrap()
        };
        let levels = |n: u32| (0..n).map(|_| lv()).collect::<Vec<_>>();
        let over = crate::sheet_field::SheetField::new(
            vec![sheet(levels(super::MAX_SHEET_LEVELS + 1)).unwrap()],
            crate::sheet_field::ValidRule::CellV1,
        );
        let e = super::GpuSheetField::new(&over)
            .err()
            .map(|e| e.to_string());
        assert!(
            e.as_deref().is_some_and(|e| e.contains("MAX_SHEET_LEVELS")),
            "{e:?}"
        );
    }

    /// The WGSL functions whose body can tick (call `tick()` or a function that can), by a fixpoint over the source.
    fn ticking_functions(src: &str) -> std::collections::BTreeSet<String> {
        let mut bodies: Vec<(String, &str)> = Vec::new();
        for (at, _) in src.match_indices("\nfn ") {
            let rest = &src[at + 4..];
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            let Some(open) = rest.find('{') else { continue };
            let mut depth = 0usize;
            let mut end = open;
            for (i, c) in rest[open..].char_indices() {
                match c {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            end = open + i;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            bodies.push((name, &rest[open..=end]));
        }
        let calls = |body: &str, f: &str| {
            body.match_indices(&format!("{f}(")).any(|(i, _)| {
                body[..i]
                    .chars()
                    .last()
                    .is_none_or(|c| !(c.is_alphanumeric() || c == '_'))
            })
        };
        let mut ticking: std::collections::BTreeSet<String> = ["tick".to_string()].into();
        loop {
            let before = ticking.len();
            for (name, body) in &bodies {
                if name != "tick" && ticking.iter().any(|f| calls(body, f)) {
                    ticking.insert(name.clone());
                }
            }
            if ticking.len() == before {
                return ticking;
            }
        }
    }

    /// The ticking calls in entry point `entry` after the first `marker` (the status block), with the count of ticking
    /// functions seen; `None` when the entry point or the marker is missing.
    fn ticks_after_status(src: &str, entry: &str, marker: &str) -> Option<(Vec<String>, usize)> {
        let ticking = ticking_functions(src);
        let start = src.find(&format!("fn {entry}("))?;
        let body = &src[start..];
        let body = &body[..body.find("\n}\n").map_or(body.len(), |e| e + 2)];
        let after = &body[body.find(marker)?..];
        let late = ticking
            .iter()
            .filter(|f| {
                after.match_indices(&format!("{f}(")).any(|(i, _)| {
                    after[..i]
                        .chars()
                        .last()
                        .is_none_or(|c| !(c.is_alphanumeric() || c == '_'))
                })
            })
            .cloned()
            .collect();
        Some((late, ticking.len()))
    }

    /// Measurement, not a check: the march program's compile time on this host for every max_live the upload can pick
    /// (64 .. MAX_LIVE_CAP), 3 repetitions each, module creation and the `march_main` pipeline separately, on one device
    /// with the layout of [`GpuSheetField::build`]. Prints one `COMPILE` line per program; run by hand on a GPU host
    /// (`cargo test --lib --features gpu march_main_compile_time -- --ignored --nocapture`).
    #[test]
    #[ignore = "measurement: the march program's compile time by max_live, run by hand on a GPU host"]
    #[allow(
        clippy::disallowed_methods,
        reason = "a timing measurement printed for the reader; no result depends on it"
    )]
    fn march_main_compile_time_by_max_live() {
        let Ok(context) = super::sheet_context("march compile timing") else {
            eprintln!("COMPILE skipped: no GPU");
            return;
        };
        let device = context.device();
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sheet field layout"),
            entries: &[
                super::entry(0, wgpu::BufferBindingType::Uniform),
                super::entry(1, ro),
                super::entry(2, ro),
                super::entry(3, ro),
                super::entry(4, ro),
                super::entry(5, ro),
                super::entry(6, ro),
                super::entry(7, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sheet field"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        use super::MARCH_KERNEL;
        let mut ml = super::MAX_LIVE_SHEETS;
        while ml <= super::MAX_LIVE_CAP {
            for rep in 0..3 {
                let t0 = std::time::Instant::now();
                let module = context
                    .shader_module_with_ceiling(
                        MARCH_KERNEL,
                        wgpu::ShaderSource::Wgsl(super::march_shader_margin(ml, 0.0).into()),
                        &super::march_maxima(),
                        super::march_ceiling(),
                    )
                    .expect("module");
                let t1 = std::time::Instant::now();
                device.push_error_scope(wgpu::ErrorFilter::Validation);
                let _p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("march_main"),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some("march_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
                let err = pollster::block_on(device.pop_error_scope());
                let t2 = std::time::Instant::now();
                eprintln!(
                    "COMPILE max_live {ml} rep {rep} module {:.3} s pipeline {:.3} s error {:?}",
                    (t1 - t0).as_secs_f64(),
                    (t2 - t1).as_secs_f64(),
                    err.map(|e| e.to_string())
                );
            }
            ml *= 2;
        }
    }

    /// The march's and the evaluation's status is decided after their last tick: no function that can tick is called
    /// after the status block (a hit's normal and attributes tick, so a budget that ends there must refuse the ray,
    /// not return a half-computed hit). The check's tooth: the same source with an attribute sample moved after the
    /// status block is caught.
    #[test]
    fn nothing_that_can_tick_runs_after_the_status_is_decided() {
        let march_marker = "if (work > U.work_budget || slice_end) {";
        // every program the upload can compile: each max_live it can pick and both step margins (the GPU runs the
        // cell walk only: any other root mode is refused at upload, so there is no second program to read)
        let mut variants = 0;
        let mut ml = super::MAX_LIVE_SHEETS;
        while ml <= super::MAX_LIVE_CAP {
            for margin in [0.0, crate::sheet_field::kink::KINK_STEP_MARGIN] {
                let v = super::march_shader_margin(ml, margin);
                let (late, n) = ticks_after_status(&v, "march_main", march_marker)
                    .unwrap_or_else(|| panic!("{ml}/{margin}: no march status block"));
                assert!(
                    n >= 6,
                    "{ml}/{margin}: only {n} ticking functions: the scan read nothing"
                );
                assert!(
                    late.is_empty(),
                    "{ml}/{margin}: march_main ticks after its status: {late:?}"
                );
                let (late, _) = ticks_after_status(&v, "eval_main", "OUT[i] =")
                    .unwrap_or_else(|| panic!("{ml}/{margin}: no eval status write"));
                assert!(
                    late.is_empty(),
                    "{ml}/{margin}: eval_main ticks after its status: {late:?}"
                );
                variants += 1;
            }
            ml *= 2;
        }
        assert!(
            variants >= 10,
            "{variants} program variants read (5 max_live x 2 margins)"
        );
        let src = super::march_shader_margin(super::MAX_LIVE_SHEETS, 0.0);
        let moved = src.replacen(
            "    OUT[4u * i] = vec4<f32>(t, f32(kind), f32(own), miss);",
            "    let late_ = sample_sheet(0u, vec3<f32>(0.0), 2u);\n    OUT[4u * i] = vec4<f32>(t, f32(kind), f32(own), miss);",
            1,
        );
        let (late, _) =
            ticks_after_status(&moved, "march_main", march_marker).expect("march status block");
        assert_eq!(
            late,
            vec!["sample_sheet".to_string()],
            "the tooth: a sample after the status is not caught"
        );
    }

    /// The check's teeth on the real kernel: dropping any one loop's tick is refused.
    #[test]
    fn a_march_loop_without_its_tick_is_refused() {
        let src = super::march_shader_margin(super::MAX_LIVE_SHEETS, 0.0);
        let tick = " if (!tick()) { break; }";
        let sites: Vec<usize> = src.match_indices(tick).map(|(i, _)| i).collect();
        let loops =
            crate::gpu_loop_bound::check_module(&parsed(&src), &super::march_maxima()).loops;
        assert!(
            loops > 0 && sites.len() == loops,
            "{} ticks for {loops} loops",
            sites.len()
        );
        for at in sites {
            let cut = format!("{}{}", &src[..at], &src[at + tick.len()..]);
            let r = crate::gpu_loop_bound::require_bounded_under(
                "march",
                &wgpu::ShaderSource::Wgsl(cut.into()),
                &super::march_maxima(),
                Some(super::march_ceiling()),
            );
            assert!(r.is_err(), "the loop at byte {at} without its tick passed");
        }
    }
}

#[cfg(test)]
mod speed_bound_tests {
    //! A device too slow for the shortest speed probe: the measurement writes a lower-bound row, admission refuses it.
    use super::*;

    fn info() -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: "llvmpipe (LLVM 17.0.6, 256 bits)".into(),
            vendor: 0x10005,
            device: 0,
            device_type: wgpu::DeviceType::Cpu,
            driver: "llvmpipe".into(),
            driver_info: "Mesa 24.0.9".into(),
            backend: wgpu::Backend::Vulkan,
        }
    }

    fn abandoned() -> GpuError {
        GpuError::DispatchDidNotFinish {
            rays: 1,
            limit_ms: 4000,
        }
    }

    #[test]
    fn the_logged_ratio_is_against_the_hang_guard() {
        // oracle: DISPATCH_WAIT is 4 s, so a 1 s dispatch is a quarter of the guard, whatever wait a field was given
        let stats = MarchStats {
            dispatches: vec![(1024, 1.0)],
            ..MarchStats::default()
        };
        assert_eq!(
            DISPATCH_WAIT,
            std::time::Duration::from_secs(4),
            "the guard moved: update this oracle"
        );
        assert_eq!(
            logged_ratio_line(&stats).as_deref(),
            Some("dispatch-wait-ratio: 0.2500 max 1.000 s wait 4.000 s dispatches 1")
        );
    }

    #[test]
    fn the_dispatch_ratio_line_is_the_largest_dispatch_over_the_wait() {
        // oracle: hand values, the largest of 0.5 s, 2.0 s and 1.0 s over a 4 s wait is 0.5
        let stats = MarchStats {
            dispatches: vec![(1024, 0.5), (2048, 2.0), (512, 1.0)],
            ..MarchStats::default()
        };
        assert_eq!(
            dispatch_ratio_line(&stats, std::time::Duration::from_secs(4)).as_deref(),
            Some("dispatch-wait-ratio: 0.5000 max 2.000 s wait 4.000 s dispatches 3")
        );
        // no dispatch, or no wait bound: no line (never a ratio of 0 or an infinity)
        assert_eq!(
            dispatch_ratio_line(&MarchStats::default(), std::time::Duration::from_secs(4)),
            None
        );
        assert_eq!(dispatch_ratio_line(&stats, std::time::Duration::ZERO), None);
    }

    #[test]
    fn an_abandoned_first_probe_gives_a_lower_bound_row_that_admission_refuses() {
        let row = row_on_failure(abandoned(), Some(info()), true, "2026-11-26")
            .expect("a bound row, not an error");
        assert!(row.lower_bound, "the row must say it is a lower bound");
        let want = DISPATCH_WAIT.as_secs_f64() * 1e9 / 2.0 / f64::from(MARCH_WORK_BUDGET);
        assert!(
            (row.ns_per_tick - want).abs() < 1e-9 * want,
            "bound {} != wait / 2 / budget {want}",
            row.ns_per_tick
        );
        // the table line says so, and reads back as a lower bound
        let line = row.tsv();
        assert!(line.contains("\t>="), "{line}");
        let back = parse_adapter_speeds(&line).unwrap().remove(0);
        assert!(back.lower_bound && (back.ns_per_tick - row.ns_per_tick).abs() < 0.01);
        match check_admission(&back, DISPATCH_WAIT) {
            Err(GpuError::DeviceTooSlow {
                lower_bound: true,
                budget_ms,
                limit_ms,
                ..
            }) => assert!(budget_ms > limit_ms),
            other => panic!("a lower-bound row must be refused as too slow (bound), got {other:?}"),
        }
    }

    #[test]
    fn a_lower_bound_row_is_refused_whatever_its_value() {
        // even a bound that would fit the budget is no proof that the march's wait bound holds
        let mut row = row_on_failure(abandoned(), Some(info()), true, "2026-11-26").unwrap();
        row.ns_per_tick = 1e-3;
        assert!(
            check_device_speed(row.ns_per_tick, DISPATCH_WAIT).is_ok(),
            "as a measured speed it would be admitted"
        );
        assert!(matches!(
            check_admission(&row, DISPATCH_WAIT),
            Err(GpuError::DeviceTooSlow {
                lower_bound: true,
                ..
            })
        ));
        row.lower_bound = false;
        assert!(
            check_admission(&row, DISPATCH_WAIT).is_ok(),
            "the same value measured is admitted"
        );
    }

    #[test]
    fn only_the_first_probe_abandoned_on_a_reached_adapter_gives_a_bound() {
        assert!(
            row_on_failure(abandoned(), Some(info()), false, "d").is_err(),
            "a later probe's abandon is an error"
        );
        assert!(
            row_on_failure(abandoned(), None, true, "d").is_err(),
            "no adapter reached: no row"
        );
        let other = GpuError::InvalidFormat("x".into());
        assert!(
            row_on_failure(other, Some(info()), true, "d").is_err(),
            "another error stays an error"
        );
        // the bound puts the full budget at half the wait, over the admission limit of a third
        let b = speed_lower_bound(&abandoned(), true, DISPATCH_WAIT).unwrap();
        assert!(b * f64::from(MARCH_WORK_BUDGET) * 1e-9 > DISPATCH_WAIT.as_secs_f64() / 3.0);
    }

    #[test]
    fn a_measured_row_reads_back_measured() {
        let line = speed_row(326.54, false, info(), "2026-11-26").tsv();
        assert!(!line.contains(">="), "{line}");
        assert!(!parse_adapter_speeds(&line).unwrap()[0].lower_bound);
    }
}
