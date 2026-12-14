// The browser surface (the `wasm` feature's #[wasm_bindgen] exports), run under node: the module that
// wasm-bindgen generates from the wasm32-unknown-unknown build is loaded from ALICE_SDF_WASM_PKG, and each export's
// value at fixed points is compared with the closed form written here in double precision, not with the crate's
// own code. A missing package, a missing export or 0 points compared fails.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import path from "node:path";

const pkg = process.env.ALICE_SDF_WASM_PKG;
assert.ok(pkg, "ALICE_SDF_WASM_PKG names the wasm-bindgen --target nodejs output directory");
const sdf = createRequire(import.meta.url)(path.resolve(pkg, "alice_sdf.js"));

// f32 arithmetic on values of size about 5: a few ulps of 5 is about 2e-6
const TOL = 1e-5;
const POINTS = [];
for (const x of [-2.3, -0.7, 0.0, 0.45, 1.9]) {
  for (const y of [-1.6, -0.2, 0.35, 1.25]) {
    for (const z of [-1.1, 0.15, 0.8, 2.6]) POINTS.push([x, y, z]);
  }
}

const len = (v) => Math.hypot(...v);
const maxv = (v, s) => v.map((t) => Math.max(t, s));

let compared = 0;
function near(got, want, what) {
  assert.equal(typeof got, "number", `${what}: not a number`);
  assert.ok(Math.abs(got - want) <= TOL, `${what}: got ${got}, closed form ${want}`);
  compared += 1;
}

test("sphere: |p - c| - r", () => {
  const c = [0.3, -0.4, 0.5], r = 1.2;
  for (const p of POINTS) {
    near(sdf.sdf_sphere(...p, ...c, r), len(p.map((t, i) => t - c[i])) - r, `sphere at ${p}`);
  }
});

test("box: |max(q, 0)| + min(max(q), 0), q = |p - c| - h", () => {
  const c = [0.2, 0.1, -0.3], h = [0.9, 0.5, 1.3];
  for (const p of POINTS) {
    const q = p.map((t, i) => Math.abs(t - c[i]) - h[i]);
    near(sdf.sdf_box(...p, ...c, ...h), len(maxv(q, 0)) + Math.min(Math.max(...q), 0), `box at ${p}`);
  }
});

test("torus around y: |(sqrt(x^2 + z^2) - R, y)| - r", () => {
  const R = 1.1, r = 0.35;
  for (const [x, y, z] of POINTS) {
    near(sdf.sdf_torus_w(x, y, z, R, r), Math.hypot(Math.hypot(x, z) - R, y) - r, `torus at ${[x, y, z]}`);
  }
});

test("capped cylinder along y: min(max(d), 0) + |max(d, 0)|, d = (sqrt(x^2 + z^2) - r, |y| - h)", () => {
  const r = 0.8, h = 0.6;
  for (const [x, y, z] of POINTS) {
    const d = [Math.hypot(x, z) - r, Math.abs(y) - h];
    near(sdf.sdf_cylinder_w(x, y, z, r, h), Math.min(Math.max(...d), 0) + len(maxv(d, 0)), `cylinder at ${[x, y, z]}`);
  }
});

test("union, intersection, subtraction: min(a, b), max(a, b), max(a, -b)", () => {
  const vals = [-1.5, -0.25, 0.0, 0.4, 2.75];
  for (const a of vals) {
    for (const b of vals) {
      near(sdf.op_union(a, b), Math.min(a, b), `union ${a} ${b}`);
      near(sdf.op_intersection(a, b), Math.max(a, b), `intersection ${a} ${b}`);
      near(sdf.op_subtraction(a, b), Math.max(a, -b), `subtraction ${a} ${b}`);
    }
  }
});

test("sphere batch: one distance per point, equal to the closed form", () => {
  const c = [-0.5, 0.25, 0.75], r = 0.6;
  const out = sdf.sphere_batch_flat(new Float32Array(POINTS.flat()), ...c, r);
  assert.equal(out.length, POINTS.length);
  POINTS.forEach((p, i) => near(out[i], len(p.map((t, k) => t - c[k])) - r, `batch at ${p}`));
});

test("version: the package version in Cargo.toml", () => {
  const toml = readFileSync(new URL("../../Cargo.toml", import.meta.url), "utf8");
  const want = /^\[package\][^[]*?^version\s*=\s*"([^"]+)"/m.exec(toml);
  assert.ok(want, "Cargo.toml [package] version");
  assert.equal(sdf.alice_sdf_version(), want[1]);
  compared += 1;
});

test("something was compared", () => {
  // 80 points x (sphere, box, torus, cylinder, batch) + 25 pairs x 3 operations + the version
  assert.equal(compared, 80 * 5 + 75 + 1);
});
