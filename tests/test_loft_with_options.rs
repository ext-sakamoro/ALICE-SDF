//! A polar loft with options: what it refuses, what a stored one is checked for, and its divisor.
//!
//! - Refused with a text that names the reason: an axis that is not two points, a near field distance
//!   that is not finite and above 0, no option or one given twice, and all that a plain loft refuses,
//!   in the same words.
//! - A stored loft is rebuilt on loading: changed bounds, a missing, unknown or doubled option and a
//!   wrong distance are refused. Another valid distance is another loft: it loads as the loft built
//!   with it, and the tree's identifiers tell the two apart.
//! - The divisor `L = 1 + 1.1 x step x (rows - 1) / length` is the closed form of a straight axis. It
//!   is compared with that formula in f64 on oblique axes, where a curvature sampled along the axis
//!   would come out of the rounding instead of being 0.
//! - Every way of evaluating the loft except the tree evaluator refuses it.
//!
//! Author: Moroya Sakamoto

use alice_sdf::prelude::*;
use alice_sdf::primitives::loft::LoftOption::{self, NearField};
use serde_json::{json, Value};

const ROWS: [f32; 8] = [1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.5, 0.5];

/// The input of a loft of circles or harmonics, changed by each case
#[derive(Clone)]
struct Input {
    axis: Vec<Vec3>,
    up: Vec3,
    harmonics: u32,
    rows: Vec<Vec<f32>>,
    caps: [f32; 2],
    options: Vec<LoftOption>,
}

impl Input {
    fn valid() -> Self {
        Self {
            axis: vec![Vec3::new(0.5, 0.9, 0.5), Vec3::new(-0.3, 0.2, 1.1)],
            up: Vec3::X,
            harmonics: 1,
            rows: ROWS.iter().map(|&r| vec![r, 0.1 * r, 0.0]).collect(),
            caps: [0.3, 0.0],
            options: vec![NearField(0.6)],
        }
    }

    fn changed(change: impl FnOnce(&mut Self)) -> Self {
        let mut input = Self::valid();
        change(&mut input);
        input
    }

    fn build(&self) -> Result<SdfNode, String> {
        SdfNode::loft_with_options(
            self.axis.clone(),
            self.up,
            self.harmonics,
            self.rows.clone(),
            self.caps,
            self.options.clone(),
        )
        .map_err(|e| e.to_string())
    }

    fn build_plain(&self) -> Result<SdfNode, String> {
        SdfNode::loft_capped(
            self.axis.clone(),
            self.up,
            self.harmonics,
            self.rows.clone(),
            self.caps,
        )
        .map_err(|e| e.to_string())
    }
}

fn refused(what: &str, result: Result<SdfNode, String>, text: &str) {
    match result {
        Ok(_) => panic!("{what}: accepted"),
        Err(e) => assert!(e.contains(text), "{what}: refused with \"{e}\""),
    }
}

#[test]
fn what_a_near_field_cannot_have_is_refused_by_name() {
    Input::valid().build().expect("the unchanged input");
    let straight = "a near field needs a straight axis of two points, it has 3";
    let distance = "a near field needs a finite distance above 0";
    let cases = [
        (
            "a bent axis",
            Input::changed(|i| i.axis.push(Vec3::new(-0.3, 1.2, 1.9))),
            straight,
        ),
        (
            "three points on one line",
            Input::changed(|i| i.axis = vec![Vec3::ZERO, Vec3::Y, 2.0 * Vec3::Y]),
            straight,
        ),
        (
            "NaN",
            Input::changed(|i| i.options = vec![NearField(f32::NAN)]),
            distance,
        ),
        (
            "infinity",
            Input::changed(|i| i.options = vec![NearField(f32::INFINITY)]),
            distance,
        ),
        (
            "0",
            Input::changed(|i| i.options = vec![NearField(0.0)]),
            distance,
        ),
        (
            "a negative distance",
            Input::changed(|i| i.options = vec![NearField(-0.6)]),
            distance,
        ),
        (
            "no option",
            Input::changed(|i| i.options.clear()),
            "needs an option",
        ),
        (
            "an option given twice",
            Input::changed(|i| i.options = vec![NearField(0.6), NearField(0.6)]),
            "given more than once",
        ),
        (
            "up of length 0",
            Input::changed(|i| i.up = Vec3::ZERO),
            "up is parallel to the axis",
        ),
        (
            "a slope past the range of f32",
            Input::changed(|i| {
                i.axis = vec![Vec3::ZERO, 1e-18 * Vec3::Y];
                i.harmonics = 0;
                i.rows = vec![vec![1e25], vec![2e25]];
                i.caps = [0.0, 0.0];
            }),
            "leave the range of f32",
        ),
    ];
    for (what, input, text) in &cases {
        refused(what, input.build(), text);
    }
}

#[test]
fn what_a_plain_loft_refuses_is_refused_in_the_same_words() {
    let cases = [
        ("one axis point", Input::changed(|i| i.axis.truncate(1))),
        ("no axis point", Input::changed(|i| i.axis.clear())),
        (
            "axis points that coincide",
            Input::changed(|i| i.axis[1] = i.axis[0]),
        ),
        (
            "an axis point that is not finite",
            Input::changed(|i| i.axis[0].x = f32::NAN),
        ),
        (
            "up along the axis",
            Input::changed(|i| i.up = i.axis[1] - i.axis[0]),
        ),
        ("one row", Input::changed(|i| i.rows.truncate(1))),
        ("no row", Input::changed(|i| i.rows.clear())),
        ("a short row", Input::changed(|i| i.rows[2].truncate(1))),
        (
            "a radius of 0",
            Input::changed(|i| i.rows[3] = vec![0.0; 3]),
        ),
        (
            "a negative dome height",
            Input::changed(|i| i.caps[1] = -0.1),
        ),
        ("too many harmonics", Input::changed(|i| i.harmonics = 65)),
    ];
    for (what, input) in &cases {
        match (input.build_plain(), input.build()) {
            (Err(plain), Err(near)) => assert_eq!(near, plain, "{what}"),
            (plain, near) => panic!(
                "{what}: plain loft refused {}, near field refused {}",
                plain.is_err(),
                near.is_err()
            ),
        }
    }
}

#[test]
fn a_cylinder_takes_any_distance_above_0() {
    // Equal circles, flat ends: every divisor is 1, and the field beside the cylinder is the distance
    let input = Input {
        axis: vec![Vec3::ZERO, 2.0 * Vec3::Y],
        up: Vec3::Z,
        harmonics: 0,
        rows: vec![vec![1.0], vec![1.0]],
        caps: [0.0, 0.0],
        options: Vec::new(),
    };
    for w in [f32::MIN_POSITIVE, 1e-3, 1.0, 1e30, f32::MAX] {
        let mut input = input.clone();
        input.options.push(NearField(w));
        let node = input.build().expect("a cylinder");
        for x in [1.25, 3.0, 9.0f32] {
            let d = eval(&node, Vec3::new(x, 0.75, 0.0));
            // some tens of roundings of values up to x
            assert!(
                (d - (x - 1.0)).abs() <= 5e-6 * x,
                "w {w}, x {x}: {d} is not {}",
                x - 1.0
            );
        }
    }
}

fn variant(v: &mut Value) -> &mut serde_json::Map<String, Value> {
    v.get_mut("LoftWithOptions")
        .and_then(Value::as_object_mut)
        .expect("the variant's fields")
}

fn load(v: &Value) -> Result<SdfNode, String> {
    serde_json::from_value::<SdfNode>(v.clone()).map_err(|e| e.to_string())
}

#[test]
fn a_stored_loft_loads_back_unchanged() {
    let node = Input::valid().build().expect("a loft");
    let v = serde_json::to_value(&node).expect("serialise");
    let back = load(&v).expect("a loft as built loads");
    assert_eq!(serde_json::to_value(&back).expect("serialise"), v);
    for p in [
        Vec3::ZERO,
        Vec3::new(1.5, 0.5, 0.8),
        Vec3::new(-2.0, 3.0, 1.0),
    ] {
        assert_eq!(eval(&back, p).to_bits(), eval(&node, p).to_bits(), "{p}");
    }
}

/// The unchanged input's stored form with another near field distance written into it
fn stored_with(w: f32) -> Value {
    let mut v = serde_json::to_value(Input::valid().build().expect("a loft")).expect("serialise");
    variant(&mut v).insert("options".into(), json!([{"NearField": w}]));
    v
}

#[test]
fn another_valid_distance_in_the_file_is_the_loft_built_with_it() {
    let before = Input::valid().build().expect("a loft");
    let mut compared = 0;
    for w in [0.05f32, 0.3, 1.2, 4.0] {
        let read = load(&stored_with(w)).expect("a valid distance loads");
        let built = Input::changed(|i| i.options = vec![NearField(w)])
            .build()
            .expect("a loft");
        assert_eq!(
            serde_json::to_value(&read).expect("serialise"),
            serde_json::to_value(&built).expect("serialise"),
            "w {w}"
        );
        // out to 6 from the axis: inside, in the near field, and where the far bound acts
        let mut moved = 0;
        for i in 0..20 {
            for j in 0..20 {
                let p = Vec3::new(
                    -6.0 + 0.6 * i as f32,
                    0.55 + 0.1 * j as f32,
                    -5.2 + 0.6 * j as f32,
                );
                let value = eval(&read, p).to_bits();
                assert_eq!(value, eval(&built, p).to_bits(), "w {w}, {p}");
                moved += usize::from(value != eval(&before, p).to_bits());
                compared += 1;
            }
        }
        // else a reader that keeps the old distance would pass
        assert!(moved > 0, "w {w}: no place tells it from the first loft");
    }
    assert_eq!(compared, 1600);
}

#[test]
fn another_distance_is_another_identifier() {
    let ids = |w: f32| {
        let node = SdfNode::sphere(0.4).union(load(&stored_with(w)).expect("a valid distance"));
        (tree_hash(&node), alice_sdf::cache::hash_sdf_node(&node))
    };
    // neighbours in f32 too
    let all = [0.05, 0.6, 0.6f32.next_up(), 1.2].map(ids);
    for (i, a) in all.iter().enumerate() {
        for b in &all[i + 1..] {
            assert_ne!(a.0, b.0, "tree_hash");
            assert_ne!(a.1, b.1, "hash_sdf_node");
        }
    }
    assert_eq!(ids(0.6), all[1], "the same distance, the same identifiers");
}

#[test]
fn a_changed_stored_loft_is_refused() {
    let stored = serde_json::to_value(Input::valid().build().expect("a loft")).expect("serialise");
    let distance = "a near field needs a finite distance above 0";
    for (what, options, text) in [
        ("no option", json!([]), "needs an option"),
        (
            "an option twice",
            json!([{"NearField": 0.6}, {"NearField": 0.7}]),
            "given more than once",
        ),
        (
            "the same option twice",
            json!([{"NearField": 0.6}, {"NearField": 0.6}]),
            "given more than once",
        ),
        ("an unknown option", json!([{"FarField": 0.6}]), "FarField"),
        (
            "an unknown option beside a valid one",
            json!([{"NearField": 0.6}, {"FarField": 0.6}]),
            "FarField",
        ),
        // JSON has no infinity; a number past f32 becomes one on reading
        ("not finite", json!([{"NearField": 1e39}]), distance),
        ("0", json!([{"NearField": 0.0}]), distance),
        (
            "a negative distance",
            json!([{"NearField": -0.6}]),
            distance,
        ),
        ("null", json!([{"NearField": null}]), "null"),
    ] {
        let mut v = stored.clone();
        variant(&mut v).insert("options".into(), options);
        refused(what, load(&v), text);
    }

    let mut v = stored.clone();
    variant(&mut v).remove("options");
    refused("no option field", load(&v), "options");

    let mut v = stored.clone();
    variant(&mut v)["axis"]
        .as_array_mut()
        .expect("the axis")
        .push(json!([-1.1, -0.5, 1.7]));
    refused(
        "a third axis point",
        load(&v),
        "straight axis of two points",
    );

    for key in ["l", "l2", "core", "reach"] {
        let mut v = stored.clone();
        let bounds = &mut variant(&mut v)["bounds"];
        let x = bounds[key].as_f64().expect(key);
        bounds[key] = json!(0.5 * x);
        refused(key, load(&v), "stored bounds differ");
    }
    for key in ["knots", "pieces", "lq"] {
        let mut v = stored.clone();
        let x = &mut variant(&mut v)["bounds"][key][0];
        *x = json!(0.5 * x.as_f64().expect(key) + 0.01);
        refused(key, load(&v), "stored bounds differ");
    }
}

#[test]
fn the_divisor_is_the_closed_form_of_a_straight_axis() {
    // In units of 2^-24, first order: the differences, squares, sum and root of the length 3.5; the row
    // step 1; times rows - 1, over the length, the factor 1.1 (its own rounding and the product) and the
    // sum 5. Together 9.5, rounded up
    const ALLOWED: f64 = 12.0 / 16_777_216.0;
    let axes = [
        ([0.5, 0.9, 0.5], [-0.3, 0.2, 1.1]),
        ([-0.8, 0.9, 0.8], [-1.6, -0.5, 0.1]),
        ([0.1, 0.2, 0.3], [0.4, -0.7, 0.6]),
        ([-0.35, 1.15, -0.45], [0.85, 0.05, 0.95]),
        ([1.3, -0.6, 0.7], [1.1, 0.9, -0.2]),
        ([0.0, 0.0, 0.0], [0.7, 0.7, 0.1]),
        ([2.1, 1.7, -1.9], [1.9, 2.6, -1.3]),
        ([-0.05, 0.33, 0.21], [0.62, 1.94, -0.77]),
    ];
    let mut compared = 0;
    for (a, b) in axes {
        let axis = [Vec3::from(a), Vec3::from(b)];
        let node = SdfNode::loft_with_options(
            axis.to_vec(),
            Vec3::X,
            0,
            ROWS.iter().map(|&r| vec![r]).collect(),
            [0.0, 0.0],
            vec![NearField(0.6)],
        )
        .expect("a straight loft");
        let SdfNode::LoftWithOptions { bounds, .. } = &node else {
            panic!("another node");
        };
        let step = ROWS
            .windows(2)
            .map(|w| (f64::from(w[0]) - f64::from(w[1])).abs())
            .fold(0.0, f64::max);
        let length = (axis[1].as_dvec3() - axis[0].as_dvec3()).length();
        let expected = 1.0 + 1.1 * step * (ROWS.len() - 1) as f64 / length;
        let off = (f64::from(bounds.l) / expected - 1.0).abs();
        println!("{a:?} to {b:?}: {:.2} units", off * 16_777_216.0);
        assert!(
            off <= ALLOWED,
            "{a:?} to {b:?}: L = {}, not {expected}",
            bounds.l
        );
        // One divisor: the same at every knot, nothing local left
        assert!(bounds
            .knots
            .iter()
            .all(|k| k.to_bits() == bounds.l.to_bits()));
        assert_eq!(bounds.knots.len(), ROWS.len());
        assert_eq!((bounds.m, bounds.fade, bounds.bknots.len()), (0.0, None, 0));
        compared += 1;
    }
    assert_eq!(compared, 8);
}

#[test]
fn the_other_evaluators_refuse_it_by_name() {
    let node = SdfNode::sphere(0.4).union(Input::valid().build().expect("a loft"));
    let name = "LoftWithOptions";
    let bytecode = CompiledSdf::try_compile(&node).expect_err("bytecode");
    assert!(format!("{bytecode:?}").contains(name), "{bytecode:?}");

    #[cfg(feature = "gpu")]
    {
        let wgsl = alice_sdf::compiled::WgslShader::try_transpile(
            &node,
            alice_sdf::compiled::TranspileMode::Hardcoded,
        )
        .expect_err("WGSL");
        assert!(wgsl.to_string().contains(name), "{wgsl}");
    }
    #[cfg(feature = "glsl")]
    {
        let glsl = alice_sdf::compiled::GlslShader::try_transpile(
            &node,
            alice_sdf::compiled::GlslTranspileMode::Hardcoded,
        )
        .expect_err("GLSL");
        assert!(glsl.to_string().contains(name), "{glsl}");
    }
    #[cfg(feature = "hlsl")]
    {
        let hlsl = alice_sdf::compiled::HlslShader::try_transpile(
            &node,
            alice_sdf::compiled::HlslTranspileMode::Hardcoded,
        )
        .expect_err("HLSL");
        assert!(hlsl.to_string().contains(name), "{hlsl}");
    }
    #[cfg(feature = "jit")]
    {
        let jit = alice_sdf::compiled::jit::JitCompiledSdf::compile(&node).map(|_| ());
        let e = jit.expect_err("JIT");
        assert!(format!("{e:?}").contains(name), "{e:?}");
    }
    #[cfg(feature = "rust")]
    {
        let source = alice_sdf::compiled::RustSource::transpile(&node).map(|_| ());
        let e = source.expect_err("Rust source");
        assert!(format!("{e:?}").contains(name), "{e:?}");
    }
}
