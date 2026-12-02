//! A 2D tree as WGSL: prints the shader `WgslShader::transpile_2d` makes for a ring with a bar
//! across it, and, when a GPU is present, its distances along the x axis next to the CPU's
//!
//! ```text
//! cargo run --example sdf2d_wgsl --features gpu
//! ```
//!
//! Author: Moroya Sakamoto

use alice_sdf::compiled::{GpuEvaluator, WgslShader};
use alice_sdf::prelude::*;

fn main() {
    let shape = Sdf2dNode::Union(
        Box::new(Sdf2dNode::ring(1.0, 0.1)),
        Box::new(Sdf2dNode::Rotate {
            child: Box::new(Sdf2dNode::rect(0.9, 0.08)),
            angle: 0.6,
        }),
    );
    let shader = WgslShader::transpile_2d(&shape);
    println!("{}", shader.source);
    let points: Vec<Vec3> = (0..=8)
        .map(|i| Vec3::new(i as f32 * 0.25 - 1.0, 0.0, 0.0))
        .collect();
    match GpuEvaluator::from_shader(&shader) {
        Ok(gpu) => match gpu.eval_batch(&points) {
            Ok(d) => {
                for (p, g) in points.iter().zip(&d) {
                    println!(
                        "x {:5.2}: gpu {g:9.5} cpu {:9.5}",
                        p.x,
                        eval_2d(&shape, [p.x, p.y])
                    );
                }
            }
            Err(e) => println!("gpu evaluation failed: {e}"),
        },
        Err(e) => println!("no GPU here ({e}); the shader above is what would run"),
    }
}
