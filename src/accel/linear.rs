//! No acceleration structure: `shaders/accel/linear.wgsl` tests every primitive.
//! A baseline and the smallest example of a builder.

use super::{AccelData, BuildPrimitive};

pub fn build(primitives: &[BuildPrimitive]) -> AccelData {
    AccelData {
        primitives: primitives.iter().map(|p| p.primitive).collect(),
        data: Vec::new(),
        info: [0; 4],
    }
}
