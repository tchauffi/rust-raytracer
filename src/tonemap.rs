//! Turning linear HDR radiance into display values: exposure, then the sRGB transfer
//! function. Values above 1 after exposure clip. The live viewer does the same in
//! `shaders/display.wgsl`; keep the two in sync.

/// Linear multiplier for an exposure in stops (EV): `2^ev`.
pub fn exposure_scale(ev: f32) -> f32 {
    ev.exp2()
}

/// sRGB transfer function (encoding) for a linear value, clipped to [0, 1].
pub fn linear_to_srgb(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

