@group(0) @binding(0)
var t_diffuse: texture_2d<f32>;
@group(0) @binding(1)
var s_diffuse: sampler;

// Must match `State::display_settings` in live_raytracer.rs.
struct DisplaySettings {
    exposure: f32,    // linear multiplier (2^EV)
    encode_srgb: f32, // 1 = apply the sRGB transfer here (the surface format doesn't)
    _unused0: f32,
    _unused1: f32,
};

@group(0) @binding(2)
var<uniform> display: DisplaySettings;

fn linear_to_srgb(x: vec3<f32>) -> vec3<f32> {
    let c = clamp(x, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = c * 12.92;
    let high = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(high, low, c <= vec3<f32>(0.0031308));
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) tex_coords: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) in_vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;

    // Full-screen triangle
    let x = f32(i32(in_vertex_index) / 2) * 4.0 - 1.0;
    let y = f32(i32(in_vertex_index) & 1) * 4.0 - 1.0;

    out.clip_position = vec4<f32>(x, y, 0.0, 1.0);
    out.tex_coords = vec2<f32>((x + 1.0) / 2.0, (y + 1.0) / 2.0);

    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let hdr = max(textureSample(t_diffuse, s_diffuse, in.tex_coords).rgb, vec3<f32>(0.0)) * display.exposure;
    var sdr = clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0));

    // sometimes the display surface does srgb conversion already, so only do this when necessary.
    if (display.encode_srgb > 0.5) {
        sdr = linear_to_srgb(sdr);
    }
    return vec4<f32>(sdr, 1.0);
}
