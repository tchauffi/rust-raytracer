// Heatmap of the per-pixel metrics written by raytracer.wgsl.
// `PixelMetrics` is declared in pixel_metrics.wgsl, which is prepended to this shader.
//
// Two entry points, dispatched back to back with the same bind group:
//   reduce_max: folds this frame's metric into a running mean and finds the image-wide
//               maximum (atomically, with no CPU readback);
//   colorize:   maps mean / max through the colormap into `heat_image`.

struct HeatInfo {
    dims: vec4<u32>,   // x: width, y: height, z: padded_width, w: metric (HeatmapMetric)
    frames: vec4<u32>, // x: frames already averaged into heat_accum (0 = start fresh)
}

@group(0) @binding(0)
var<uniform> info: HeatInfo;

@group(0) @binding(1)
var<storage, read> metrics: array<PixelMetrics>;

// Running mean of the selected metric, one f32 per pixel (same padded indexing as metrics).
@group(0) @binding(2)
var<storage, read_write> heat_accum: array<f32>;

// Image-wide maximum of heat_accum as f32 bits. Non-negative floats order the same as
// their bit patterns, so integer atomicMax works. Must be zeroed before reduce_max.
@group(0) @binding(3)
var<storage, read_write> max_value: array<atomic<u32>>;

// Output colours, same layout as the raytracer's image buffer.
@group(0) @binding(4)
var<storage, read_write> heat_image: array<vec4<f32>>;

// Metric ids: must match the discriminants of `HeatmapMetric` in src/heatmap.rs.
const METRIC_PRIMARY_TRAVERSAL_STEPS: u32 = 0u;
const METRIC_PRIMARY_ISECT_CHECKS: u32 = 1u;
const METRIC_BOUNCE_TRAVERSAL_STEPS: u32 = 2u;
const METRIC_BOUNCE_ISECT_CHECKS: u32 = 3u;

// `count` per ray; 0 for a pixel that traced no rays of this kind.
fn per_ray(count: u32, rays: u32) -> f32 {
    if (rays == 0u) {
        return 0.0;
    }
    return f32(count) / f32(rays);
}

fn metric_value(m: PixelMetrics, metric: u32) -> f32 {
    switch metric {
        case METRIC_PRIMARY_TRAVERSAL_STEPS: {
            return per_ray(m.primary_traversal_steps, m.primary_rays);
        }
        case METRIC_PRIMARY_ISECT_CHECKS: {
            return per_ray(m.primary_isect_checks, m.primary_rays);
        }
        case METRIC_BOUNCE_TRAVERSAL_STEPS: {
            return per_ray(m.bounce_traversal_steps, m.bounce_rays);
        }
        case METRIC_BOUNCE_ISECT_CHECKS: {
            return per_ray(m.bounce_isect_checks, m.bounce_rays);
        }
        default: {
            return 0.0;
        }
    }
}

// Inferno-style colormap: dark purple -> orange -> pale yellow.
fn heat_color(t_in: f32) -> vec3<f32> {
    var stops = array<vec3<f32>, 7>(
        vec3<f32>(0.001, 0.000, 0.014),
        vec3<f32>(0.122, 0.047, 0.283),
        vec3<f32>(0.341, 0.062, 0.429),
        vec3<f32>(0.576, 0.148, 0.404),
        vec3<f32>(0.798, 0.239, 0.298),
        vec3<f32>(0.969, 0.490, 0.082),
        vec3<f32>(0.988, 1.000, 0.645),
    );
    let scaled = clamp(t_in, 0.0, 1.0) * 6.0;
    let lo = min(u32(floor(scaled)), 5u);
    let f = scaled - f32(lo);
    return mix(stops[lo], stops[lo + 1u], f);
}

// Inverse of the sRGB transfer function.
fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

@compute @workgroup_size(8, 8)
fn reduce_max(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= info.dims.x || id.y >= info.dims.y) {
        return;
    }
    let index = id.y * info.dims.z + id.x;

    let value = metric_value(metrics[index], info.dims.w);
    let frames = info.frames.x;
    var mean = value;
    if (frames > 0u) {
        // Running mean over frames, so the picture settles instead of flickering.
        mean = heat_accum[index] + (value - heat_accum[index]) / f32(frames + 1u);
    }
    heat_accum[index] = mean;
    atomicMax(&max_value[0], bitcast<u32>(mean));
}

@compute @workgroup_size(8, 8)
fn colorize(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= info.dims.x || id.y >= info.dims.y) {
        return;
    }
    let index = id.y * info.dims.z + id.x;

    let max_v = bitcast<f32>(atomicLoad(&max_value[0]));
    var t = 0.0;
    if (max_v > 0.0) {
        t = heat_accum[index] / max_v;
    }
    let color = heat_color(t);
    // Stored linear, like the raytracer's output: the display pass and the PPM writer
    // both sRGB-encode (without exposure or tonemapping for heatmaps), so decode here to
    // show the colormap's exact colours.
    heat_image[index] = vec4<f32>(srgb_to_linear(color), 1.0);
}
