// Shared by raytracer.wgsl, raytracer_normals.wgsl and heatmap.wgsl (prepended at compile time, see
// src/raytracer_core.rs and src/heatmap.rs). Must match `PixelMetrics` in
// src/gpu_scene.rs field-for-field: 6 x u32 = 24 bytes, so the array stride is 24
// with no padding.
//
// Per-pixel metrics, summed over all samples of the pixel and split by ray kind: primary
// rays (from the camera) and bounced rays (every later segment). Dividing a count by its
// ray count gives the average per ray.
struct PixelMetrics {
    primary_traversal_steps: u32, // acceleration structure nodes visited by primary rays
    primary_isect_checks: u32,    // ray-primitive intersection tests by primary rays
    primary_rays: u32,            // primary rays traced
    bounce_traversal_steps: u32,  // same for bounced rays
    bounce_isect_checks: u32,
    bounce_rays: u32,
}

// The work of the ray currently being traced. The acceleration structure and the
// intersection routines count into this; `trace_ray` resets it per ray and adds it to the
// pixel's primary or bounce totals.
struct RayCounters {
    traversal_steps: u32,
    isect_checks: u32,
}
