// ---------------------------------------------------------------------------
// Acceleration structure interface
// ---------------------------------------------------------------------------
//
// Every acceleration structure is one WGSL file in this directory, compiled in between
// this file and the host shader (`raytracer.wgsl` or `raytracer_normals.wgsl`); see
// `AccelKind::wgsl` in src/accel/mod.rs. It must define
//
//     fn accel_trace(origin: vec3<f32>, dir: vec3<f32>) -> HitInfo
//
// returning the closest hit along the ray (or `no_hit()`), and may declare
// `@group(0) @binding(4)` as a read-only storage buffer of any type: it holds the bytes
// the Rust builder returned in `AccelData::data`.
//
// Provided by the host shader (WGSL declarations are order-independent):
//   scene.resolution.z                         primitive count
//   scene.accel_info                           the builder's `AccelData::info`, verbatim
//   primitives: array<Primitive>               in the order the builder returned them
//   intersect_primitive(origin, dir, prim)     -> HitInfo (counts an intersection test)
//   no_hit()                                   -> HitInfo with dist = LARGE_DISTANCE
//   ray_counters.traversal_steps               increment once per node visited
//   LARGE_DISTANCE

// Nudges near-zero direction components away from zero so `1.0 / dir` stays finite.
fn make_safe_dir(dir: vec3<f32>) -> vec3<f32> {
    let eps = 1e-6;
    let sign_x = select(1.0, -1.0, dir.x < 0.0);
    let sign_y = select(1.0, -1.0, dir.y < 0.0);
    let sign_z = select(1.0, -1.0, dir.z < 0.0);
    let adjust_x = select(0.0, sign_x * eps, abs(dir.x) < eps);
    let adjust_y = select(0.0, sign_y * eps, abs(dir.y) < eps);
    let adjust_z = select(0.0, sign_z * eps, abs(dir.z) < eps);
    return vec3<f32>(dir.x + adjust_x, dir.y + adjust_y, dir.z + adjust_z);
}

// Slab test. Returns the entry distance, or LARGE_DISTANCE if the ray misses the box.
fn aabb_entry_distance(origin: vec3<f32>, inv_dir: vec3<f32>, bounds_min: vec3<f32>, bounds_max: vec3<f32>) -> f32 {
    let t1 = (bounds_min - origin) * inv_dir;
    let t2 = (bounds_max - origin) * inv_dir;
    let tmin = max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z));
    let tmax = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));
    if (tmax >= max(tmin, 0.0)) {
        return  max(tmin, 0.0);
    }
    return LARGE_DISTANCE;
}
