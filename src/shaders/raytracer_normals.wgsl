struct SceneUniform {
    resolution: vec4<u32>, // x: width, y: height, z: primitive count, w: unused
    camera_position: vec4<f32>,
    lower_left_corner: vec4<f32>,
    horizontal: vec4<f32>,
    vertical: vec4<f32>,
    light_direction: vec4<f32>, // xyz: direction, w: strength
    light_color: vec4<f32>,
    ambient_color: vec4<f32>,
    render_config: vec4<u32>,
    accel_info: vec4<u32>,
    row_range: vec4<u32>, // x: first row, y: row count (0 = every row), z: first sample (unused here)
};

// One primitive: a triangle or a sphere (must match `GpuPrimitive` in gpu_scene.rs).
// - Triangle: p0, p1, p2 are the vertices and n0..n2 the vertex normals.
// - Sphere: p0 is the center and p1.x the radius.
struct Primitive {
    p0: vec3<f32>,
    kind: u32,
    p1: vec3<f32>,
    material: u32, // index into `materials`
    p2: vec3<f32>,
    _padding: u32,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    uv01: vec4<f32>, // triangle texture coordinates: (u0, v0, u1, v1)
    uv2: vec4<f32>,  // (u2, v2, _, _)
};

const PRIMITIVE_SPHERE: u32 = 1u;

struct Material {
    color: vec4<f32>,  // xyz: color, w: unused
    params: vec4<f32>, // x: roughness, y: metallic, z: material_type, w: unused
    emissive: vec4<f32>, // xyz: emitted radiance
    transmission: vec4<f32>, // x: transmission, y: ior, z: thin-walled (see raytracer.wgsl)
    clearcoat: vec4<f32>,
};

struct HitInfo {
    dist: f32,
    normal: vec3<f32>,
    color: vec3<f32>,
    hit: bool,
};

@group(0) @binding(0)
var<uniform> scene: SceneUniform;

@group(0) @binding(1)
var<storage, read> primitives: array<Primitive>;

@group(0) @binding(2)
var<storage, read> materials: array<Material>;

@group(0) @binding(3)
var<storage, read_write> image: array<vec4<f32>>;

// The acceleration structure code counts its work here; this shader has no metrics
// binding, so the counts are simply discarded.
var<private> ray_counters: RayCounters;

const LARGE_DISTANCE: f32 = 1e30;

fn intersect_triangle(origin: vec3<f32>, dir: vec3<f32>, prim: Primitive) -> HitInfo {
    var info = HitInfo(LARGE_DISTANCE, vec3<f32>(0.0), vec3<f32>(0.0), false);

    let v0 = prim.p0;
    let edge1 = prim.p1 - v0;
    let edge2 = prim.p2 - v0;
    let h = cross(dir, edge2);
    let a = dot(edge1, h);

    if (abs(a) < 1e-6) {
        return info;
    }

    let f = 1.0 / a;
    let s = origin - v0;
    let u = f * dot(s, h);

    if (u < 0.0 || u > 1.0) {
        return info;
    }

    let q = cross(s, edge1);
    let v = f * dot(dir, q);

    if (v < 0.0 || (u + v) > 1.0) {
        return info;
    }

    let t = f * dot(edge2, q);

    if (t > 1e-4) {
        info.dist = t;
        let w = 1.0 - u - v;
        let interpolated = prim.n0.xyz * w + prim.n1.xyz * u + prim.n2.xyz * v;
        info.normal = normalize(interpolated);
        info.hit = true;
        info.color = materials[prim.material].color.xyz;
    }

    return info;
}

fn intersect_sphere(origin: vec3<f32>, dir: vec3<f32>, prim: Primitive) -> HitInfo {
    var info = HitInfo(LARGE_DISTANCE, vec3<f32>(0.0), vec3<f32>(0.0), false);

    let center = prim.p0;
    let radius = prim.p1.x;
    let oc = origin - center;
    let a = dot(dir, dir);
    let half_b = dot(oc, dir);
    let c = dot(oc, oc) - radius * radius;
    let discriminant = half_b * half_b - a * c;

    if (discriminant < 0.0) {
        return info;
    }

    let sqrt_disc = sqrt(discriminant);
    var t = (-half_b - sqrt_disc) / a;

    if (t < 1e-4) {
        t = (-half_b + sqrt_disc) / a;
    }

    if (t > 1e-4) {
        let hit_pos = origin + dir * t;
        info.dist = t;
        info.normal = normalize(hit_pos - center);
        info.hit = true;
        info.color = materials[prim.material].color.xyz;
    }

    return info;
}

fn intersect_primitive(origin: vec3<f32>, dir: vec3<f32>, prim: Primitive) -> HitInfo {
    if (prim.kind == PRIMITIVE_SPHERE) {
        return intersect_sphere(origin, dir, prim);
    }
    return intersect_triangle(origin, dir, prim);
}

// A miss, for `accel_trace` to start from (see shaders/accel/common.wgsl).
fn no_hit() -> HitInfo {
    return HitInfo(LARGE_DISTANCE, vec3<f32>(0.0), vec3<f32>(0.0), false);
}

fn debug_hit(dir: vec3<f32>, color: vec3<f32>) -> HitInfo {
    return HitInfo(0.0, dir, color, true);
}

fn trace_ray(origin: vec3<f32>, dir: vec3<f32>) -> HitInfo {
    return accel_trace(origin, dir);
}

// End (exclusive) of the band of rows this dispatch traces.
fn row_range_end() -> u32 {
    if (scene.row_range.y == 0u) {
        return scene.resolution.y;
    }
    return min(scene.resolution.y, scene.row_range.x + scene.row_range.y);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) dispatch_id: vec3<u32>) {
    // A dispatch may cover only a band of rows (see `Raytracer::encode_render_rows`).
    let global_id = vec3<u32>(dispatch_id.x, dispatch_id.y + scene.row_range.x, dispatch_id.z);
    if (global_id.x >= scene.resolution.x || global_id.y >= row_range_end()) {
        return;
    }

    let width = scene.resolution.x;
    let height = scene.resolution.y;
    let padded_width = scene.render_config.z; // Padded width for buffer alignment
    let pixel_index = global_id.y * padded_width + global_id.x;

    let origin = scene.camera_position.xyz;
    let u = (f32(global_id.x) + 0.5) / f32(width);
    let v = (f32(global_id.y) + 0.5) / f32(height);

    let ray_dir = normalize(
        scene.lower_left_corner.xyz + scene.horizontal.xyz * u + scene.vertical.xyz * v - origin,
    );

    let hit = trace_ray(origin, ray_dir);

    var color: vec3<f32>;
    if (hit.hit) {
        // Display normals as colors: convert from [-1, 1] to [0, 1]
        color = (hit.normal + vec3<f32>(1.0)) * 0.5;
    } else {
        // Sky color
        let t = 0.5 * (ray_dir.y + 1.0);
        let white = vec3<f32>(1.0, 1.0, 1.0);
        let blue = vec3<f32>(0.5, 0.7, 1.0);
        color = vec3<f32>(0.0, 0.0, 0.0);
    }

    image[pixel_index] = vec4<f32>(color, 1.0);
}
