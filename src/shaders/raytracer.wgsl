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
    // x: first row of this dispatch, y: row count (0 = every row), z: index of the first
    // sample traced by this dispatch (> 0: blend into the samples already in `image`).
    row_range: vec4<u32>,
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
    params: vec4<f32>, // x: roughness, y: metallic, z: material_type, w: texture layer (< 0 = none)
    emissive: vec4<f32>, // xyz: emitted radiance
    // x: transmission (probability of the glass lobe), y: index of refraction,
    // z: thin-walled (1) or solid (0). See `material_to_gpu` in gpu_scene.rs.
    transmission: vec4<f32>,
    clearcoat: vec4<f32>,
};

struct HitInfo {
    dist: f32,
    normal: vec3<f32>,
    color: vec3<f32>,
    hit: bool,
    roughness: f32,
    metallic: f32,
    material_type: f32,
    emission: vec3<f32>,
    transmission: f32, // probability of the glass lobe
    ior: f32,
    thin_walled: bool,
    clearcoat: f32,
    clearcoat_roughness: f32,
};

const PI: f32 = 3.141592653589793;

@group(0) @binding(0)
var<uniform> scene: SceneUniform;

@group(0) @binding(1)
var<storage, read> primitives: array<Primitive>;

@group(0) @binding(2)
var<storage, read> materials: array<Material>;

@group(0) @binding(3)
var<storage, read_write> image: array<vec4<f32>>;

@group(0) @binding(5)
var environment_map: texture_2d<f32>;

@group(0) @binding(6)
var environment_sampler: sampler;

// Per-pixel metrics (`PixelMetrics` is declared in pixel_metrics.wgsl, which is
// prepended to this shader), with the same padded indexing as `image`.
// Each invocation writes only its own slot, so no atomics are needed.
@group(0) @binding(7)
var<storage, read_write> metrics: array<PixelMetrics>;

// Base color textures (sRGB, decoded to linear on sampling), one array layer each.
@group(0) @binding(8)
var base_color_textures: texture_2d_array<f32>;

@group(0) @binding(9)
var base_color_sampler: sampler;

// Per-invocation accumulators (private = not shared between invocations).
// Zero-initialised by default. `ray_counters` holds the ray being traced; `trace_ray`
// folds it into the pixel totals.
var<private> pixel_metrics: PixelMetrics;
var<private> ray_counters: RayCounters;

const LARGE_DISTANCE: f32 = 1e30;

// PCG3D: a high-quality integer hash (Mark Jarzynski & Marc Olano, JCGT 2020).
// Replaces the old fract(sin(...)) hash, which had poor decorrelation and
// relied on sin() precision that varies between GPUs.
fn pcg3d(v_in: vec3<u32>) -> vec3<u32> {
    var v = v_in * 1664525u + 1013904223u;
    v.x = v.x + v.y * v.z;
    v.y = v.y + v.z * v.x;
    v.z = v.z + v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x = v.x + v.y * v.z;
    v.y = v.y + v.z * v.x;
    v.z = v.z + v.x * v.y;
    return v;
}

fn hash_float3(value: vec3<u32>) -> f32 {
    // Map the top word of the PCG3D output to [0, 1).
    return f32(pcg3d(value).x) * (1.0 / 4294967296.0);
}

fn random2(pixel: vec2<u32>, sample: u32, frame_seed: u32) -> vec2<f32> {
    let seed0 = vec3<u32>(pixel.x, pixel.y, sample + frame_seed * 1000u);
    let seed1 = seed0 + vec3<u32>(17u, 59u, 83u);
    return vec2<f32>(hash_float3(seed0), hash_float3(seed1));
}

fn random_float(seed: vec3<u32>) -> f32 {
    return hash_float3(seed);
}

fn random_unit_vector(seed: vec3<u32>) -> vec3<f32> {
    let u = random_float(seed);
    let v = random_float(seed + vec3<u32>(1u, 1u, 1u));
    let theta = 2.0 * PI * u;
    let z = v * 2.0 - 1.0;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return vec3<f32>(cos(theta) * r, sin(theta) * r, z);
}

fn random_pair(seed: vec3<u32>) -> vec2<f32> {
    let r = pcg3d(seed);
    return vec2<f32>(f32(r.x), f32(r.y)) * (1.0 / 4294967296.0);
}

fn reflect(incident: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    return incident - 2.0 * dot(incident, normal) * normal;
}

// Cosine-weighted hemisphere sampling around `normal`. The cosine term in the
// diffuse rendering equation cancels the pdf (cos/PI), so paths sampled this way
// need only weight throughput by the surface albedo.
fn cosine_sample_hemisphere(normal: vec3<f32>, seed: vec3<u32>) -> vec3<f32> {
    let xi = random_pair(seed);
    let r = sqrt(xi.x);
    let theta = 2.0 * PI * xi.y;
    let x = r * cos(theta);
    let y = r * sin(theta);
    let z = sqrt(max(0.0, 1.0 - xi.x));

    // Build an orthonormal basis around the normal.
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(normal.y) > 0.999);
    let tangent = normalize(cross(up, normal));
    let bitangent = cross(normal, tangent);
    return normalize(tangent * x + bitangent * y + normal * z);
}

// Reflectance at normal incidence for an interface with index ratio `eta`.
fn f0_from_ior(eta: f32) -> f32 {
    let r = (1.0 - eta) / (1.0 + eta);
    return r * r;
}

// Schlick approximation of the Fresnel reflectance.
fn fresnel_schlick(f0: f32, cos_theta: f32) -> f32 {
    let c = clamp(cos_theta, 0.0, 1.0);
    return f0 + (1.0 - f0) * pow(1.0 - c, 5.0);
}

// Choose an outgoing direction for the surface interaction.
// - Glass (the caller picked the glass lobe, with probability `transmission`):
//   stochastically reflect or transmit using the Fresnel (Schlick) reflectance with
//   index of refraction `ior`. Solid glass refracts and can totally internally
//   reflect; thin-walled glass (a single sheet, e.g. a window pane) passes light
//   straight through, as entry and exit refraction cancel.
// - Otherwise: specular and diffuse lobes are selected stochastically with
//   probability `metallic`; because each lobe's BRDF weight is cancelled by its
//   selection probability, the caller updates throughput simply with *= albedo,
//   keeping the path tracer energy conserving (no ad-hoc loss factors).
fn scatter_direction_indirect(
    incident_dir: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
    metallic: f32,
    glass: bool,
    ior: f32,
    thin_walled: bool,
    clearcoat: bool,
    clearcoat_roughness: f32,
    seed: vec3<u32>
) -> vec3<f32> {
    if (clearcoat) {
        let reflected = reflect(incident_dir, normal);
        var dir = reflected;
        if (roughness > 0.01) {
            let perturb = random_unit_vector(seed + vec3<u32>(7u, 11u, 13u)) * clearcoat_roughness;
            dir = normalize(reflected + perturb);
        }
        // Keep glossy reflections in the upper hemisphere.
        if (dot(dir, normal) < 0.0) {
            dir = reflected;
        }
        return dir;
    }
    if (glass) {
        let unit_in = normalize(incident_dir);
        // Outward normal points away from the surface; orient it against the
        // incoming ray and pick the index ratio for entering vs exiting glass.
        // A thin wall is always entered from air.
        let front_face = dot(unit_in, normal) < 0.0;
        let oriented_n = select(-normal, normal, front_face);
        let eta = select(ior, 1.0 / ior, front_face || thin_walled);

        let cos_theta = min(dot(-unit_in, oriented_n), 1.0);
        let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));

        let reflectance = fresnel_schlick(f0_from_ior(eta), cos_theta);

        let xi = random_float(seed + vec3<u32>(211u, 97u, 41u));
        // Total internal reflection (solid glass only), or a Fresnel-weighted reflection.
        let reflecting = (!thin_walled && eta * sin_theta > 1.0) || reflectance > xi;

        if (reflecting) {
            let reflected = reflect(unit_in, oriented_n);
            // Frosted glass: perturb the reflection, keeping it above the surface.
            if (roughness > 0.01) {
                let perturb = random_unit_vector(seed + vec3<u32>(7u, 11u, 13u)) * roughness;
                let rough_dir = normalize(reflected + perturb);
                if (dot(rough_dir, oriented_n) > 0.0) {
                    return rough_dir;
                }
            }
            return reflected;
        }

        // Thin-walled: the two refractions cancel, so the ray keeps its direction.
        let refracted = select(refract(unit_in, oriented_n, eta), unit_in, thin_walled);
        // Frosted glass: perturb the refraction, keeping it on the transmitted
        // side (the opposite hemisphere from the oriented normal).
        if (roughness > 0.01) {
            let perturb = random_unit_vector(seed + vec3<u32>(23u, 29u, 31u)) * roughness;
            let rough_dir = normalize(refracted + perturb);
            if (dot(rough_dir, oriented_n) < 0.0) {
                return rough_dir;
            }
        }
        return refracted;
    }

    // backface hits have the normal the wrong way, this fixes that.
    // this fixes some bugs in the bathroom gltf scene.
    let facing_normal = select(-normal, normal, dot(incident_dir, normal) < 0.0);

    let select_specular = random_float(seed + vec3<u32>(101u, 53u, 29u)) < metallic;
    if (select_specular) {
        let reflected = reflect(incident_dir, facing_normal);
        var dir = reflected;
        if (roughness > 0.01) {
            let perturb = random_unit_vector(seed + vec3<u32>(7u, 11u, 13u)) * roughness;
            dir = normalize(reflected + perturb);
        }
        // Keep glossy reflections in the upper hemisphere.
        if (dot(dir, facing_normal) < 0.0) {
            dir = reflected;
        }
        return dir;
    }
    return cosine_sample_hemisphere(facing_normal, seed);
}

fn sky_color(ray_dir: vec3<f32>) -> vec3<f32> {
    // Convert ray direction to spherical UV coordinates for environment mapping
    let dir = normalize(ray_dir);
    let u = 0.5 + atan2(dir.z, dir.x) / (2.0 * PI);
    let v = 0.5 - asin(dir.y) / PI;

    // Wrap u and clamp v
    let uv = vec2<f32>(fract(u), clamp(v, 0.0, 1.0));

    // Sample the environment map using the sampler (this handles filtering properly)
    let env_color = textureSampleLevel(environment_map, environment_sampler, uv, 0.0);

    // Apply environment strength (stored in ambient_color.w)
    let environment_strength = scene.ambient_color.w;

    // Return the environment color scaled by strength (exposure already applied during texture loading)
    return env_color.rgb * environment_strength;
}

fn intersect_triangle(origin: vec3<f32>, dir: vec3<f32>, prim: Primitive) -> HitInfo {
    ray_counters.isect_checks = ray_counters.isect_checks + 1u;
    var info = no_hit();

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
        let mat = materials[prim.material];
        info.color = mat.color.xyz;
        if (mat.params.w >= 0.0) {
            let uv = prim.uv01.xy * w + prim.uv01.zw * u + prim.uv2.xy * v;
            let texel = textureSampleLevel(
                base_color_textures, base_color_sampler, uv, i32(mat.params.w), 0.0);
            info.color = info.color * texel.xyz;
        }
        info.roughness = mat.params.x;
        info.metallic = mat.params.y;
        info.material_type = mat.params.z;
        info.emission = mat.emissive.xyz;
        info.transmission = mat.transmission.x;
        info.ior = mat.transmission.y;
        info.thin_walled = mat.transmission.z > 0.5;
        info.clearcoat = mat.clearcoat.x;
        info.clearcoat_roughness = mat.clearcoat.y;
    }

    return info;
}

fn intersect_sphere(origin: vec3<f32>, dir: vec3<f32>, prim: Primitive) -> HitInfo {
    ray_counters.isect_checks = ray_counters.isect_checks + 1u;
    var info = no_hit();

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
        let mat = materials[prim.material];
        info.color = mat.color.xyz;
        info.roughness = mat.params.x;
        info.metallic = mat.params.y;
        info.material_type = mat.params.z;
        info.emission = mat.emissive.xyz;
        info.transmission = mat.transmission.x;
        info.ior = mat.transmission.y;
        info.thin_walled = mat.transmission.z > 0.5;
        info.clearcoat = mat.clearcoat.x;
        info.clearcoat_roughness = mat.clearcoat.y;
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
    return HitInfo(LARGE_DISTANCE, vec3<f32>(0.0), vec3<f32>(0.0), false, 0.5, 0.0, 0.0, vec3<f32>(0.0), 0.0, 1.5, false, 0.0, 0.0);
}

fn debug_hit(dir: vec3<f32>, color: vec3<f32>) -> HitInfo {
    return HitInfo(0.0, dir, color, true, 0.5, 0.5, 0.5, vec3<f32>(0.5), 0.0, 1.5, false, 0.0, 0.0);
}

// `primary`: a camera ray (counted separately from bounced rays in the metrics).
fn trace_ray(origin: vec3<f32>, dir: vec3<f32>, primary: bool) -> HitInfo {
    ray_counters = RayCounters(0u, 0u);
    // The acceleration structure (shaders/accel/*.wgsl) covers every triangle and sphere.
    let hit = accel_trace(origin, dir);
    if (primary) {
        pixel_metrics.primary_traversal_steps += ray_counters.traversal_steps;
        pixel_metrics.primary_isect_checks += ray_counters.isect_checks;
        pixel_metrics.primary_rays += 1u;
    } else {
        pixel_metrics.bounce_traversal_steps += ray_counters.traversal_steps;
        pixel_metrics.bounce_isect_checks += ray_counters.isect_checks;
        pixel_metrics.bounce_rays += 1u;
    }
    return hit;
}

// Clamp the luminance of an indirect contribution to suppress fireflies: rare
// very bright paths (e.g. a glossy/refractive bounce that catches the sun)
// otherwise leave speckles that persist through temporal accumulation. Applied
// only to bounced light, never to the directly-visible background.
const FIREFLY_MAX_LUMINANCE: f32 = 8.0;

fn clamp_firefly(contribution: vec3<f32>) -> vec3<f32> {
    let luminance = dot(contribution, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (luminance > FIREFLY_MAX_LUMINANCE) {
        return contribution * (FIREFLY_MAX_LUMINANCE / luminance);
    }
    return contribution;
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

    let samples = max(scene.render_config.x, 1u);
    let first_sample = scene.row_range.z;
    let max_bounces = max(scene.render_config.y, 1u);
    let frame_seed = scene.render_config.w; // Frame counter for temporal variation
    let origin = scene.camera_position.xyz;
    let pixel_coords = vec2<u32>(global_id.x, global_id.y);
    var color_accum = vec3<f32>(0.0);

    // indirect samples
    for (var i: u32 = 0u; i < samples; i = i + 1u) {
        let sample = first_sample + i;
        let jitter = random2(pixel_coords, sample, frame_seed);
        let u = (f32(global_id.x) + jitter.x) / f32(width);
        let v = (f32(global_id.y) + jitter.y) / f32(height);

        var ray_origin = origin;
        var ray_dir = normalize(
            scene.lower_left_corner.xyz + scene.horizontal.xyz * u + scene.vertical.xyz * v - origin,
        );
        var throughput = vec3<f32>(1.0, 1.0, 1.0);
        var radiance = vec3<f32>(0.0);
        var path_active = true;

        for (var bounce: u32 = 0u; bounce < max_bounces; bounce = bounce + 1u) {
            let hit = trace_ray(ray_origin, ray_dir, bounce == 0u);
            if (!hit.hit) {
                // Ray escaped to the environment: collect sky radiance. This is
                // the only place sky light enters the path, so each surface is
                // lit exactly once (no per-bounce double counting). The primary
                // ray (bounce 0) is the directly-visible background and is kept
                // unclamped; bounced contributions are firefly-clamped.
                let contribution = throughput * sky_color(ray_dir);
                if (bounce == 0u) {
                    radiance = radiance + contribution;
                } else {
                    radiance = radiance + clamp_firefly(contribution);
                }
                path_active = false;
                break;
            }

            let hit_pos = ray_origin + ray_dir * hit.dist;

            let bounce_seed = vec3<u32>(
                pixel_coords.x + 17u * bounce + 13u * sample,
                pixel_coords.y + 31u * bounce + 7u * sample,
                sample * max_bounces + bounce + frame_seed * 1000u,
            );

            // Emissive surfaces add their radiance, weighted by the path so far.
            if (any(hit.emission > vec3<f32>(0.0))) {
                let emitted = throughput * hit.emission;
                if (bounce == 0u) {
                    radiance = radiance + emitted;
                } else {
                    radiance = radiance + clamp_firefly(emitted);
                }
            }

            let unit_in = normalize(ray_dir);
            let cos_theta = dot(-unit_in, hit.normal);

            // Pick the clearcoat lobe with probability `clearcoat` * fresnel coefficient.
            // we should only do clearcoat for reflected rays (not refracted ones), hence the front_face check.
            let front_face = cos_theta > 0.0;
            let p_coat = select(0.0, hit.clearcoat * fresnel_schlick(0.04, cos_theta), front_face);
            let is_coat = random_float(bounce_seed + vec3<u32>(218u, 27u, 116u)) < p_coat;

            // Pick the glass lobe with probability `transmission` (like the metal lobe is
            // picked with probability `metallic`, the selection cancels the lobe weight).
            let is_glass = random_float(bounce_seed + vec3<u32>(47u, 191u, 89u)) < hit.transmission;

            // Lighting from other sources is gathered by tracing the
            // scattered ray. With cosine-weighted diffuse sampling and stochastic
            // lobe selection, the throughput update is just *= albedo (the BRDF
            // weights and pdfs cancel), so the estimator stays energy conserving.
            // Albedo multiplication should not happen for clearcoat bounces though.
            if (!is_coat) {
                throughput = throughput * hit.color;
            }

            ray_dir = scatter_direction_indirect(ray_dir, hit.normal, hit.roughness, hit.metallic, is_glass, hit.ior, hit.thin_walled, is_coat, hit.clearcoat_roughness, bounce_seed);
            // Offset along whichever side of the surface the new ray leaves on,
            // so transmitted (refracted) rays are pushed inside, not back out.
            let offset_normal = select(-hit.normal, hit.normal, dot(ray_dir, hit.normal) >= 0.0);
            ray_origin = hit_pos + offset_normal * 1e-3;
        }

        // Paths that exhaust the bounce budget approximate their remaining
        // contribution with the environment along the last scattered direction.
        // This is a bounded approximation, not a re-add of already-counted light.
        if (path_active) {
            radiance = radiance + clamp_firefly(throughput * sky_color(ray_dir));
        }

        color_accum = color_accum + radiance;
    }

    if (first_sample == 0u) {
        image[pixel_index] = vec4<f32>(color_accum / f32(samples), 1.0);
        metrics[pixel_index] = pixel_metrics;
    } else {
        // Running mean over every sample traced so far for this frame; metrics are summed.
        let previous = image[pixel_index].xyz * f32(first_sample);
        image[pixel_index] = vec4<f32>((previous + color_accum) / f32(first_sample + samples), 1.0);
        let before = metrics[pixel_index];
        metrics[pixel_index] = PixelMetrics(
            before.primary_traversal_steps + pixel_metrics.primary_traversal_steps,
            before.primary_isect_checks + pixel_metrics.primary_isect_checks,
            before.primary_rays + pixel_metrics.primary_rays,
            before.bounce_traversal_steps + pixel_metrics.bounce_traversal_steps,
            before.bounce_isect_checks + pixel_metrics.bounce_isect_checks,
            before.bounce_rays + pixel_metrics.bounce_rays,
        );
    }
}
