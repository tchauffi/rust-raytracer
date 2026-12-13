// Bounding volume hierarchy (binary, SAH-built). Built by `src/accel/bvh.rs`.
//
// accel_info.x: node count (0 = no nodes; falls back to testing every primitive).
// Node 0 is the root. Leaves (`prim_count > 0`) own `primitives[left_first .. left_first +
// prim_count]`; inner nodes have children `left_first` and `right_child`.

struct BvhNode {
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    left_first: u32,
    prim_count: u32,
    right_child: u32,
    _padding: u32,
};

@group(0) @binding(4)
var<storage, read> bvh_nodes: array<BvhNode>;

const BVH_STACK_SIZE: u32 = 64u;

// Slab test. Returns the entry distance, or LARGE_DISTANCE if the ray misses the box.
fn aabb_entry_distance(origin: vec3<f32>, inv_dir: vec3<f32>, bounds_min: vec3<f32>, bounds_max: vec3<f32>) -> f32 {
    let t1 = (bounds_min - origin) * inv_dir;
    let t2 = (bounds_max - origin) * inv_dir;
    let tmin = max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z));
    let tmax = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));
    if (tmax >= max(tmin, 0.0)) {
        return tmin;
    }
    return LARGE_DISTANCE;
}

fn accel_trace(origin: vec3<f32>, dir: vec3<f32>) -> HitInfo {
    var closest_hit = no_hit();
    let primitive_count = scene.resolution.z;
    if (primitive_count == 0u) {
        return closest_hit;
    }

    let node_count = scene.accel_info.x;
    if (node_count == 0u) {
        for (var i: u32 = 0u; i < primitive_count; i = i + 1u) {
            let hit = intersect_primitive(origin, dir, primitives[i]);
            if (hit.hit && hit.dist < closest_hit.dist) {
                closest_hit = hit;
            }
        }
        return closest_hit;
    }

    let safe_dir = make_safe_dir(dir);
    let inv_dir = 1.0 / safe_dir;

    var stack: array<u32, BVH_STACK_SIZE>;
    var stack_size: u32 = 1u;
    stack[0u] = 0u;

    loop {
        if (stack_size == 0u) {
            break;
        }
        stack_size = stack_size - 1u;
        let node_index = stack[stack_size];
        if (node_index >= node_count) {
            continue;
        }
        ray_counters.traversal_steps = ray_counters.traversal_steps + 1u;
        let node = bvh_nodes[node_index];
        let entry = aabb_entry_distance(origin, inv_dir, node.bounds_min.xyz, node.bounds_max.xyz);
        if (entry >= closest_hit.dist) {
            continue;
        }

        if (node.prim_count > 0u) {
            let start = node.left_first;
            let end = start + node.prim_count;
            for (var i = start; i < end; i = i + 1u) {
                if (i >= primitive_count) {
                    break;
                }
                let hit = intersect_primitive(origin, dir, primitives[i]);
                if (hit.hit && hit.dist < closest_hit.dist) {
                    closest_hit = hit;
                }
            }
        } else {
            let left = node.left_first;
            let right = node.right_child;

            var left_entry = LARGE_DISTANCE;
            var right_entry = LARGE_DISTANCE;

            if (left < node_count) {
                let left_node = bvh_nodes[left];
                left_entry = aabb_entry_distance(origin, inv_dir, left_node.bounds_min.xyz, left_node.bounds_max.xyz);
            }
            if (right < node_count) {
                let right_node = bvh_nodes[right];
                right_entry = aabb_entry_distance(origin, inv_dir, right_node.bounds_min.xyz, right_node.bounds_max.xyz);
            }

            if (left_entry < right_entry) {
                if (right_entry < closest_hit.dist && stack_size < BVH_STACK_SIZE) {
                    stack[stack_size] = right;
                    stack_size = stack_size + 1u;
                }
                if (left_entry < closest_hit.dist && stack_size < BVH_STACK_SIZE) {
                    stack[stack_size] = left;
                    stack_size = stack_size + 1u;
                }
            } else {
                if (left_entry < closest_hit.dist && stack_size < BVH_STACK_SIZE) {
                    stack[stack_size] = left;
                    stack_size = stack_size + 1u;
                }
                if (right_entry < closest_hit.dist && stack_size < BVH_STACK_SIZE) {
                    stack[stack_size] = right;
                    stack_size = stack_size + 1u;
                }
            }
        }
    }

    return closest_hit;
}
