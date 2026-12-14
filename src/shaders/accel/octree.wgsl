// The octree node; same structure as in octree.rs
struct OctreeNode {
    min: vec4<f32>,
    max: vec4<f32>,

    child_mask: u32,
    first_child: u32,
    first_primitive: u32,
    primitive_count: u32,
};

@group(0) @binding(4) var<storage, read> octree_data: array<OctreeNode>;

// Each visited inner node pops one entry and pushes up to 8, so a depth-first walk of a tree
// of depth MAX_DEPTH (21, see octree.rs) needs at most 21 * 7 + 1 = 148 entries.
const OCTREE_MAX_STACK_SIZE: u32 = 148u;

//fn octree_node(i: u32) -> OctreeNode {
//    return OctreeNode(
//        octree_vec4(i*12u),
//        octree_vec4(i*12u+4u),
//        octree_data[i*12u+8u],
//        octree_data[i*12u+9u],
//        octree_data[i*12u+10u],
//        octree_data[i*12u+11u],
//    );
//}
//fn octree_vec4(w: u32) -> vec4<f32> {
//    return vec4<f32>(bitcast<f32>(octree_data[w]), bitcast<f32>(octree_data[w + 1u]), bitcast<f32>(octree_data[w + 2u]), bitcast<f32>(octree_data[w + 3u]));
//}

fn accel_trace(origin: vec3<f32>, dir: vec3<f32>) -> HitInfo {
    var closest_hit = no_hit();
    let node_count = scene.accel_info.x;
    if (node_count == 0u) {
        return closest_hit;
    }

    let safe_dir = make_safe_dir(dir);
    let inv_dir = 1.0 / safe_dir;

    // clip the ray to the scene bounds
    //let t1 = (octree_data[0u].min.xyz - origin) * inv_dir;
    //let t2 = (octree_data[0u].max.xyz - origin) * inv_dir;
    //var t_min = max(max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z)), 0.0);
    //var t_max = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));

    //if (t_min > t_max) {
    //    return closest_hit;
    //}

    var stack: array<u32, OCTREE_MAX_STACK_SIZE>;
    stack[0] = 0u;
    var stack_size = 1u;

    loop {
        if (stack_size == 0u) {
            break;
        }
        stack_size -= 1u;

        let node_index = stack[stack_size];
        if (node_index >= node_count) {
            continue;
        }
        ray_counters.traversal_steps = ray_counters.traversal_steps + 1u;
        let node = octree_data[node_index];

        // Missed nodes (LARGE_DISTANCE) and nodes further away than the closest hit are skipped
        let node_dist = aabb_entry_distance(origin, inv_dir, node.min.xyz, node.max.xyz);
        if (node_dist >= closest_hit.dist) {
            continue;
        }

        // Leaf node handling
        // A node that contains primitives is a leaf node
        if (node.primitive_count > 0u) {
            for (var i = 0u; i < node.primitive_count; i++) {
                let hit = intersect_primitive(origin, dir, primitives[node.first_primitive + i]);

                if (hit.hit && hit.dist < closest_hit.dist) {
                    closest_hit = hit;
                }
            }
        }

        // We want to get the nearest nodes to the origin first
        // Therefore, we order the visit sequence through the ray direction xyz sign combination
        var ray_octant: u32 = 0u;
        if (safe_dir.x < 0.0) { ray_octant |= 1u; }
        if (safe_dir.y < 0.0) { ray_octant |= 2u; }
        if (safe_dir.z < 0.0) { ray_octant |= 4u; }

        // Put children on stack, farthest first so the nearest child is popped first
        for (var j = 0u; j < 8u; j++) {
            let child_id = (7u - j) ^ ray_octant;

            if ((node.child_mask & (1u << child_id)) == 0u) {
                continue;
            }

            let offset = child_offset(node.child_mask, child_id);
            let child_index = node.first_child + offset;

            if (stack_size < OCTREE_MAX_STACK_SIZE) {
                stack[stack_size] = child_index;
                stack_size += 1u;
            }
        }
    }

    return closest_hit;
}

fn child_offset(mask: u32, child_id: u32) -> u32 {
    let bits_before = mask & ((1u << child_id) - 1u);

    return countOneBits(bits_before);
}
