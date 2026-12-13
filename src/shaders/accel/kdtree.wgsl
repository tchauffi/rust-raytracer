struct KdNode {
    // interior: split position (f32 bits). leaf: the primitive (1 prim) or an index-list offset
    a: u32,
    // low 2 bits: axis 0/1/2, or 3 = leaf. upper 30: above child (interior) or prim count (leaf)
    b: u32,
};

struct KdTodo {
    node: u32,
    t_min: f32,
    t_max: f32,
};

@group(0) @binding(4) var<storage, read> kd_data: array<u32>;

const KD_NODES_START: u32 = 8u;
const KD_MAX_STACK_SIZE: u32 = 64u;

fn kd_node(i: u32) -> KdNode {
    let w = KD_NODES_START + 2u * i;
    return KdNode(kd_data[w], kd_data[w + 1u]);
}
fn kd_vec3(w: u32) -> vec3<f32> {
    return vec3<f32>(bitcast<f32>(kd_data[w]), bitcast<f32>(kd_data[w + 1u]), bitcast<f32>(kd_data[w + 2u]));
}

fn kd_is_leaf(n: KdNode) -> bool    { return (n.b & 3u) == 3u; }
fn kd_axis(n: KdNode) -> u32        { return n.b & 3u; }
fn kd_split(n: KdNode) -> f32       { return bitcast<f32>(n.a); }
fn kd_above_child(n: KdNode) -> u32 { return n.b >> 2u; }
fn kd_n_prims(n: KdNode) -> u32     { return n.b >> 2u; }

fn accel_trace(origin: vec3<f32>, dir: vec3<f32>) -> HitInfo {
    var closest_hit = no_hit();
    let primitive_count = scene.resolution.z;
    let node_count = scene.accel_info.x;
    if (primitive_count == 0u || node_count == 0u) {
        return closest_hit;
    }

    let safe_dir = make_safe_dir(dir);
    let inv_dir = 1.0 / safe_dir;

    // clip the ray to the scene bounds
    let t1 = (kd_vec3(0u) - origin) * inv_dir;
    let t2 = (kd_vec3(3u) - origin) * inv_dir;
    var t_min = max(max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z)), 0.0);
    var t_max = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));

    if (t_min > t_max) {
        return closest_hit;
    }

    let index_offset = scene.accel_info.y;
    var stack: array<KdTodo, KD_MAX_STACK_SIZE>;
    var stack_size = 0u;
    var node_index = 0u;

    loop {
        if (closest_hit.dist < t_min) {
            break;
        }

        ray_counters.traversal_steps = ray_counters.traversal_steps + 1u;
        let node = kd_node(node_index);

        if (!kd_is_leaf(node)) {
            let axis = kd_axis(node);
            let split = kd_split(node);

            // compute plane distance
            let o = origin[axis];
            let t_plane = (split - o) * inv_dir[axis];

            // order children by proximity to the origin of the ray
            let below_first = o < split || (o == split && safe_dir[axis] <= 0.0);
            let below = node_index + 1u;
            let above = kd_above_child(node);
            let first = select(above, below, below_first);
            let second = select(below, above, below_first);

            if (t_plane > t_max || t_plane <= 0.0) {
                // ray doesn't reach the far child, so we skip it.
                node_index = first;
            } else if (t_plane < t_min) {
                // ray is already past the near child, so we skip it.
                node_index = second;
            } else {
                // push the second child onto the job stack, then proceed
                // with the first child.
                if (stack_size < KD_MAX_STACK_SIZE) { // this is always true in practice.
                    stack[stack_size] = KdTodo(second, t_plane, t_max);
                    stack_size = stack_size + 1u;
                }
                node_index = first;
                t_max = t_plane;
            }
            continue;
        }

        // current node is a leaf node -> test it's primitives
        let n = kd_n_prims(node);
        if (n == 1u) {
            // only one primitive to check
            let hit = intersect_primitive(origin, dir, primitives[node.a]);
            if (hit.hit && hit.dist < closest_hit.dist) {
                closest_hit = hit;
            }
        } else {
            for (var i = 0u; i < n; i = i + 1u) {
                let primitive_id = kd_data[index_offset + node.a + i];
                let hit = intersect_primitive(origin, dir, primitives[primitive_id]);
                if (hit.hit && hit.dist < closest_hit.dist) {
                    closest_hit = hit;
                }
            }
        }

        // empty stack -> we're done!
        if (stack_size == 0u) {
            break;
        }

        // grab the next job from the stack
        stack_size = stack_size - 1u;
        let todo = stack[stack_size];
        node_index = todo.node;
        t_min = todo.t_min;
        t_max = todo.t_max;
    }

    return closest_hit;
}
