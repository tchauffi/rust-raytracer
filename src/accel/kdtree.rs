//! No acceleration structure: `shaders/accel/linear.wgsl` tests every primitive. A baseline,
//! and the smallest example of a builder.

use std::ops::Bound;

use bytemuck::{Pod, Zeroable};

use crate::aabb::Aabb;

use super::{AccelData, BuildPrimitive};

// https://pbr-book.org/3ed-2018/Primitives_and_Intersection_Acceleration/Kd-Tree_Accelerator
// rust technically has unions too, but they are clunky to use with auto impls and WGSL doesn't have them anyway.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuKdNode {
    pub a: u32, // split | onePrimitive | primitiveIndicesOffset
    pub b: u32, // flags | nPrims | aboveChild
}

pub fn build(primitives: &[BuildPrimitive]) -> AccelData {
    let bounds = primitives.iter().map(|p| p.bounds()).collect::<Aabb>();

    let prim_nums = (0..primitives.len() as u32).collect::<Vec<_>>();

    // same as pbr-book, except we avoid floating point conversions as well.
    let max_depth = 8 + (13 * primitives.len().ilog2() + 5) / 10;

    let mut nodes = Vec::new();
    let mut primitive_indices = Vec::new();

    build_tree(
        bounds,
        &prim_nums,
        primitives,
        max_depth,
        0,
        &mut nodes,
        &mut primitive_indices,
    );

    let mut data: Vec<u32> = Vec::new();
    for v in [bounds.min, bounds.max] {
        data.extend([v.x as f32, v.y as f32, v.z as f32].map(f32::to_bits));
    }
    data.resize(8, 0);
    for n in &nodes {
        data.extend([n.a, n.b]);
    }
    let index_offset = data.len() as u32;
    data.extend(&primitive_indices);

    AccelData {
        primitives: primitives.iter().map(|p| p.primitive).collect(),
        data: bytemuck::cast_slice(&data).to_vec(),
        info: [nodes.len() as u32, index_offset, 0, 0],
    }
}

impl GpuKdNode {
    fn interior(axis: u32, above_child: u32, split: f32) -> Self {
        #[cfg(debug_assertions)]
        if above_child >= (1 << 30) {
            panic!("Too many nodes in kD-tree, creating new nodes would corrupt tree")
        }
        Self {
            a: split.to_bits(),
            b: axis | (above_child << 2),
        }
    }
    fn leaf(prims: &[u32], primitive_indices: &mut Vec<u32>) -> Self {
        let np = prims.len() as u32;
        #[cfg(debug_assertions)]
        if np >= (1 << 30) {
            panic!("Creating leaf node with more than 2^30 primitives would corrupt tree")
        }

        Self {
            a: match np {
                0 => 0,
                1 => prims[0],
                _ => {
                    let offset = primitive_indices.len() as u32;
                    primitive_indices.extend(prims);
                    offset
                }
            },
            b: 3 | (np << 2),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum EdgeType {
    Start, // Ord sorts variants in definition order
    End,
}

#[derive(Clone, Copy, Debug)]
struct BoundEdge {
    t: f64,
    prim_num: u32,
    edge_type: EdgeType,
}

/// The best split found for a node, plus the sorted edges needed to classify primitives.
struct Split {
    axis: usize,
    offset: usize,
    t: f64,
    cost: f64,
    edges: Vec<BoundEdge>,
}

fn bound_edges(axis: usize, prim_nums: &[u32], primitives: &[BuildPrimitive]) -> Vec<BoundEdge> {
    let mut edges = Vec::with_capacity(prim_nums.len() * 2);
    for &pn in prim_nums {
        let b = primitives[pn as usize].bounds();
        edges.push(BoundEdge {
            t: b.min[axis],
            prim_num: pn,
            edge_type: EdgeType::Start,
        });
        edges.push(BoundEdge {
            t: b.max[axis],
            prim_num: pn,
            edge_type: EdgeType::End,
        });
    }
    edges.sort_unstable_by(|a, b| a.t.total_cmp(&b.t).then(a.edge_type.cmp(&b.edge_type)));
    edges
}

const MAX_PRIMS: usize = 4;
const ISECT_COST: f64 = 80.0;
const TRAV_COST: f64 = 1.0;
const EMPTY_BONUS: f64 = 0.5;

/// pbr-book's SAH implementation.
fn find_split(bounds: Aabb, prim_nums: &[u32], primitives: &[BuildPrimitive]) -> Option<Split> {
    let total_sa = bounds.surface_area();
    let first_axis = bounds.max_extent_axis();

    // try every axis, starting with the highest extent one.
    for axis in (0..3).map(|i| (first_axis + i) % 3) {
        let edges = bound_edges(axis, prim_nums, primitives);

        let mut best: Option<(usize, f64)> = None; // (offset, cost)

        let (mut n_below, mut n_above) = (0usize, prim_nums.len());

        for (i, e) in edges.iter().enumerate() {
            if e.edge_type == EdgeType::End {
                n_above -= 1;
            }
            if e.t > bounds.min[axis] && e.t < bounds.max[axis] {
                let (below, above) = bounds.split(axis, e.t);
                let p_below = below.surface_area() / total_sa;
                let p_above = above.surface_area() / total_sa;
                let bonus = if n_below == 0 || n_above == 0 {
                    EMPTY_BONUS
                } else {
                    0.0
                };
                let cost = TRAV_COST
                    + ISECT_COST
                        * (1.0 - bonus)
                        * (p_below * n_below as f64 + p_above * n_above as f64);
                if best.is_none_or(|(_, c)| cost < c) {
                    best = Some((i, cost));
                }
            }
            if e.edge_type == EdgeType::Start {
                n_below += 1;
            }
        }

        if let Some((offset, cost)) = best {
            let t = edges[offset].t;
            return Some(Split {
                axis,
                offset,
                t,
                cost,
                edges,
            });
        }
    }
    None
}

fn build_tree(
    bounds: Aabb,
    prim_nums: &[u32],
    primitives: &[BuildPrimitive],
    depth: u32,
    mut bad_refines: u32,
    nodes: &mut Vec<GpuKdNode>,
    primitive_indices: &mut Vec<u32>,
) {
    let make_leaf = |nodes: &mut Vec<GpuKdNode>, primitive_indices: &mut Vec<u32>| {
        nodes.push(GpuKdNode::leaf(prim_nums, primitive_indices));
    };

    if prim_nums.len() <= MAX_PRIMS || depth == 0 {
        return make_leaf(nodes, primitive_indices);
    }

    let Some(split) = find_split(bounds, prim_nums, primitives) else {
        return make_leaf(nodes, primitive_indices);
    };

    // cost if we didn't split the node at all.
    let old_cost = ISECT_COST * prim_nums.len() as f64;

    if split.cost > old_cost {
        bad_refines += 1;
    }
    if (split.cost > 4.0 * old_cost && prim_nums.len() < 16) || bad_refines == 3 {
        // further splitting is not worth it, so we stop here.
        return make_leaf(nodes, primitive_indices);
    }

    // Classify. A primitive that crosses the plane ends up in both lists.
    let below: Vec<u32> = split.edges[..split.offset]
        .iter()
        .filter(|e| e.edge_type == EdgeType::Start)
        .map(|e| e.prim_num)
        .collect();

    let above: Vec<u32> = split.edges[split.offset + 1..]
        .iter()
        .filter(|e| e.edge_type == EdgeType::End)
        .map(|e| e.prim_num)
        .collect();

    let (below_bounds, above_bounds) = bounds.split(split.axis, split.t);

    // The below child goes right after this node. Push a placeholder now and fill it in
    // once the above child's index is known.
    let node_index = nodes.len();
    nodes.push(GpuKdNode::zeroed());

    build_tree(
        below_bounds,
        &below,
        primitives,
        depth - 1,
        bad_refines,
        nodes,
        primitive_indices,
    );

    let above_child = nodes.len() as u32;
    nodes[node_index] = GpuKdNode::interior(split.axis as u32, above_child, split.t as f32);

    build_tree(
        above_bounds,
        &above,
        primitives,
        depth - 1,
        bad_refines,
        nodes,
        primitive_indices,
    );
}
