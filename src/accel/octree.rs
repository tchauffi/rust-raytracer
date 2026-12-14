//! Acceleration structure Octree.
//! The bounding box is subdivided in even octants recursively.
//! More primitives in an area means more recursion.

use bytemuck::{Pod, Zeroable};
use crate::aabb::Aabb;
use crate::gpu_scene::GpuPrimitive;
use super::{AccelData, BuildPrimitive};

// Max depth of 21 in 3 dimensions fits nicely inside u64, so don't go higher than 21 here.
const MAX_DEPTH: u8 = 21;
const GRID_SIZE: u32 = 1 << MAX_DEPTH;
const MAX_LEAF_SIZE: usize = 4;

struct MortonPrimitive {
    morton: u64,
    primitive_index: usize,
    bounds: Aabb,
}

// The node struct
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuOctreeNode {
    pub min: [f32; 4],
    pub max: [f32; 4],

    pub child_mask: u32,
    pub first_child: u32,
    pub first_primitive: u32,
    pub primitive_count: u32,
}

// The build function. Creates AccelData to send to GPU
pub fn build(primitives: &[BuildPrimitive]) -> AccelData {
    let bounds = primitives.iter().map(|p| p.bounds()).collect::<Aabb>();

    let mut nodes: Vec<GpuOctreeNode> = Vec::new();
    let mut ordered_primitives: Vec<GpuPrimitive> = Vec::new();

    let morton_primitives = sorted_morton_primitives(bounds, primitives);

    // Reserve the root, then fill it in.
    nodes.push(GpuOctreeNode::zeroed());
    build_tree(
        primitives,
        &morton_primitives,
        &mut nodes,
        &mut ordered_primitives,
        0,
        0,
        morton_primitives.len(),
        0,
    );

    let printdata = &bounds;
    let num_leaves = nodes.iter().filter(|n| n.primitive_count > 0).count();
    eprintln!("nodes: {}, leaves: {}, primitives: {}, o_primitives: {}, data: {:?}",
              nodes.len(), num_leaves, primitives.len(), ordered_primitives.len(), printdata);

    AccelData {
        primitives: ordered_primitives,
        data: bytemuck::cast_slice(&nodes).to_vec(),
        info: [nodes.len() as u32, 0, 0, 0],
    }
}

// Converts every primitive to Morton format and sorts
fn sorted_morton_primitives(bounds: Aabb, primitives: &[BuildPrimitive]) -> Vec<MortonPrimitive> {
    let mut morton_primitives = Vec::with_capacity(primitives.len());

    for (i, primitive) in primitives.iter().enumerate() {
        let centroid = primitive.centroid;

        let x = quantize(
            centroid.x,
            bounds.min.x,
            bounds.max.x,
        );

        let y = quantize(
            centroid.y,
            bounds.min.y,
            bounds.max.y,
        );

        let z = quantize(
            centroid.z,
            bounds.min.z,
            bounds.max.z,
        );

        let morton = morton_encode(x, y, z);

        morton_primitives.push(MortonPrimitive {
            morton,
            primitive_index: i,
            bounds: primitive.bounds(),
        });
    }

    morton_primitives.sort_by_key(|p| p.morton);

    morton_primitives
}

// Builds the octree recursively, writing the node for `mortons[start..end]` into the
// already-reserved slot `nodes[node_index]`.
//
// The children of a node are stored contiguously (one slot per set bit of `child_mask`,
// in child order), because the shader finds child `c` at
// `first_child + popcount(child_mask & ((1 << c) - 1))`. So all child slots are reserved
// before recursing into any of them; recursing first would put each child's subtree in
// between its siblings.
fn build_tree(
    primitives: &[BuildPrimitive],
    mortons: &[MortonPrimitive],
    nodes: &mut Vec<GpuOctreeNode>,
    ordered_primitives: &mut Vec<GpuPrimitive>,
    node_index: usize,
    start: usize,
    end: usize,
    level: u8,
) -> Aabb {
    let primitive_count = end - start;

    // Stop dividing nodes if number of primitives becomes too small or depth gets too big
    if primitive_count <= MAX_LEAF_SIZE || level >= MAX_DEPTH {
        // Get union of primitive bounds and store it
        // This way empty space is discarded
        let mut bounds = mortons[start].bounds;
        for i in (start + 1)..end {
            bounds = bounds.union(mortons[i].bounds);
        }

        let first_primitive = ordered_primitives.len() as u32;

        for i in start..end {
            ordered_primitives.push(primitives[mortons[i].primitive_index].primitive);
        }

        // Store undivided node
        nodes[node_index] = GpuOctreeNode {
            min: [bounds.min.x as f32, bounds.min.y as f32, bounds.min.z as f32, 0.0],
            max: [bounds.max.x as f32, bounds.max.y as f32, bounds.max.z as f32, 0.0],
            child_mask: 0,
            first_child: 0,
            first_primitive,
            primitive_count: primitive_count as u32,
        };

        return bounds;
    }

    let shift = 3 * (MAX_DEPTH - level - 1);
    let mut ranges = [None; 8];

    let mut i = start;
    while i < end {
        let child = ((mortons[i].morton >> shift) & 0b111) as usize;
        let range_start = i;
        i += 1;

        while i < end {
            let next = ((mortons[i].morton >> shift) & 0b111) as usize;
            if next != child {
                break;
            }
            i += 1;
        }

        ranges[child] = Some((range_start, i));
    }

    // Reserve one contiguous slot per non-empty child, to be filled in by the recursion.
    let mut mask = 0u32;
    let first_child = nodes.len();
    for (child_id, range) in ranges.iter().enumerate() {
        if range.is_some() {
            mask |= 1 << child_id;
            nodes.push(GpuOctreeNode::zeroed());
        }
    }

    let mut child_bounds: Option<Aabb> = None;

    // Recurse for every child node
    let mut slot = first_child;
    for &(begin, finish) in ranges.iter().flatten() {
        let bounds = build_tree(
            primitives,
            mortons,
            nodes,
            ordered_primitives,
            slot,
            begin,
            finish,
            level + 1,
        );
        slot += 1;

        child_bounds = Some(match child_bounds {
            None => bounds,
            Some(existing) => bounds.union(existing),
        });
    }

    let bounds = child_bounds.unwrap();

    // Update node value
    nodes[node_index as usize] = GpuOctreeNode {
        min: [bounds.min.x as f32, bounds.min.y as f32, bounds.min.z as f32, 0.0],
        max: [bounds.max.x as f32, bounds.max.y as f32, bounds.max.z as f32, 0.0],
        child_mask: mask,
        first_child: first_child as u32,
        first_primitive: 0,
        primitive_count: 0,
    };

    bounds
}

// Convert our f64 coordinates to u32 for Morton
fn quantize(value: f64, min: f64, max: f64) -> u32 {
    let normalized = ((value - min) / (max - min))
        .clamp(0.0, 1.0);

    (normalized * ((GRID_SIZE - 1) as f64)) as u32
}

// Add zeroes in between bits: abc -> 00a00b00c = a00b00c
fn split_by_3(mut x: u64) -> u64 {
    x &= 0x1fffff;

    x = (x | x << 32) & 0x1f00000000ffff;
    x = (x | x << 16) & 0x1f0000ff0000ff;
    x = (x | x << 8)  & 0x100f00f00f00f00f;
    x = (x | x << 4)  & 0x10c30c30c30c30c3;
    x = (x | x << 2)  & 0x1249249249249249;

    x
}

// Creates a unique u64 key for every point in space
fn morton_encode(x: u32, y: u32, z: u32) -> u64 {
    split_by_3(x as u64)
        | (split_by_3(y as u64) << 1)
        | (split_by_3(z as u64) << 2)
}
