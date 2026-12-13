//! Acceleration structures, switchable at runtime.
//!
//! Each structure is a builder on the CPU ([`AccelKind::build`]) plus a traversal function
//! in WGSL ([`AccelKind::wgsl`]). The renderer compiles one shader variant per structure, so
//! each structure gets its own GPU node layout and traversal code; nothing is shared except
//! the interface described in `shaders/accel/common.wgsl`.
//!
//! # Adding an acceleration structure
//!
//! 1. Add a variant to [`AccelKind`] and to [`AccelKind::ALL`], and give it a
//!    [`label`](AccelKind::label).
//! 2. Write the builder, e.g. `src/accel/my_structure.rs` with
//!    `pub fn build(primitives: &[BuildPrimitive]) -> AccelData`, and dispatch to it from
//!    [`AccelKind::build`]. It returns the primitives in whatever order the traversal wants,
//!    the node data as raw bytes (use `bytemuck::cast_slice` on a `#[repr(C)]` `Pod` struct
//!    matching your WGSL struct), and four `u32`s that end up in `scene.accel_info`.
//! 3. Write the traversal, e.g. `src/shaders/accel/my_structure.wgsl`, defining
//!    `fn accel_trace(origin, dir) -> HitInfo` and, if it needs node data,
//!    `@group(0) @binding(4) var<storage, read> my_nodes: array<MyNode>;`. Return it from
//!    [`AccelKind::wgsl`]. `shaders/accel/linear.wgsl` is the smallest example,
//!    `shaders/accel/bvh.wgsl` a full one.
//!
//! The new structure then appears in the live renderer's "Acceleration" dropdown and as
//! `gpu_raytracer --accel <name>`.
//!
//! Limits: the structure gets one storage buffer (binding 4). If it needs more (say nodes
//! plus a primitive index list), pack them into the one buffer and put the offsets in
//! `info`, or add a binding and raise [`crate::raytracer_core::COMPUTE_STORAGE_BUFFERS`].

pub mod bvh;
pub mod kdtree;
pub mod linear;
pub mod octree;

use crate::aabb::Aabb;

use crate::gpu_scene::GpuPrimitive;
use crate::vec3::Vec3;

/// A primitive handed to a builder: the GPU primitive plus its bounds, precomputed.
#[derive(Clone, Copy, Debug)]
pub struct BuildPrimitive {
    pub primitive: GpuPrimitive,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    /// Center of the bounds.
    pub centroid: Vec3,
}

impl BuildPrimitive {
    pub fn new(primitive: GpuPrimitive, bounds_min: Vec3, bounds_max: Vec3) -> Self {
        BuildPrimitive {
            primitive,
            bounds_min,
            bounds_max,
            centroid: (bounds_min + bounds_max) * 0.5,
        }
    }

    /// The primitive's bounds as an [`Aabb`].
    pub fn bounds(&self) -> Aabb {
        Aabb::new(self.bounds_min, self.bounds_max)
    }
}

/// What a builder produces; uploaded to the GPU as is.
#[derive(Clone, Debug, Default)]
pub struct AccelData {
    /// Every primitive, in the order the traversal expects (e.g. BVH leaf order). Becomes
    /// the `primitives` array in the shader.
    pub primitives: Vec<GpuPrimitive>,
    /// Contents of the storage buffer at binding 4 (the nodes). May be empty.
    pub data: Vec<u8>,
    /// Copied into `scene.accel_info` (e.g. node count, grid resolution).
    pub info: [u32; 4],
}

/// The selectable acceleration structures. See the module docs to add one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(not(target_arch = "wasm32"), derive(clap::ValueEnum))]
pub enum AccelKind {
    /// Binary BVH, binned SAH build
    #[default]
    Bvh,
    /// Kd tree
    KdTree,
    /// No acceleration structure: test every primitive
    Linear,
    /// Octree
    Octree,
}

impl AccelKind {
    pub const ALL: [AccelKind; 4] = [Self::Bvh, Self::KdTree, Self::Linear, Self::Octree];

    /// Human-readable name, for UI.
    pub fn label(self) -> &'static str {
        match self {
            Self::Bvh => "BVH (SAH)",
            Self::KdTree => "kD-tree (SAH)",
            Self::Linear => "No acceleration",
            Self::Octree => "Octree (SAH)",
        }
    }

    /// Builds the structure over `primitives` (never called with an empty slice).
    pub fn build(self, primitives: &[BuildPrimitive]) -> AccelData {
        match self {
            Self::Bvh => bvh::build(primitives),
            Self::KdTree => kdtree::build(primitives),
            Self::Linear => linear::build(primitives),
            Self::Octree => octree::build(primitives),
        }
    }

    /// The WGSL that defines `accel_trace` for this structure (see `shaders/accel/common.wgsl`).
    pub fn wgsl(self) -> &'static str {
        match self {
            Self::Bvh => include_str!("../shaders/accel/bvh.wgsl"),
            Self::KdTree => include_str!("../shaders/accel/kdtree.wgsl"),
            Self::Linear => include_str!("../shaders/accel/linear.wgsl"),
            Self::Octree => include_str!("../shaders/accel/octree.wgsl"),
        }
    }
}

/// Helpers shared by the traversals, compiled into every variant.
pub const COMMON_WGSL: &str = include_str!("../shaders/accel/common.wgsl");
