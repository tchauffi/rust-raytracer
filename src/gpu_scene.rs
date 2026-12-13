// GPU Scene Setup Module
// This module provides utilities for setting up scenes for GPU raytracing.
// Note: The GPU uses its own WGSL shader implementation of lighting,
// separate from the CPU Scene and Light structs.

use crate::accel::{AccelData, AccelKind, BuildPrimitive};
use crate::camera::Camera;
use crate::material::{Material, MaterialType};
use crate::mesh::{Mesh, TextureImage};
use crate::sphere::Sphere;
use crate::vec3::Vec3;
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

/// Primitive kind tags (must match `raytracer.wgsl`).
pub const PRIMITIVE_TRIANGLE: u32 = 0;
pub const PRIMITIVE_SPHERE: u32 = 1;

/// One primitive: a triangle or a sphere. Both live in the same buffer so a single
/// acceleration structure can span every mesh and sphere in the scene. Must match the WGSL `Primitive`.
///
/// - Triangle: `p0`, `p1`, `p2` are the vertices, `n0`..`n2` the vertex normals.
/// - Sphere: `p0` is the center, `p1[0]` the radius; the rest is unused.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuPrimitive {
    pub p0: [f32; 3],
    pub kind: u32,
    pub p1: [f32; 3],
    /// Index into the material table.
    pub material: u32,
    pub p2: [f32; 3],
    pub _padding: u32,
    pub n0: [f32; 4],
    pub n1: [f32; 4],
    pub n2: [f32; 4],
    /// Triangle texture coordinates: `uv01` = (u0, v0, u1, v1), `uv2` = (u2, v2, 0, 0).
    pub uv01: [f32; 4],
    pub uv2: [f32; 4],
}

/// Entry of the material table, referenced by [`GpuPrimitive::material`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMaterial {
    pub color: [f32; 4],    // xyz: color, w: unused
    pub params: [f32; 4], // x: roughness, y: metallic, z: material_type (0 diffuse, 1 metallic, 2 glass), w: base color texture layer (-1 = none)
    pub emissive: [f32; 4], // xyz: emitted radiance, w: unused
    /// x: transmission (probability of the glass lobe), y: index of refraction,
    /// z: thin-walled (1) or solid (0), w: unused.
    pub transmission: [f32; 4],
    pub clearcoat: [f32; 4], // x: factor, y: roughness, zw: unused
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SceneUniform {
    pub resolution: [u32; 4], // width, height, primitive_count, unused
    pub camera_position: [f32; 4],
    pub lower_left_corner: [f32; 4],
    pub horizontal: [f32; 4],
    pub vertical: [f32; 4],
    pub light_direction: [f32; 4], // xyz: direction, w: intensity
    pub light_color: [f32; 4],
    pub ambient_color: [f32; 4],
    pub render_config: [u32; 4], // samples_per_pixel, max_bounces, padded_width_in_pixels, frame_seed
    pub accel_info: [u32; 4],    // `AccelData::info` of the current acceleration structure
    /// x: first image row traced by a dispatch, y: row count (0 = every row). See
    /// `Raytracer::encode_render_rows`.
    pub row_range: [u32; 4],
}

/// Per-pixel metrics written by `raytracer.wgsl` (binding 7), one entry per pixel
/// in the same padded row layout as the image buffer. Must match the WGSL
/// `PixelMetrics` struct field-for-field. Counters are summed over every sample of the
/// pixel, separately for primary rays (from the camera) and bounced rays (all later path
/// segments); divide by the matching ray count for per-ray averages.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct PixelMetrics {
    /// Acceleration structure nodes visited by primary rays (see `shaders/accel/common.wgsl`).
    pub primary_traversal_steps: u32,
    /// Ray-primitive intersection tests (triangles + spheres) by primary rays.
    pub primary_isect_checks: u32,
    /// Primary rays traced.
    pub primary_rays: u32,
    /// Nodes visited by bounced rays.
    pub bounce_traversal_steps: u32,
    /// Intersection tests by bounced rays.
    pub bounce_isect_checks: u32,
    /// Bounced rays traced.
    pub bounce_rays: u32,
}

impl SceneUniform {
    /// Updates the primitive count and `accel_info` for new `geometry`.
    pub fn set_geometry(&mut self, geometry: &GpuGeometry) {
        self.resolution[2] = geometry.accel.primitives.len() as u32;
        self.accel_info = geometry.accel.info;
    }
}

pub fn vec3_to_array(vec: Vec3, w: f32) -> [f32; 4] {
    [vec.x as f32, vec.y as f32, vec.z as f32, w]
}

fn triangle_bounds(v0: Vec3, v1: Vec3, v2: Vec3) -> (Vec3, Vec3) {
    let min = Vec3::new(
        v0.x.min(v1.x).min(v2.x),
        v0.y.min(v1.y).min(v2.y),
        v0.z.min(v1.z).min(v2.z),
    );
    let max = Vec3::new(
        v0.x.max(v1.x).max(v2.x),
        v0.y.max(v1.y).max(v2.y),
        v0.z.max(v1.z).max(v2.z),
    );
    (min, max)
}

pub fn material_to_gpu(material: &Material) -> GpuMaterial {
    let material_type = match material.material_type {
        MaterialType::Diffuse => 0.0,
        MaterialType::Metallic => 1.0,
        MaterialType::Dielectric => 2.0,
    };
    GpuMaterial {
        color: vec3_to_array(material.color, 1.0),
        params: [
            material.roughness as f32,
            material.metallic as f32,
            material_type,
            -1.0,
        ],
        emissive: vec3_to_array(material.emissive, 0.0),
        transmission: [
            dielectric_probability(material) as f32,
            material.ior as f32,
            if material.thin_walled { 1.0 } else { 0.0 },
            0.0,
        ],
        clearcoat: [
            material.clearcoat as f32,
            material.clearcoat_roughness as f32,
            0.0,
            0.0,
        ],
    }
}

/// Probability that a hit takes the glass (refraction) lobe. The metallic part never
/// transmits, so glTF's transmission applies to the remaining `1 - metallic` (the shader
/// then picks the metal lobe with probability `metallic` among the rest, which slightly
/// over-weights metal for materials that are both; those are rare).
fn dielectric_probability(material: &Material) -> f64 {
    match material.material_type {
        MaterialType::Dielectric => {
            material.transmission * (1.0 - material.metallic.clamp(0.0, 1.0))
        }
        _ => 0.0,
    }
}

/// Everything the shader needs to trace the scene's geometry: one primitive list, the
/// acceleration structure over all of it, and the materials the primitives point into.
pub struct GpuGeometry {
    /// Which acceleration structure `accel` holds (selects the shader variant).
    pub accel_kind: AccelKind,
    /// Triangles and spheres (`accel.primitives`, in the order the structure wants) and the
    /// structure's node data.
    pub accel: AccelData,
    pub materials: Vec<GpuMaterial>,
    /// Base color textures; a material's `params[3]` is an index into this list.
    pub textures: Vec<Arc<TextureImage>>,
}

fn mesh_primitives(mesh: &Mesh, material: u32, out: &mut Vec<BuildPrimitive>) {
    for face in mesh.faces.chunks_exact(3) {
        let (i0, i1, i2) = (face[0], face[1], face[2]);
        let (v0, v1, v2) = (mesh.vertices[i0], mesh.vertices[i1], mesh.vertices[i2]);

        let face_normal = (v1 - v0).cross(&(v2 - v0)).normalize();
        let n0 = mesh.normals.get(i0).copied().unwrap_or(face_normal);
        let n1 = mesh.normals.get(i1).copied().unwrap_or(face_normal);
        let n2 = mesh.normals.get(i2).copied().unwrap_or(face_normal);

        let uv = |i: usize| {
            mesh.texture_coords
                .get(i)
                .map_or((0.0, 0.0), |&(u, v)| (u as f32, v as f32))
        };
        let (uv0, uv1, uv2) = (uv(i0), uv(i1), uv(i2));

        let primitive = GpuPrimitive {
            p0: [v0.x as f32, v0.y as f32, v0.z as f32],
            kind: PRIMITIVE_TRIANGLE,
            p1: [v1.x as f32, v1.y as f32, v1.z as f32],
            material,
            p2: [v2.x as f32, v2.y as f32, v2.z as f32],
            _padding: 0,
            n0: vec3_to_array(n0.normalize(), 0.0),
            n1: vec3_to_array(n1.normalize(), 0.0),
            n2: vec3_to_array(n2.normalize(), 0.0),
            uv01: [uv0.0, uv0.1, uv1.0, uv1.1],
            uv2: [uv2.0, uv2.1, 0.0, 0.0],
        };
        let (bounds_min, bounds_max) = triangle_bounds(v0, v1, v2);
        out.push(BuildPrimitive::new(primitive, bounds_min, bounds_max));
    }
}

fn sphere_primitive(sphere: &Sphere, material: u32) -> BuildPrimitive {
    let c = sphere.center;
    let r = sphere.radius;
    let primitive = GpuPrimitive {
        p0: [c.x as f32, c.y as f32, c.z as f32],
        kind: PRIMITIVE_SPHERE,
        p1: [r as f32, 0.0, 0.0],
        material,
        ..GpuPrimitive::zeroed()
    };
    BuildPrimitive::new(
        primitive,
        Vec3::new(c.x - r, c.y - r, c.z - r),
        Vec3::new(c.x + r, c.y + r, c.z + r),
    )
}

/// The primitives an acceleration structure is built over: every mesh triangle, then every
/// sphere. Mesh `i` gets material index `i`, sphere `j` gets `meshes.len() + j`, matching the
/// material table of [`build_geometry`].
pub fn build_primitives(meshes: &[Mesh], spheres: &[Sphere]) -> Vec<BuildPrimitive> {
    let mut primitives = Vec::new();
    for (material, mesh) in meshes.iter().enumerate() {
        mesh_primitives(mesh, material as u32, &mut primitives);
    }
    for (j, sphere) in spheres.iter().enumerate() {
        primitives.push(sphere_primitive(sphere, (meshes.len() + j) as u32));
    }
    primitives
}

/// Packs every mesh and sphere into one primitive list with a single acceleration structure
/// of kind `accel_kind` over all of it. Each mesh and sphere gets one entry in the material
/// table.
pub fn build_geometry(meshes: &[Mesh], spheres: &[Sphere], accel_kind: AccelKind) -> GpuGeometry {
    let mut materials = Vec::with_capacity(meshes.len() + spheres.len());
    let mut textures: Vec<Arc<TextureImage>> = Vec::new();

    for mesh in meshes {
        let mut gpu_material = material_to_gpu(&mesh.material);
        if let Some(texture) = &mesh.base_color_texture {
            let layer = match textures.iter().position(|t| Arc::ptr_eq(t, texture)) {
                Some(layer) => layer,
                None => {
                    textures.push(texture.clone());
                    textures.len() - 1
                }
            };
            gpu_material.params[3] = layer as f32;
        }
        materials.push(gpu_material);
    }
    for sphere in spheres {
        materials.push(material_to_gpu(&sphere.material));
    }
    let primitives = build_primitives(meshes, spheres);

    // Builders never see an empty scene; the traversals handle a primitive count of 0.
    let accel = if primitives.is_empty() {
        AccelData::default()
    } else {
        accel_kind.build(&primitives)
    };

    GpuGeometry {
        accel_kind,
        accel,
        materials,
        textures,
    }
}

pub fn camera_frame(camera: &Camera) -> (Vec3, Vec3, Vec3) {
    let aspect_ratio = camera.width / camera.height;
    let theta = camera.fov.to_radians();
    let half_height = (theta / 2.0).tan();
    let half_width = aspect_ratio * half_height;

    // `look_direction` is the backward vector, so `w` points forward (into the image).
    // `u` must point to the viewer's right (image x grows rightward) and `v` up.
    let w = (-camera.look_direction).normalize();
    let u = w.cross(&camera.up).normalize();
    let v = u.cross(&w);

    let lower_left_corner = camera.position - u * half_width - v * half_height + w;
    let horizontal = u * (2.0 * half_width);
    let vertical = v * (2.0 * half_height);

    (lower_left_corner, horizontal, vertical)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::bvh::GpuBvhNode;

    fn quad(offset: Vec3, material: Material) -> Mesh {
        let vertices = vec![
            offset,
            offset + Vec3::new(1.0, 0.0, 0.0),
            offset + Vec3::new(1.0, 1.0, 0.0),
            offset + Vec3::new(0.0, 1.0, 0.0),
        ];
        Mesh::new(
            vertices,
            vec![0, 1, 2, 0, 2, 3],
            Vec::new(),
            Vec::new(),
            material,
        )
    }

    /// Triangles of every mesh plus every sphere, with one material entry each.
    #[test]
    fn geometry_combines_meshes_and_spheres() {
        let red = Material::new(Vec3::new(1.0, 0.0, 0.0), 0.5);
        let green = Material::new_metallic(Vec3::new(0.0, 1.0, 0.0), 0.1);
        let meshes = [
            quad(Vec3::new(0.0, 0.0, 0.0), red),
            quad(Vec3::new(10.0, 0.0, 0.0), green),
        ];
        let glass = Material::new_dielectric(Vec3::new(1.0, 1.0, 1.0), 0.0);
        let spheres = [Sphere::new(Vec3::new(0.0, 5.0, 0.0), 2.0, glass)];

        let geometry = build_geometry(&meshes, &spheres, AccelKind::Bvh);

        assert_eq!(geometry.accel.primitives.len(), 5);
        assert_eq!(geometry.materials.len(), 3);
        assert_eq!(geometry.materials[0], material_to_gpu(&red));
        assert_eq!(geometry.materials[1].params[2], 1.0, "metallic tag");
        assert_eq!(geometry.materials[2].params[2], 2.0, "dielectric tag");

        let count = |kind, material| {
            geometry
                .accel
                .primitives
                .iter()
                .filter(|p| p.kind == kind && p.material == material)
                .count()
        };
        assert_eq!(count(PRIMITIVE_TRIANGLE, 0), 2);
        assert_eq!(count(PRIMITIVE_TRIANGLE, 1), 2);
        assert_eq!(count(PRIMITIVE_SPHERE, 2), 1);

        let sphere = geometry
            .accel
            .primitives
            .iter()
            .find(|p| p.kind == PRIMITIVE_SPHERE)
            .unwrap();
        assert_eq!(sphere.p0, [0.0, 5.0, 0.0]);
        assert_eq!(sphere.p1[0], 2.0);
    }

    /// The root bounds enclose everything, and the leaves partition the primitives.
    #[test]
    fn bvh_is_global_and_covers_every_primitive() {
        let material = Material::new(Vec3::new(1.0, 1.0, 1.0), 0.5);
        let meshes: Vec<Mesh> = (0..6)
            .map(|i| quad(Vec3::new(i as f64 * 3.0, 0.0, 0.0), material))
            .collect();
        let spheres: Vec<Sphere> = (0..4)
            .map(|i| Sphere::new(Vec3::new(i as f64 * 3.0, 4.0, 0.0), 1.0, material))
            .collect();

        let geometry = build_geometry(&meshes, &spheres, AccelKind::Bvh);
        assert_eq!(geometry.accel.primitives.len(), 12 + 4);

        let nodes: Vec<GpuBvhNode> = bytemuck::pod_collect_to_vec(&geometry.accel.data);
        assert_eq!(geometry.accel.info[0] as usize, nodes.len());
        let mut covered = vec![0; geometry.accel.primitives.len()];
        for node in nodes.iter().filter(|n| n.prim_count > 0) {
            for i in node.left_first..node.left_first + node.prim_count {
                covered[i as usize] += 1;
            }
        }
        assert!(
            covered.iter().all(|&c| c == 1),
            "each primitive in one leaf"
        );

        let root = &nodes[0];
        for p in &geometry.accel.primitives {
            let (lo, hi) = match p.kind {
                PRIMITIVE_SPHERE => {
                    let r = p.p1[0];
                    (
                        [p.p0[0] - r, p.p0[1] - r, p.p0[2] - r],
                        [p.p0[0] + r, p.p0[1] + r, p.p0[2] + r],
                    )
                }
                _ => {
                    let axis = |a: usize| {
                        let v = [p.p0[a], p.p1[a], p.p2[a]];
                        (
                            v.iter().cloned().fold(f32::INFINITY, f32::min),
                            v.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
                        )
                    };
                    (
                        [axis(0).0, axis(1).0, axis(2).0],
                        [axis(0).1, axis(1).1, axis(2).1],
                    )
                }
            };
            for a in 0..3 {
                assert!(root.bounds_min[a] <= lo[a] && root.bounds_max[a] >= hi[a]);
            }
        }
    }

    #[test]
    fn empty_scene_has_no_accel_data() {
        for kind in AccelKind::ALL {
            let geometry = build_geometry(&[], &[], kind);
            assert!(geometry.accel.primitives.is_empty() && geometry.accel.data.is_empty());
        }
    }

    /// Every acceleration structure must hand back each primitive exactly once (in any order).
    #[test]
    fn every_accel_keeps_every_primitive() {
        let material = Material::new(Vec3::new(1.0, 1.0, 1.0), 0.5);
        let meshes: Vec<Mesh> = (0..5)
            .map(|i| quad(Vec3::new(i as f64 * 2.0, 0.0, 0.0), material))
            .collect();
        let spheres: Vec<Sphere> = (0..3)
            .map(|i| Sphere::new(Vec3::new(i as f64 * 2.0, 4.0, 0.0), 1.0, material))
            .collect();
        let key = |p: &GpuPrimitive| bytemuck::bytes_of(p).to_vec();
        let mut expected: Vec<_> = build_geometry(&meshes, &spheres, AccelKind::Linear)
            .accel
            .primitives
            .iter()
            .map(key)
            .collect();
        expected.sort();
        for kind in AccelKind::ALL {
            let geometry = build_geometry(&meshes, &spheres, kind);
            let mut got: Vec<_> = geometry.accel.primitives.iter().map(key).collect();
            got.sort();
            assert_eq!(got, expected, "{kind:?}");
        }
    }
}
