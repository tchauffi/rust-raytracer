use crate::material::Material;
use crate::vec3::Vec3;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor};
use std::sync::Arc;

/// A decoded 8-bit RGBA image used as a base color texture.
pub struct TextureImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Decoded glTF images by image index (`None` when an image could not be decoded).
type ImageCache = HashMap<usize, Option<Arc<TextureImage>>>;

#[allow(dead_code)]
#[derive(Clone)]
pub struct Mesh {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<usize>,
    pub normals: Vec<Vec3>,
    pub texture_coords: Vec<(f64, f64)>,
    pub material: Material,
    /// Base color texture (multiplied with `material.color`), sampled with `texture_coords`.
    pub base_color_texture: Option<Arc<TextureImage>>,
}

/// Parses a `.glb` or `.gltf`. Files often list material extensions (clearcoat,
/// transmission, ...) as *required*, and the `gltf` crate rejects any it doesn't know. The
/// renderer only reads the base PBR values anyway, so drop that list and validate the rest.
fn parse_gltf(data: &[u8]) -> Result<gltf::Gltf, gltf::Error> {
    let gltf::Gltf { document, blob } = gltf::Gltf::from_slice_without_validation(data)?;
    let mut json = document.into_json();
    json.extensions_required.clear();
    Ok(gltf::Gltf {
        document: gltf::Document::from_json(json)?,
        blob,
    })
}

/// Decodes an image stored in one of the glTF's buffers (cached per image). Images that are
/// separate image files or fail to decode yield `None`, so the mesh falls back to its base
/// color.
fn load_gltf_image<'s>(
    image: &gltf::Image,
    buffer_data: &impl for<'b> Fn(gltf::Buffer<'b>) -> Option<&'s [u8]>,
    cache: &mut ImageCache,
) -> Option<Arc<TextureImage>> {
    cache
        .entry(image.index())
        .or_insert_with(|| {
            let gltf::image::Source::View { view, .. } = image.source() else {
                return None;
            };
            let bytes =
                buffer_data(view.buffer())?.get(view.offset()..view.offset() + view.length())?;
            let decoded = image::load_from_memory(bytes).ok()?.to_rgba8();
            Some(Arc::new(TextureImage {
                width: decoded.width(),
                height: decoded.height(),
                rgba: decoded.into_raw(),
            }))
        })
        .clone()
}

impl Mesh {
    pub fn new(
        vertices: Vec<Vec3>,
        faces: Vec<usize>,
        normals: Vec<Vec3>,
        texture_coords: Vec<(f64, f64)>,
        material: Material,
    ) -> Self {
        Mesh {
            vertices,
            faces,
            normals,
            texture_coords,
            material,
            base_color_texture: None,
        }
    }
    fn from_obj_reader<R: BufRead>(
        reader: R,
        material: Material,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        let mut normals = Vec::new();
        let mut texture_coords = Vec::new();

        for line in reader.lines() {
            let line = line?;
            let line = line.trim();

            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.is_empty() {
                continue;
            }

            match parts[0] {
                "v" => {
                    if parts.len() >= 4 {
                        let x = parts[1].parse::<f64>()?;
                        let y = parts[2].parse::<f64>()?;
                        let z = parts[3].parse::<f64>()?;
                        vertices.push(Vec3::new(x, y, z));
                    }
                }
                "f" => {
                    for part in parts.iter().skip(1) {
                        let vertex_index = part.split('/').next().unwrap().parse::<usize>()? - 1;
                        faces.push(vertex_index);
                    }
                }
                "vn" => {
                    if parts.len() >= 4 {
                        let x = parts[1].parse::<f64>()?;
                        let y = parts[2].parse::<f64>()?;
                        let z = parts[3].parse::<f64>()?;
                        normals.push(Vec3::new(x, y, z));
                    }
                }
                "vt" => {
                    if parts.len() >= 3 {
                        let u = parts[1].parse::<f64>()?;
                        let v = parts[2].parse::<f64>()?;
                        texture_coords.push((u, v));
                    }
                }
                _ => {}
            }
        }

        let mut mesh = Mesh::new(vertices, faces, normals, texture_coords, material);
        if mesh.normals.is_empty() {
            mesh.compute_normals();
        }
        eprintln!("Computed normals for mesh: {} normals", mesh.normals.len());
        Ok(mesh)
    }

    pub fn from_obj_file(
        file_path: &str,
        material: Material,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(file_path)?;
        let reader = BufReader::new(file);
        Self::from_obj_reader(reader, material)
    }

    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn from_obj_str(
        data: &str,
        material: Material,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let cursor = Cursor::new(data.as_bytes());
        let reader = BufReader::new(cursor);
        Self::from_obj_reader(reader, material)
    }

    /// Loads every triangle mesh from a glTF file: a `.glb`, or a `.gltf` whose buffers are
    /// separate files (e.g. `scene.bin`) next to it. See [`Self::from_glb_bytes`].
    pub fn from_glb_file(file_path: &str) -> Result<Vec<Self>, Box<dyn std::error::Error>> {
        Ok(Self::scene_from_gltf_file(file_path)?.meshes)
    }

    /// Like [`Self::from_glb_file`], plus the scene's camera, if it has one.
    pub fn scene_from_gltf_file(file_path: &str) -> Result<GltfScene, Box<dyn std::error::Error>> {
        let path = std::path::Path::new(file_path);
        let gltf = parse_gltf(&std::fs::read(path)?)?;
        let dir = path.parent().unwrap_or(std::path::Path::new(""));
        let mut external = Vec::new();
        for buffer in gltf.buffers() {
            external.push(match buffer.source() {
                gltf::buffer::Source::Uri(uri) if !uri.starts_with("data:") => {
                    let buffer_path = dir.join(uri);
                    let bytes = std::fs::read(&buffer_path)
                        .map_err(|err| format!("{}: {err}", buffer_path.display()))?;
                    Some(bytes)
                }
                _ => None,
            });
        }
        Self::from_gltf(&gltf, &external)
    }

    /// Loads every triangle mesh from the bytes of a binary glTF (`.glb`).
    ///
    /// Each glTF primitive becomes one `Mesh`, with its node transforms already applied, so
    /// the result can be handed straight to the renderer. The material comes from the
    /// primitive's PBR base color, roughness and metallic factors (textures, animations,
    /// skinning and morph targets are ignored). Only the geometry embedded in the GLB is
    /// read; for external `.bin` files use [`Self::from_glb_file`].
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn from_glb_bytes(data: &[u8]) -> Result<Vec<Self>, Box<dyn std::error::Error>> {
        Ok(Self::scene_from_glb_bytes(data)?.meshes)
    }

    /// Like [`Self::from_glb_bytes`], plus the scene's camera, if it has one.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn scene_from_glb_bytes(data: &[u8]) -> Result<GltfScene, Box<dyn std::error::Error>> {
        Self::from_gltf(&parse_gltf(data)?, &[])
    }

    /// `external[i]` holds the contents of buffer `i` if it is a separate file.
    fn from_gltf(
        gltf: &gltf::Gltf,
        external: &[Option<Vec<u8>>],
    ) -> Result<GltfScene, Box<dyn std::error::Error>> {
        let blob = gltf.blob.as_deref();
        let buffer_data = |buffer: gltf::Buffer| match buffer.source() {
            gltf::buffer::Source::Bin => blob,
            gltf::buffer::Source::Uri(_) => external.get(buffer.index())?.as_deref(),
        };

        let scene = gltf
            .default_scene()
            .or_else(|| gltf.scenes().next())
            .ok_or("glb contains no scene")?;

        let mut meshes = Vec::new();
        // (node index, camera): the camera node that comes first in the file wins.
        let mut camera: Option<(usize, GltfCamera)> = None;
        let mut images = ImageCache::new();
        let mut stack: Vec<(gltf::Node, Mat4)> =
            scene.nodes().map(|node| (node, IDENTITY)).collect();
        while let Some((node, parent)) = stack.pop() {
            let world = mat4_mul(&parent, &node.transform().matrix());
            for child in node.children() {
                stack.push((child, world));
            }
            if let Some(gltf_camera) = node.camera()
                && camera
                    .as_ref()
                    .is_none_or(|(index, _)| node.index() < *index)
            {
                camera = Some((node.index(), GltfCamera::from_node(&gltf_camera, &world)));
            }
            if let Some(mesh) = node.mesh() {
                for primitive in mesh.primitives() {
                    if let Some(loaded) =
                        Self::from_gltf_primitive(&primitive, &world, buffer_data, &mut images)?
                    {
                        meshes.push(loaded);
                    }
                }
            }
        }
        Ok(GltfScene {
            meshes,
            camera: camera.map(|(_, camera)| camera),
        })
    }

    /// `None` for primitives that are not triangle lists or have no positions.
    fn from_gltf_primitive<'s>(
        primitive: &gltf::Primitive,
        world: &Mat4,
        buffer_data: impl Clone + for<'b> Fn(gltf::Buffer<'b>) -> Option<&'s [u8]>,
        images: &mut ImageCache,
    ) -> Result<Option<Self>, Box<dyn std::error::Error>> {
        if primitive.mode() != gltf::mesh::Mode::Triangles {
            return Ok(None);
        }
        let reader = primitive.reader(buffer_data.clone());
        let Some(positions) = reader.read_positions() else {
            if primitive.get(&gltf::Semantic::Positions).is_some() {
                return Err("glb geometry is not embedded in the file".into());
            }
            return Ok(None);
        };

        let normal_matrix = normal_matrix(world);
        let vertices: Vec<Vec3> = positions
            .map(|[x, y, z]| transform_point(world, Vec3::new(x as f64, y as f64, z as f64)))
            .collect();
        let normals: Vec<Vec3> = match reader.read_normals() {
            Some(normals) => normals
                .map(|[x, y, z]| {
                    let n =
                        transform_vector(&normal_matrix, Vec3::new(x as f64, y as f64, z as f64));
                    n.normalize()
                })
                .collect(),
            None => Vec::new(),
        };
        let mut faces: Vec<usize> = match reader.read_indices() {
            Some(indices) => indices.into_u32().map(|i| i as usize).collect(),
            None => (0..vertices.len()).collect(),
        };
        faces.truncate(faces.len() / 3 * 3);
        if faces.iter().any(|&i| i >= vertices.len()) {
            return Err("glb index out of range".into());
        }
        // A mirroring transform flips the winding; swap two vertices to restore it.
        if mat3_determinant(world) < 0.0 {
            for tri in faces.chunks_exact_mut(3) {
                tri.swap(1, 2);
            }
        }
        let pbr = primitive.material().pbr_metallic_roughness();
        let base_color_info = pbr.base_color_texture();
        let uv_set = base_color_info.as_ref().map_or(0, |info| info.tex_coord());
        let texture_coords = match reader.read_tex_coords(uv_set) {
            Some(uvs) => uvs.into_f32().map(|[u, v]| (u as f64, v as f64)).collect(),
            None => Vec::new(),
        };

        let [r, g, b, _] = pbr.base_color_factor();
        let material = Material::new_mixed(
            Vec3::new(r as f64, g as f64, b as f64),
            pbr.roughness_factor() as f64,
            pbr.metallic_factor() as f64,
        );
        // Glass: KHR_materials_transmission (+ _ior). Without KHR_materials_volume (or with
        // zero thickness) the glTF spec treats the surface as thin-walled.
        let gltf_material = primitive.material();
        let transmission = gltf_material
            .transmission()
            .map_or(0.0, |t| t.transmission_factor() as f64);
        let material = if transmission > 0.0 {
            let ior = gltf_material
                .ior()
                .unwrap_or(crate::material::DEFAULT_IOR as f32) as f64;
            let thin_walled = gltf_material
                .volume()
                .is_none_or(|volume| volume.thickness_factor() <= 0.0);
            material.with_transmission(transmission, ior, thin_walled)
        } else {
            material
        };

        let strength = gltf_material.emissive_strength().unwrap_or(1.0);
        let [er, eg, eb] = gltf_material.emissive_factor();
        let material = material.with_emissive(Vec3::new(
            (er * strength) as f64,
            (eg * strength) as f64,
            (eb * strength) as f64,
        ));

        let coat = gltf_material.extension_value("KHR_materials_clearcoat");
        let coat_factor = |key: &str| coat.and_then(|c| c.get(key)).and_then(|v| v.as_f64());
        let material = material.with_clearcoat(
            coat_factor("clearcoatFactor").unwrap_or(0.0),
            coat_factor("clearcoatRoughnessFactor").unwrap_or(0.0),
        );

        let mut mesh = Mesh::new(vertices, faces, normals, texture_coords, material);
        if !mesh.texture_coords.is_empty() {
            mesh.base_color_texture = base_color_info
                .and_then(|info| load_gltf_image(&info.texture().source(), &buffer_data, images));
        }
        if mesh.normals.is_empty() {
            mesh.compute_normals();
        }
        Ok(Some(mesh))
    }

    /// Transform the mesh by scaling and translating
    pub fn transform(&mut self, scale: f64, translation: Vec3) {
        for vertex in &mut self.vertices {
            *vertex = (*vertex * scale) + translation;
        }
        // Recompute bounding box after transformation
    }

    /// Rotate the mesh around the Y axis (vertical)
    /// angle is in degrees
    pub fn rotate_y(&mut self, angle_degrees: f64) {
        let angle_radians = angle_degrees.to_radians();
        let cos_theta = angle_radians.cos();
        let sin_theta = angle_radians.sin();

        // Rotate vertices
        for vertex in &mut self.vertices {
            let x = vertex.x;
            let z = vertex.z;

            // Rotation matrix around Y axis:
            // [cos  0  sin]   [x]
            // [0    1  0  ] * [y]
            // [-sin 0  cos]   [z]
            vertex.x = cos_theta * x + sin_theta * z;
            vertex.z = -sin_theta * x + cos_theta * z;
            // y stays the same
        }

        // Rotate normals as well!
        for normal in &mut self.normals {
            let x = normal.x;
            let z = normal.z;

            normal.x = cos_theta * x + sin_theta * z;
            normal.z = -sin_theta * x + cos_theta * z;
            // y stays the same
        }

        // Recompute bounding box after rotation
    }
    pub fn compute_normals(&mut self) {
        self.normals.clear();
        self.normals
            .resize(self.vertices.len(), Vec3::new(0.0, 0.0, 0.0));
        let mut counts = vec![0; self.vertices.len()];

        for i in (0..self.faces.len()).step_by(3) {
            if i + 2 >= self.faces.len() {
                break;
            }

            let v0 = self.vertices[self.faces[i]];
            let v1 = self.vertices[self.faces[i + 1]];
            let v2 = self.vertices[self.faces[i + 2]];

            let edge1 = v1 - v0;
            let edge2 = v2 - v0;
            let face_normal = edge1.cross(&edge2).normalize();

            for j in 0..3 {
                let vertex_index = self.faces[i + j];
                self.normals[vertex_index] = self.normals[vertex_index] + face_normal;
                counts[vertex_index] += 1;
            }
        }

        for (i, _) in counts.iter().enumerate().take(self.normals.len()) {
            if counts[i] > 0 {
                self.normals[i] = (self.normals[i] / counts[i] as f64).normalize();
            }
        }
    }
}

/// The meshes and camera of a glTF scene.
pub struct GltfScene {
    pub meshes: Vec<Mesh>,
    /// The scene's camera; if it has several, the one whose node comes first in the file.
    pub camera: Option<GltfCamera>,
}

/// A camera from a glTF scene, in world space (node transforms applied).
#[derive(Clone, Copy, Debug)]
pub struct GltfCamera {
    pub position: Vec3,
    /// Unit view direction (the node's -Z axis).
    pub forward: Vec3,
    /// Unit up vector (the node's +Y axis).
    pub up: Vec3,
    /// Vertical field of view in degrees; `None` for orthographic cameras.
    pub yfov_degrees: Option<f64>,
}

impl GltfCamera {
    fn from_node(camera: &gltf::Camera, world: &Mat4) -> Self {
        GltfCamera {
            position: transform_point(world, Vec3::new(0.0, 0.0, 0.0)),
            forward: transform_vector(world, Vec3::new(0.0, 0.0, -1.0)).normalize(),
            up: transform_vector(world, Vec3::new(0.0, 1.0, 0.0)).normalize(),
            yfov_degrees: match camera.projection() {
                gltf::camera::Projection::Perspective(p) => Some((p.yfov() as f64).to_degrees()),
                gltf::camera::Projection::Orthographic(_) => None,
            },
        }
    }
}

/// Column-major 4x4 matrix, as glTF stores node transforms.
type Mat4 = [[f32; 4]; 4];

const IDENTITY: Mat4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// `a * b` (apply `b` first).
fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = (0..4).map(|k| a[k][row] * b[col][k]).sum();
        }
    }
    out
}

fn transform_point(m: &Mat4, p: Vec3) -> Vec3 {
    let f = |row: usize| {
        m[0][row] as f64 * p.x + m[1][row] as f64 * p.y + m[2][row] as f64 * p.z + m[3][row] as f64
    };
    Vec3::new(f(0), f(1), f(2))
}

/// Applies the upper 3x3 of `m` (no translation).
fn transform_vector(m: &Mat4, v: Vec3) -> Vec3 {
    let f = |row: usize| m[0][row] as f64 * v.x + m[1][row] as f64 * v.y + m[2][row] as f64 * v.z;
    Vec3::new(f(0), f(1), f(2))
}

fn mat3_determinant(m: &Mat4) -> f64 {
    let c = |col: usize, row: usize| m[col][row] as f64;
    c(0, 0) * (c(1, 1) * c(2, 2) - c(2, 1) * c(1, 2))
        - c(1, 0) * (c(0, 1) * c(2, 2) - c(2, 1) * c(0, 2))
        + c(2, 0) * (c(0, 1) * c(1, 2) - c(1, 1) * c(0, 2))
}

/// The matrix that transforms normals: the inverse transpose of the upper 3x3, which is
/// proportional to its cofactor matrix (callers renormalize, so the scale doesn't matter).
fn normal_matrix(m: &Mat4) -> Mat4 {
    let c = |col: usize, row: usize| m[col][row];
    let cof = |col: usize, row: usize| {
        let (c1, c2) = ((col + 1) % 3, (col + 2) % 3);
        let (r1, r2) = ((row + 1) % 3, (row + 2) % 3);
        c(c1, r1) * c(c2, r2) - c(c1, r2) * c(c2, r1)
    };
    let mut out = IDENTITY;
    for col in 0..3 {
        for row in 0..3 {
            out[col][row] = cof(col, row);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;
    #[test]
    fn test_mesh_from_obj_file() {
        let obj_data = "# Test OBJ file
                                        v 0.0 0.0 0.0
                                        v 1.0 0.0 0.0
                                        v 0.0 1.0 0.0
                                        f 1 2 3
                                        ";
        let mut temp_file = NamedTempFile::new().unwrap();
        write!(temp_file, "{}", obj_data).unwrap();

        let material = Material::new(Vec3::new(1.0, 0.0, 0.0), 0.5);
        let mesh = Mesh::from_obj_file(temp_file.path().to_str().unwrap(), material).unwrap();
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.faces.len(), 3);
        assert_eq!(mesh.vertices[0], Vec3::new(0.0, 0.0, 0.0));
        assert_eq!(mesh.faces[0], 0);
    }

    /// A GLB with one triangle in a node translated by (0, 0, 5) and scaled by 2.
    fn triangle_glb() -> Vec<u8> {
        let mut bin = Vec::new();
        for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],
            "nodes":[{{"mesh":0,"translation":[0,0,5],"scale":[2,2,2]}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"material":0}}]}}],
            "materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[1,0.5,0.25,1],
            "metallicFactor":1.0,"roughnessFactor":0.2}}}}],
            "accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
            "min":[0,0,0],"max":[1,1,0]}}],
            "bufferViews":[{{"buffer":0,"byteLength":{len}}}],
            "buffers":[{{"byteLength":{len}}}]}}"#,
            len = bin.len()
        );
        let mut json = json.into_bytes();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn mesh_from_glb_bytes() {
        let meshes = Mesh::from_glb_bytes(&triangle_glb()).unwrap();
        assert_eq!(meshes.len(), 1);
        let mesh = &meshes[0];

        // The node transform is baked into the vertices.
        assert_eq!(mesh.faces, vec![0, 1, 2]);
        assert_eq!(mesh.vertices[0], Vec3::new(0.0, 0.0, 5.0));
        assert_eq!(mesh.vertices[1], Vec3::new(2.0, 0.0, 5.0));
        assert_eq!(mesh.vertices[2], Vec3::new(0.0, 2.0, 5.0));
        // No normals in the file: they are computed (the triangle faces +Z).
        assert_eq!(mesh.normals.len(), 3);
        assert!((mesh.normals[0].z - 1.0).abs() < 1e-9);
        // The PBR factors become the material.
        assert_eq!(mesh.material.color, Vec3::new(1.0, 0.5, 0.25));
        assert!((mesh.material.roughness - 0.2).abs() < 1e-6);
        assert_eq!(
            mesh.material.material_type,
            crate::material::MaterialType::Metallic
        );
    }

    #[test]
    fn glb_rejects_garbage() {
        assert!(Mesh::from_glb_bytes(b"not a glb").is_err());
    }
}
