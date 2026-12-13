//! GPU setup shared by the offline (`gpu_raytracer`) and live (`live_raytracer`)
//! binaries, so that a new shader binding or scene change is made in one place.
//!
//! The compute bind group layout in [`create_compute_bind_group_layout`] must
//! match the `@group(0)` declarations in `shaders/raytracer.wgsl`.

use std::borrow::Cow;

use anyhow::{Result, anyhow};
use wgpu::util::DeviceExt;

use crate::accel::{AccelKind, COMMON_WGSL};
use crate::camera::Camera;
use crate::gpu_scene::{
    GpuGeometry, PixelMetrics, SceneUniform, build_geometry, camera_frame, vec3_to_array,
};
use crate::heatmap::{HeatmapMetric, HeatmapPass};
use crate::material::Material;
use crate::mesh::{GltfCamera, GltfScene, Mesh};
use crate::sphere::Sphere;
use crate::texture::Texture;
use crate::vec3::Vec3;

/// Source of the path tracing compute shader, with the traversal of acceleration structure
/// `accel` compiled in.
pub fn raytracer_shader(accel: AccelKind) -> String {
    [
        include_str!("shaders/pixel_metrics.wgsl"),
        COMMON_WGSL,
        accel.wgsl(),
        include_str!("shaders/raytracer.wgsl"),
    ]
    .join("\n")
}

/// Source of the normals-visualisation compute shader (same bind group layout), with the
/// traversal of acceleration structure `accel` compiled in.
pub fn normals_shader(accel: AccelKind) -> String {
    [
        include_str!("shaders/pixel_metrics.wgsl"),
        COMMON_WGSL,
        accel.wgsl(),
        include_str!("shaders/raytracer_normals.wgsl"),
    ]
    .join("\n")
}

// ---------------------------------------------------------------------------
// Scene
// ---------------------------------------------------------------------------

/// The default demo scene: the bunny, a floor sphere, a metal sphere and a glass sphere.
/// Any number of meshes and spheres work; they all end up in one acceleration structure.
pub struct DefaultScene {
    pub camera: Camera,
    /// The bunny as loaded, before rotation and scaling (the live UI re-derives from it).
    /// `None` for scenes loaded from a file ([`Self::from_glb`]), which are not editable.
    pub original_bunny: Option<Mesh>,
    /// Every mesh in the scene, already placed (here: just the bunny, rotated and scaled).
    pub meshes: Vec<Mesh>,
    pub spheres: Vec<Sphere>,
}

impl DefaultScene {
    /// Material to load the bunny with.
    pub fn bunny_material() -> Material {
        Material::new(Vec3::new(1.0, 1.0, 1.0), 0.5)
    }

    /// Builds the scene around an already loaded bunny (see [`Self::bunny_material`]).
    /// Loading is left to the caller because it differs per platform (file vs. embedded).
    pub fn new(width: u32, height: u32, original_bunny: Mesh) -> Self {
        let camera = Camera::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, 1.0, 0.0),
            60.0,
            width as f64,
            height as f64,
        );

        let mut bunny = original_bunny.clone();
        bunny.rotate_y(180.0);
        bunny.transform(10.0, Vec3::new(0.0, -1.0, 4.0));

        let floor = Sphere::new(
            Vec3::new(0.0, -1001.0, 0.0),
            1000.0,
            Material::new(Vec3::new(1.0, 1.0, 1.0), 0.25),
        );
        // Green metallic sphere - shiny like chrome
        let metal = Sphere::new(
            Vec3::new(2.0, 0.0, 5.0),
            1.0,
            Material::new_metallic(Vec3::new(0.8, 1.0, 0.8), 0.1),
        );
        // Clear glass sphere (refractive)
        let glass = Sphere::new(
            Vec3::new(-1.6, 0.0, 5.0),
            1.0,
            Material::new_dielectric(Vec3::new(1.0, 1.0, 1.0), 0.0),
        );

        DefaultScene {
            camera,
            original_bunny: Some(original_bunny),
            meshes: vec![bunny],
            spheres: vec![floor, metal, glass],
        }
    }
}

impl DefaultScene {
    /// A scene made only of the meshes in a `.glb`/`.gltf` file (no bunny, no spheres).
    /// The camera is the file's own camera if it has one (see [`GltfScene::camera`]);
    /// otherwise it is placed on the +Z side looking at the model, as glTF models usually
    /// face +Z.
    ///
    /// The model is recentered on the origin and scaled to a fixed size, so the
    /// renderer's fixed epsilons work regardless of the units the file uses. The file's
    /// camera is moved and scaled along with it.
    pub fn from_glb(width: u32, height: u32, path: &str) -> Result<Self> {
        Self::from_glb_with_camera(width, height, path, None)
    }

    /// Like [`Self::from_glb`], but with `camera` (in the file's own coordinates) replacing
    /// the file's camera when given.
    pub fn from_glb_with_camera(
        width: u32,
        height: u32,
        path: &str,
        camera: Option<GltfCamera>,
    ) -> Result<Self> {
        let GltfScene {
            mut meshes,
            camera: file_camera,
        } = Mesh::scene_from_gltf_file(path)
            .map_err(|err| anyhow!("failed to load glb '{path}': {err}"))?;
        let source = if camera.is_some() { "the given" } else { "the scene's" };
        let file_camera = camera.or(file_camera);

        let (mut min, mut max) = (
            Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        );
        for v in meshes.iter().flat_map(|mesh| &mesh.vertices) {
            min = Vec3::new(min.x.min(v.x), min.y.min(v.y), min.z.min(v.z));
            max = Vec3::new(max.x.max(v.x), max.y.max(v.y), max.z.max(v.z));
        }
        let center = (min + max) * 0.5;
        let radius = (max - min).length() * 0.5;
        if !radius.is_finite() || radius <= 0.0 {
            return Err(anyhow!("glb '{path}' contains no triangle meshes"));
        }

        const FIT_RADIUS: f64 = 2.0;
        let scale = FIT_RADIUS / radius;
        for mesh in &mut meshes {
            mesh.transform(scale, center * -scale);
        }

        const DEFAULT_FOV: f64 = 60.0;
        // `look_direction` is the backward vector (rays go along its negation).
        let camera = match file_camera {
            Some(file_camera) => {
                let position = file_camera.position * scale + center * -scale;
                eprintln!("using {source} camera at {}", file_camera.position);
                Camera::new(
                    position,
                    -file_camera.forward,
                    file_camera.up,
                    file_camera.yfov_degrees.unwrap_or(DEFAULT_FOV),
                    width as f64,
                    height as f64,
                )
            }
            None => {
                // Back up far enough that the bounding sphere fits the vertical field of view.
                let distance = FIT_RADIUS / (DEFAULT_FOV.to_radians() / 2.0).sin() * 1.05;
                Camera::new(
                    Vec3::new(0.0, 0.0, distance),
                    Vec3::new(0.0, 0.0, 1.0),
                    Vec3::new(0.0, 1.0, 0.0),
                    DEFAULT_FOV,
                    width as f64,
                    height as f64,
                )
            }
        };

        Ok(DefaultScene {
            camera,
            original_bunny: None,
            meshes,
            spheres: Vec::new(),
        })
    }
}

/// Per-renderer quality settings; the offline renderer wants quality, the live one speed.
#[derive(Clone, Copy, Debug)]
pub struct RenderSettings {
    pub samples_per_pixel: u32,
    pub max_bounces: u32,
}

/// A scene packed for the GPU: the uniform block plus the storage buffer contents.
/// Storage arrays may be empty here; [`storage_buffer`] pads them because WGSL cannot
/// bind zero-sized buffers. The counts in `uniform` stay accurate.
pub struct GpuSceneData {
    pub uniform: SceneUniform,
    pub geometry: GpuGeometry,
}

impl GpuSceneData {
    pub fn new(
        scene: &DefaultScene,
        width: u32,
        height: u32,
        settings: RenderSettings,
        accel: AccelKind,
    ) -> Self {
        let geometry = build_geometry(&scene.meshes, &scene.spheres, accel);
        let (lower_left_corner, horizontal, vertical) = camera_frame(&scene.camera);

        let directional_dir = Vec3::new(3.0, -3.0, 3.0).normalize();
        let directional_strength = 0.8_f64;
        let directional_color = Vec3::new(1.0, 1.0, 1.0);
        let ambient_color = Vec3::new(0.1, 0.1, 0.1) * 0.2;

        let uniform = SceneUniform {
            resolution: [width, height, geometry.accel.primitives.len() as u32, 0],
            camera_position: vec3_to_array(scene.camera.position, 0.0),
            lower_left_corner: vec3_to_array(lower_left_corner, 0.0),
            horizontal: vec3_to_array(horizontal, 0.0),
            vertical: vec3_to_array(vertical, 0.0),
            light_direction: vec3_to_array(directional_dir, directional_strength as f32),
            light_color: vec3_to_array(directional_color, 0.0),
            ambient_color: vec3_to_array(ambient_color, 1.0), // w: environment_strength
            render_config: [
                settings.samples_per_pixel,
                settings.max_bounces,
                padded_width(width),
                0,
            ],
            accel_info: geometry.accel.info,
            row_range: [0; 4],
        };
        let mut uniform = uniform;
        uniform.set_geometry(&geometry);

        GpuSceneData { uniform, geometry }
    }
}

/// A STORAGE buffer holding `items`. WGSL cannot bind zero-sized buffers, so an empty
/// slice becomes one zeroed element (the counts in the uniform stay accurate).
fn storage_buffer<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    items: &[T],
) -> wgpu::Buffer {
    let zero = [T::zeroed()];
    let items = if items.is_empty() { &zero[..] } else { items };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(items),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// The STORAGE buffer for an acceleration structure's raw node data (binding 4).
///
/// Padded to at least [`MIN_ACCEL_BUFFER_SIZE`] bytes (and to a multiple of 16), because the
/// shader validates the binding against its declared element type: an empty or tiny buffer
/// would be rejected by a structure whose node is, say, 48 bytes.
fn accel_buffer(device: &wgpu::Device, data: &[u8]) -> wgpu::Buffer {
    let size = data.len().max(MIN_ACCEL_BUFFER_SIZE).next_multiple_of(16);
    let mut contents = data.to_vec();
    contents.resize(size, 0);
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("accel-buffer"),
        contents: &contents,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// Smallest size of the binding-4 buffer; larger than any sensible node struct.
pub const MIN_ACCEL_BUFFER_SIZE: usize = 256;

// ---------------------------------------------------------------------------
// Output buffers
// ---------------------------------------------------------------------------

/// Bytes per pixel of the image buffer (`vec4<f32>`).
pub const IMAGE_BYTES_PER_PIXEL: u32 = 16;

/// Bytes per image row, padded to wgpu's copy alignment so the buffer can be
/// copied to or from a texture.
pub fn padded_bytes_per_row(width: u32) -> u32 {
    (width * IMAGE_BYTES_PER_PIXEL).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
}

/// Row stride in pixels. Both the image and metrics buffers are indexed with this
/// (`y * padded_width + x`), matching `render_config.z` in the shader.
pub fn padded_width(width: u32) -> u32 {
    padded_bytes_per_row(width) / IMAGE_BYTES_PER_PIXEL
}

/// The buffers the compute shader writes.
struct OutputBuffers {
    /// `vec4<f32>` radiance per pixel.
    image: wgpu::Buffer,
    /// One [`PixelMetrics`] per pixel.
    pub metrics: wgpu::Buffer,
    pub padded_width: u32,
    pub image_size: u64,
    pub metrics_size: u64,
}

impl OutputBuffers {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let padded_width = padded_width(width);
        let pixels = padded_width as u64 * height as u64;
        let image_size = pixels * IMAGE_BYTES_PER_PIXEL as u64;
        let metrics_size = pixels * std::mem::size_of::<PixelMetrics>() as u64;

        // STORAGE for the shader, COPY_SRC so they can be copied out for readback.
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        OutputBuffers {
            image: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("output-buffer"),
                size: image_size,
                usage,
                mapped_at_creation: false,
            }),
            metrics: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("metrics-buffer"),
                size: metrics_size,
                usage,
                mapped_at_creation: false,
            }),
            padded_width,
            image_size,
            metrics_size,
        }
    }
}

// ---------------------------------------------------------------------------
// Environment map
// ---------------------------------------------------------------------------

/// Loads an EXR environment map from disk as tonemapped 8-bit RGB, downsampled so
/// neither side exceeds `max_dim` (if given). Returns `(width, height, rgb)`.
/// Not usable on wasm32 (no filesystem); fetch the bytes and use
/// `Texture::from_exr_bytes` there.
pub fn load_environment_rgb(path: &str, max_dim: Option<u32>) -> Result<(u32, u32, Vec<u8>)> {
    let mut texture = Texture::from_exr(path)
        .map_err(|err| anyhow!("failed to load environment map '{path}': {err}"))?;
    if let Some(max_dim) = max_dim {
        texture.downsample_to_max_dim(max_dim);
    }
    Ok((texture.width, texture.height, texture.data))
}

/// Uploads tonemapped 8-bit RGB data as an `Rgba8Unorm` texture.
fn create_environment_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgb_data: &[u8],
) -> wgpu::Texture {
    let mut rgba_data = Vec::with_capacity(width as usize * height as usize * 4);
    for [r, g, b] in rgb_data.as_chunks::<3>().0 {
        rgba_data.extend_from_slice(&[*r, *g, *b, 255]);
    }

    device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("environment-texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &rgba_data,
    )
}

/// Largest edge of a base color texture layer; every texture is resized to a square layer
/// of this size so they fit in one texture array.
const TEXTURE_LAYER_SIZE: u32 = 1024;

/// Uploads the base color textures as an sRGB texture array (one layer each). With no
/// textures a single white layer is created so the binding is always valid.
fn create_base_color_textures(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    textures: &[std::sync::Arc<crate::mesh::TextureImage>],
) -> wgpu::Texture {
    let size = TEXTURE_LAYER_SIZE;
    let layers = textures.len().max(1) as u32;
    let mut data = Vec::with_capacity((size * size * 4 * layers) as usize);
    for texture in textures {
        let source =
            image::RgbaImage::from_raw(texture.width, texture.height, texture.rgba.clone())
                .expect("texture buffer matches its dimensions");
        let resized =
            image::imageops::resize(&source, size, size, image::imageops::FilterType::Triangle);
        data.extend_from_slice(resized.as_raw());
    }
    if textures.is_empty() {
        data.resize((size * size * 4) as usize, 255);
    }

    device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("base-color-textures"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &data,
    )
}

/// Sampler for base color textures (glTF default wrapping: repeat).
fn create_base_color_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("base-color-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

/// Sampler for the equirectangular environment map (wraps horizontally, clamps vertically).
fn create_environment_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("environment-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

// ---------------------------------------------------------------------------
// Compute bind group and pipeline
// ---------------------------------------------------------------------------

/// Read-write and read-only storage buffers the compute shader binds: primitives,
/// materials, image, acceleration structure and metrics. `Limits::downlevel_defaults()` only allows 4 per stage, so
/// devices created with it need [`with_required_limits`].
pub const COMPUTE_STORAGE_BUFFERS: u32 = 5;

/// Raises `limits` to what the compute bind group layout needs. Device creation still
/// fails on adapters that cannot provide it.
pub fn with_required_limits(limits: wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_storage_buffers_per_shader_stage: limits
            .max_storage_buffers_per_shader_stage
            .max(COMPUTE_STORAGE_BUFFERS),
        ..limits
    }
}

/// Raises the size-related limits in `limits` to what the adapter supports (`adapter`, from
/// `Adapter::limits`), leaving everything else as it was.
///
/// `Limits::downlevel_defaults()` caps textures at 2048 pixels and storage buffer bindings
/// at 128 MiB. A window larger than that (any maximized window on a big or high-DPI
/// display) then fails to configure its surface, and full-screen image buffers can
/// outgrow the binding limit.
pub fn with_adapter_size_limits(limits: wgpu::Limits, adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_texture_dimension_2d: limits
            .max_texture_dimension_2d
            .max(adapter.max_texture_dimension_2d),
        max_storage_buffer_binding_size: limits
            .max_storage_buffer_binding_size
            .max(adapter.max_storage_buffer_binding_size),
        max_buffer_size: limits.max_buffer_size.max(adapter.max_buffer_size),
        ..limits
    }
}

/// Creates the device and queue both renderers use, with the limits the raytracer needs
/// (see [`with_required_limits`] and [`with_adapter_size_limits`]).
pub async fn request_device(
    adapter: &wgpu::Adapter,
    label: &str,
) -> Result<(wgpu::Device, wgpu::Queue)> {
    // On the web, ask for everything the adapter offers; elsewhere start from the portable
    // downlevel limits and raise only what we need.
    #[cfg(target_arch = "wasm32")]
    let required_limits = adapter.limits();
    #[cfg(not(target_arch = "wasm32"))]
    let required_limits = with_required_limits(with_adapter_size_limits(
        wgpu::Limits::downlevel_defaults(),
        &adapter.limits(),
    ));
    adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some(label),
                required_features: wgpu::Features::empty(),
                required_limits,
            },
            None,
        )
        .await
        .map_err(|err| anyhow!("failed to create device: {err}"))
}

/// Everything bound to the raytracing compute shader (`@group(0)`).
struct ComputeBindings<'a> {
    pub uniform: &'a wgpu::Buffer,
    pub primitives: &'a wgpu::Buffer,
    pub materials: &'a wgpu::Buffer,
    pub image: &'a wgpu::Buffer,
    pub accel: &'a wgpu::Buffer,
    pub environment_view: &'a wgpu::TextureView,
    pub environment_sampler: &'a wgpu::Sampler,
    pub metrics: &'a wgpu::Buffer,
    pub texture_view: &'a wgpu::TextureView,
    pub texture_sampler: &'a wgpu::Sampler,
}

/// The single definition of the compute shader's binding layout. Keep in sync
/// with the `@group(0) @binding(n)` declarations in `raytracer.wgsl`.
fn create_compute_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let buffer = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let read_only = wgpu::BufferBindingType::Storage { read_only: true };
    let read_write = wgpu::BufferBindingType::Storage { read_only: false };

    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("raytracer-bind-layout"),
        entries: &[
            buffer(0, wgpu::BufferBindingType::Uniform), // scene uniform
            buffer(1, read_only),                        // primitives (triangles and spheres)
            buffer(2, read_only),                        // materials
            buffer(3, read_write),                       // image output
            buffer(4, read_only),                        // acceleration structure (AccelData::data)
            wgpu::BindGroupLayoutEntry {
                binding: 5, // environment map
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6, // environment sampler
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            buffer(7, read_write), // per-pixel metrics
            wgpu::BindGroupLayoutEntry {
                binding: 8, // base color textures
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 9, // base color sampler
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

fn create_compute_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    bindings: &ComputeBindings,
) -> wgpu::BindGroup {
    fn entry(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource }
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raytracer-bind-group"),
        layout,
        entries: &[
            entry(0, bindings.uniform.as_entire_binding()),
            entry(1, bindings.primitives.as_entire_binding()),
            entry(2, bindings.materials.as_entire_binding()),
            entry(3, bindings.image.as_entire_binding()),
            entry(4, bindings.accel.as_entire_binding()),
            entry(
                5,
                wgpu::BindingResource::TextureView(bindings.environment_view),
            ),
            entry(
                6,
                wgpu::BindingResource::Sampler(bindings.environment_sampler),
            ),
            entry(7, bindings.metrics.as_entire_binding()),
            entry(8, wgpu::BindingResource::TextureView(bindings.texture_view)),
            entry(9, wgpu::BindingResource::Sampler(bindings.texture_sampler)),
        ],
    })
}

/// Creates a compute pipeline from WGSL `source` (an `fn main` entry point) using the
/// layout from [`create_compute_bind_group_layout`].
fn create_compute_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    source: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("raytracer-pipeline-layout"),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: "main",
    })
}

// ---------------------------------------------------------------------------
// Raytracer: everything the compute shader needs, behind one type
// ---------------------------------------------------------------------------

/// Which compute shader [`Raytracer::encode_render`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    /// The path tracer (also writes the per-pixel metrics).
    PathTrace,
    /// Surface normals, a cheap preview (writes no metrics).
    Normals,
}

/// The path tracer on the GPU: scene, output and environment buffers, the bind group and
/// the pipelines. Both binaries drive it through this type and never touch a buffer or the
/// bind group layout directly; a new shader binding is added here and in the shader only.
///
/// Buffers that are replaced (resize, new geometry, new environment map) rebuild the bind
/// group internally.
pub struct Raytracer {
    uniform: wgpu::Buffer,
    primitives: wgpu::Buffer,
    accel: wgpu::Buffer,
    /// The structure in `accel`; `pipeline` and `normals_pipeline` are compiled for it.
    accel_kind: AccelKind,
    materials: wgpu::Buffer,
    output: OutputBuffers,
    heatmap: HeatmapPass,
    environment_texture: wgpu::Texture,
    environment_sampler: wgpu::Sampler,
    base_color_textures: wgpu::Texture,
    base_color_sampler: wgpu::Sampler,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
    normals_pipeline: wgpu::ComputePipeline,
    width: u32,
    height: u32,
}

impl Raytracer {
    /// `environment` is tonemapped 8-bit RGB: `(width, height, rgb)`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &GpuSceneData,
        width: u32,
        height: u32,
        environment: (u32, u32, &[u8]),
    ) -> Self {
        let bind_group_layout = create_compute_bind_group_layout(device);
        let accel_kind = scene.geometry.accel_kind;
        let (pipeline, normals_pipeline) =
            Self::create_pipelines(device, &bind_group_layout, accel_kind);

        let output = OutputBuffers::new(device, width, height);
        let heatmap = HeatmapPass::new(device, &output.metrics, width, height);
        let (env_width, env_height, env_rgb) = environment;
        let environment_texture =
            create_environment_texture(device, queue, env_width, env_height, env_rgb);
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene-uniform"),
            contents: bytemuck::bytes_of(&scene.uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let primitives =
            storage_buffer(device, "primitive-buffer", &scene.geometry.accel.primitives);
        let accel = accel_buffer(device, &scene.geometry.accel.data);
        let materials = storage_buffer(device, "material-buffer", &scene.geometry.materials);
        let environment_sampler = create_environment_sampler(device);
        let base_color_textures =
            create_base_color_textures(device, queue, &scene.geometry.textures);
        let base_color_sampler = create_base_color_sampler(device);
        let bind_group = Self::create_bind_group(
            device,
            &bind_group_layout,
            &uniform,
            &primitives,
            &materials,
            &accel,
            &output,
            &environment_texture,
            &environment_sampler,
            &base_color_textures,
            &base_color_sampler,
        );

        Raytracer {
            uniform,
            primitives,
            accel,
            accel_kind,
            materials,
            output,
            heatmap,
            environment_texture,
            environment_sampler,
            base_color_textures,
            base_color_sampler,
            bind_group_layout,
            bind_group,
            pipeline,
            normals_pipeline,
            width,
            height,
        }
    }

    /// The path tracing and normals pipelines for acceleration structure `accel`.
    fn create_pipelines(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        accel: AccelKind,
    ) -> (wgpu::ComputePipeline, wgpu::ComputePipeline) {
        (
            create_compute_pipeline(
                device,
                layout,
                "raytracer-pipeline",
                &raytracer_shader(accel),
            ),
            create_compute_pipeline(
                device,
                layout,
                "raytracer-normals-pipeline",
                &normals_shader(accel),
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform: &wgpu::Buffer,
        primitives: &wgpu::Buffer,
        materials: &wgpu::Buffer,
        accel: &wgpu::Buffer,
        output: &OutputBuffers,
        environment_texture: &wgpu::Texture,
        environment_sampler: &wgpu::Sampler,
        base_color_textures: &wgpu::Texture,
        base_color_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let environment_view =
            environment_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let texture_view = base_color_textures.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        create_compute_bind_group(
            device,
            layout,
            &ComputeBindings {
                uniform,
                primitives,
                materials,
                image: &output.image,
                accel,
                environment_view: &environment_view,
                environment_sampler,
                metrics: &output.metrics,
                texture_view: &texture_view,
                texture_sampler: base_color_sampler,
            },
        )
    }

    fn rebuild_bind_group(&mut self, device: &wgpu::Device) {
        self.bind_group = Self::create_bind_group(
            device,
            &self.bind_group_layout,
            &self.uniform,
            &self.primitives,
            &self.materials,
            &self.accel,
            &self.output,
            &self.environment_texture,
            &self.environment_sampler,
            &self.base_color_textures,
            &self.base_color_sampler,
        );
    }

    /// The acceleration structure currently in use.
    pub fn accel_kind(&self) -> AccelKind {
        self.accel_kind
    }

    /// Uploads the scene uniform (camera, counts, settings, frame seed).
    pub fn write_uniform(&self, queue: &wgpu::Queue, uniform: &SceneUniform) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
    }

    /// Replaces all geometry (meshes and spheres, the acceleration structure over them, the
    /// materials). Switches shader variant if the acceleration structure kind changed.
    /// Update the uniform too ([`SceneUniform::set_geometry`]).
    pub fn set_geometry(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        geometry: &GpuGeometry,
    ) {
        self.base_color_textures = create_base_color_textures(device, queue, &geometry.textures);
        self.primitives = storage_buffer(device, "primitive-buffer", &geometry.accel.primitives);
        self.accel = accel_buffer(device, &geometry.accel.data);
        if geometry.accel_kind != self.accel_kind {
            self.accel_kind = geometry.accel_kind;
            (self.pipeline, self.normals_pipeline) =
                Self::create_pipelines(device, &self.bind_group_layout, self.accel_kind);
        }
        self.materials = storage_buffer(device, "material-buffer", &geometry.materials);
        self.rebuild_bind_group(device);
    }

    /// Replaces the environment map (tonemapped 8-bit RGB).
    pub fn set_environment(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgb: &[u8],
    ) {
        self.environment_texture = create_environment_texture(device, queue, width, height, rgb);
        self.rebuild_bind_group(device);
    }

    /// Recreates the output buffers for a new image size. The old contents and the heatmap
    /// history are gone; update the resolution and `padded_width` in the uniform.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.output = OutputBuffers::new(device, width, height);
        self.heatmap
            .resize(device, &self.output.metrics, width, height);
        self.width = width;
        self.height = height;
        self.rebuild_bind_group(device);
    }

    /// Traces the whole image into the output buffers as a series of GPU jobs, each its own
    /// submission: a band of rows times a chunk of the samples per pixel, blended into the
    /// image on the GPU. `schedule` sizes the jobs to take about [`TRACE_JOB_TARGET_SECONDS`]
    /// while keeping them wide enough to fill the GPU. One big dispatch would hold the GPU
    /// for its whole duration: the desktop compositor stalls, and on a slow enough scene the
    /// driver's timeout kills the device.
    ///
    /// On native, one job is kept queued behind the running one (the next is submitted
    /// before waiting for the previous), so the GPU never idles between jobs while at most
    /// two short jobs are ever queued ahead of other programs' work.
    ///
    /// The result equals a single dispatch: samples keep their global index, so they draw
    /// the same random numbers. Writes `uniform` per job and restores its sample count and
    /// `row_range` (whole image) at the end. On the web `poll` is a no-op and the browser
    /// schedules GPU work itself, so the jobs keep their initial size.
    pub fn trace_in_bands(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniform: &mut SceneUniform,
        mode: RenderMode,
        schedule: &mut TraceSchedule,
    ) {
        self.trace_in_bands_with_progress(device, queue, uniform, mode, schedule, |_| {});
    }

    /// [`Self::trace_in_bands`], calling `on_progress` whenever a job completes with the
    /// fraction of the work done so far (0 to 1; rows x samples traced over the total). On
    /// the web, where completion can't be awaited, it is called on submission.
    pub fn trace_in_bands_with_progress(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniform: &mut SceneUniform,
        mode: RenderMode,
        schedule: &mut TraceSchedule,
        mut on_progress: impl FnMut(f64),
    ) {
        let (width, height) = (self.width.max(1), self.height.max(1));
        let total_samples = match mode {
            RenderMode::PathTrace => uniform.render_config[0].max(1),
            RenderMode::Normals => 1, // deterministic: one pass is the whole image
        };
        let total_work = height as f64 * total_samples as f64;
        let mut work_done = 0.0;
        #[cfg(not(target_arch = "wasm32"))]
        let mut timer = JobTimer::default();

        let mut first_sample = 0;
        while first_sample < total_samples {
            let samples = schedule.samples_per_job(height, total_samples - first_sample);
            let mut row = 0;
            while row < height {
                let rows = schedule.rows_per_job(samples, width, height).min(height - row);
                uniform.render_config[0] = samples;
                uniform.row_range = [row, rows, first_sample, 0];
                self.write_uniform(queue, uniform);
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("trace-job-encoder"),
                });
                self.encode_render_rows(&mut encoder, mode, rows);
                let index = queue.submit(Some(encoder.finish()));

                #[cfg(not(target_arch = "wasm32"))]
                if let Some(previous) = timer.submitted(index, rows, samples) {
                    work_done += timer.wait(device, previous, schedule);
                    on_progress(work_done / total_work);
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = index;
                    work_done += rows as f64 * samples as f64;
                    on_progress(work_done / total_work);
                }
                row += rows;
            }
            first_sample += samples;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(last) = timer.pending.take() {
            work_done += timer.wait(device, last, schedule);
            on_progress(work_done / total_work);
        }

        uniform.render_config[0] = match mode {
            RenderMode::PathTrace => total_samples,
            RenderMode::Normals => uniform.render_config[0],
        };
        uniform.row_range = [0; 4];
        self.write_uniform(queue, uniform);
    }

    /// Records the render dispatch for the whole image. The uniform's `row_range` must be
    /// `[0, 0, ..]` (every row).
    pub fn encode_render(&self, encoder: &mut wgpu::CommandEncoder, mode: RenderMode) {
        self.encode_render_rows(encoder, mode, self.height);
    }

    /// Records a render dispatch for `rows` image rows, starting at the row in the uniform's
    /// `row_range.x` (with `row_range.y == rows`, or 0 for the whole image). Splitting a
    /// frame into bands submitted one by one keeps each GPU job short: one long dispatch
    /// stalls the desktop and can trip the driver's timeout (device lost).
    pub fn encode_render_rows(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        mode: RenderMode,
        rows: u32,
    ) {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("raytracer-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(match mode {
            RenderMode::PathTrace => &self.pipeline,
            RenderMode::Normals => &self.normals_pipeline,
        });
        cpass.set_bind_group(0, &self.bind_group, &[]);
        cpass.dispatch_workgroups(self.width.div_ceil(8), rows.min(self.height).div_ceil(8), 1);
    }

    /// Records the heatmap passes (after [`Self::encode_render`] of the same encoder). `frames`
    /// is how many frames were already averaged for `metric`; 0 starts over.
    pub fn encode_heatmap(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        metric: HeatmapMetric,
        frames: u32,
    ) {
        self.heatmap
            .encode(queue, encoder, metric, frames, self.width, self.height);
    }

    /// `vec4<f32>` linear radiance per pixel, rows `padded_width()` pixels apart.
    pub fn image(&self) -> &wgpu::Buffer {
        &self.output.image
    }

    /// One [`PixelMetrics`] per pixel, same row stride as the image.
    pub fn metrics(&self) -> &wgpu::Buffer {
        &self.output.metrics
    }

    /// The heatmap image, laid out like [`Self::image`].
    pub fn heatmap_image(&self) -> &wgpu::Buffer {
        self.heatmap.image()
    }

    /// The heatmap's colour scale (one `f32`), valid after [`Self::encode_heatmap`] ran.
    pub fn heatmap_max(&self) -> &wgpu::Buffer {
        self.heatmap.max_value()
    }

    pub fn image_size(&self) -> u64 {
        self.output.image_size
    }

    pub fn metrics_size(&self) -> u64 {
        self.output.metrics_size
    }

    /// Row stride of the image and metrics, in pixels.
    pub fn padded_width(&self) -> u32 {
        self.output.padded_width
    }
}

/// Target GPU time of one job in [`Raytracer::trace_in_bands`]. Other programs (the
/// desktop compositor) only get the GPU between jobs, so this bounds how long they wait.
pub const TRACE_JOB_TARGET_SECONDS: f64 = 0.008;

/// Smallest job, in pixels: smaller dispatches leave most of the GPU idle (on the bathroom
/// scene, 8-row bands of an 800-wide image ran 5.6x slower than whole-image passes; about
/// 100k pixels per job came within 20%). Jobs this size may exceed the time target on very
/// heavy scenes; that is the price of not wasting most of the GPU.
pub const TRACE_JOB_MIN_PIXELS: u32 = 128 * 800;

/// Sizes the jobs of [`Raytracer::trace_in_bands`] from the measured GPU cost of one image
/// row at one sample per pixel. Jobs are made as wide as possible (whole image height,
/// fewer samples) because wide jobs use the GPU efficiently and narrow ones don't; bands
/// shorter than the image only appear when one sample over the whole image is too slow.
/// Keep one per renderer so the estimate carries over between frames.
#[derive(Clone, Copy, Debug, Default)]
pub struct TraceSchedule {
    /// Seconds per (row x sample); `None` until the first job has been timed.
    seconds_per_row_sample: Option<f64>,
    /// Jobs timed so far, and the longest one in seconds (for reporting).
    pub jobs: u32,
    pub longest_job_seconds: f64,
}

impl TraceSchedule {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fewest rows a job may have at this image width (see [`TRACE_JOB_MIN_PIXELS`]): a
    /// multiple of the 8-row workgroup, at most the image height.
    fn min_rows(width: u32, height: u32) -> u32 {
        TRACE_JOB_MIN_PIXELS
            .div_ceil(width.max(1))
            .next_multiple_of(8)
            .min(height.max(1))
    }

    /// Samples per pixel for the next pass over the image: as many as fit the target with
    /// the whole image height in one job, at least 1. One sample before anything is timed.
    pub fn samples_per_job(&self, height: u32, remaining: u32) -> u32 {
        let Some(cost) = self.seconds_per_row_sample else {
            return 1;
        };
        let fit = TRACE_JOB_TARGET_SECONDS / (cost * height.max(1) as f64);
        (fit as u32).clamp(1, remaining.max(1))
    }

    /// Rows per job at `samples` samples per pixel: as many as fit the target, a multiple
    /// of 8, no fewer than [`Self::min_rows`]. The minimum before anything is timed.
    pub fn rows_per_job(&self, samples: u32, width: u32, height: u32) -> u32 {
        let min = Self::min_rows(width, height);
        let Some(cost) = self.seconds_per_row_sample else {
            return min;
        };
        let fit = (TRACE_JOB_TARGET_SECONDS / (cost * samples.max(1) as f64)) as u32;
        (fit / 8 * 8).max(min)
    }

    /// Folds in a job of `rows` x `samples` that took `seconds` of GPU time. Rows differ in
    /// cost (sky vs. geometry), so this is a running average that settles within a few jobs.
    pub fn record(&mut self, rows: u32, samples: u32, seconds: f64) {
        self.jobs += 1;
        self.longest_job_seconds = self.longest_job_seconds.max(seconds);
        let measured = seconds.max(1e-7) / (rows.max(1) as f64 * samples.max(1) as f64);
        self.seconds_per_row_sample = Some(match self.seconds_per_row_sample {
            None => measured,
            Some(old) => 0.5 * old + 0.5 * measured,
        });
    }
}

/// A submitted trace job that hasn't been waited for yet.
#[cfg(not(target_arch = "wasm32"))]
struct PendingJob {
    index: wgpu::SubmissionIndex,
    rows: u32,
    samples: u32,
    submitted: std::time::Instant,
}

/// Keeps one trace job queued behind the running one and times each job's GPU execution.
/// With the queue kept full, a job runs from the moment the previous one completed (or
/// from its submission, if the GPU was idle) until its own completion.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct JobTimer {
    pending: Option<PendingJob>,
    last_completion: Option<std::time::Instant>,
}

#[cfg(not(target_arch = "wasm32"))]
impl JobTimer {
    /// Registers a new submission; returns the previously submitted job, which the caller
    /// must now [`Self::wait`] for.
    fn submitted(&mut self, index: wgpu::SubmissionIndex, rows: u32, samples: u32) -> Option<PendingJob> {
        self.pending.replace(PendingJob {
            index,
            rows,
            samples,
            submitted: std::time::Instant::now(),
        })
    }

    /// Blocks until `job` has completed and records its GPU time in `schedule`. Returns the
    /// job's work: rows x samples.
    fn wait(&mut self, device: &wgpu::Device, job: PendingJob, schedule: &mut TraceSchedule) -> f64 {
        device.poll(wgpu::Maintain::WaitForSubmissionIndex(job.index));
        let completed = std::time::Instant::now();
        let started = self
            .last_completion
            .map_or(job.submitted, |previous| previous.max(job.submitted));
        self.last_completion = Some(completed);
        schedule.record(job.rows, job.samples, (completed - started).as_secs_f64());
        job.rows as f64 * job.samples as f64
    }
}

// ---------------------------------------------------------------------------
// Reading buffers back
// ---------------------------------------------------------------------------

/// A MAP_READ staging buffer: copy a GPU buffer into it in a command encoder, submit, then
/// [`Self::read`]. (STORAGE buffers cannot be mapped directly, hence the extra copy.)
pub struct Readback {
    buffer: wgpu::Buffer,
    size: u64,
}

impl Readback {
    pub fn new(device: &wgpu::Device, label: &str, size: u64) -> Self {
        Readback {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            size,
        }
    }

    /// Records a copy of all of `source` (which needs COPY_SRC) into this buffer.
    pub fn copy_from(&self, encoder: &mut wgpu::CommandEncoder, source: &wgpu::Buffer) {
        encoder.copy_buffer_to_buffer(source, 0, &self.buffer, 0, self.size);
    }

    /// Blocks until the copy has run and returns the contents as `T`s.
    pub fn read<T: bytemuck::Pod>(&self, device: &wgpu::Device) -> Result<Vec<T>> {
        let slice = self.buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).ok();
        });
        device.poll(wgpu::Maintain::Wait);
        receiver
            .recv()
            .map_err(|err| anyhow!("map callback never ran: {err}"))?
            .map_err(|err| anyhow!("failed to map readback buffer: {err}"))?;
        let items = bytemuck::pod_collect_to_vec::<u8, T>(&slice.get_mapped_range());
        self.buffer.unmap();
        Ok(items)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_size_limits_raise_downlevel_caps() {
        let downlevel = wgpu::Limits::downlevel_defaults();
        // The cap that made a 2557x1541 window panic when configuring its surface.
        assert_eq!(downlevel.max_texture_dimension_2d, 2048);

        let adapter = wgpu::Limits {
            max_texture_dimension_2d: 16384,
            max_storage_buffer_binding_size: 1 << 30,
            max_buffer_size: 1 << 32,
            ..wgpu::Limits::default()
        };
        let limits = with_adapter_size_limits(downlevel.clone(), &adapter);
        assert_eq!(limits.max_texture_dimension_2d, 16384);
        assert_eq!(limits.max_storage_buffer_binding_size, 1 << 30);
        assert_eq!(limits.max_buffer_size, 1 << 32);
        // Everything not about sizes is left alone.
        assert_eq!(
            limits.max_bind_groups, downlevel.max_bind_groups,
            "unrelated limits must not change"
        );
    }

    #[test]
    fn adapter_size_limits_never_lower() {
        // An adapter reporting less than the requested limits cannot lower them
        // (device creation then fails, which is the right outcome).
        let downlevel = wgpu::Limits::downlevel_defaults();
        let tiny = wgpu::Limits {
            max_texture_dimension_2d: 1024,
            ..wgpu::Limits::downlevel_defaults()
        };
        let limits = with_adapter_size_limits(downlevel.clone(), &tiny);
        assert_eq!(limits.max_texture_dimension_2d, 2048);
    }

    #[test]
    fn storage_buffer_requirement_is_raised_but_not_lowered() {
        let low = wgpu::Limits::downlevel_defaults();
        assert_eq!(low.max_storage_buffers_per_shader_stage, 4);
        assert_eq!(
            with_required_limits(low).max_storage_buffers_per_shader_stage,
            COMPUTE_STORAGE_BUFFERS
        );
        let high = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 16,
            ..wgpu::Limits::default()
        };
        assert_eq!(
            with_required_limits(high).max_storage_buffers_per_shader_stage,
            16
        );
    }
}
