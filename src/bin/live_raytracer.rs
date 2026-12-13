use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use rust_raytracer::camera::Camera;

#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

// WASM support
use rust_raytracer::accel::AccelKind;
use rust_raytracer::gpu_scene::*;
use rust_raytracer::heatmap::HeatmapMetric;
use rust_raytracer::material::Material;
use rust_raytracer::mesh::Mesh;
use rust_raytracer::raytracer_core::{
    self, DefaultScene, GpuSceneData, Raytracer, RenderMode, RenderSettings, TraceSchedule,
};
use rust_raytracer::sphere::Sphere;
use rust_raytracer::tonemap::exposure_scale;
use rust_raytracer::vec3::Vec3;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;
use winit::event::TouchPhase;
use winit::{event::*, event_loop::EventLoop, window::WindowBuilder};

const DEFAULT_ENV_MAP: &str = "data/rogland_sunset_4k.exr";
const MAX_ENV_DIM: u32 = 2048;

// UI Scene editing state
#[derive(Clone, PartialEq)]
struct SceneObject {
    name: String,
    position: [f32; 3],
    radius: f32,
    color: [f32; 3],
    roughness: f32,
    metallic: f32,
    glass: bool,
    enabled: bool,
}

struct UIState {
    // Environment controls
    environment_maps: Vec<String>,
    selected_environment: usize,
    environment_strength: f32,

    // Render settings
    samples_per_pixel: u32,
    max_bounces: u32,

    // Display: exposure in stops and the HDR -> display curve
    exposure_ev: f32,

    // Show a heatmap of a per-pixel path tracing statistic instead of the image
    // (raytracing mode only)
    heatmap: Option<HeatmapMetric>,

    // Acceleration structure to trace with; the geometry is rebuilt when it changes
    accel: AccelKind,
    // Size and build time of the current acceleration structure, for display
    accel_build_info: String,

    // Mesh properties
    mesh_color: [f32; 3],
    mesh_position: [f32; 3],
    mesh_roughness: f32,
    mesh_metallic: f32,

    // Track last applied mesh position to detect changes
    last_applied_mesh_position: [f32; 3],

    // The scene came from a glb file: the mesh and object editors are disabled
    scene_locked: bool,

    // Scene objects
    objects: Vec<SceneObject>,
    // The objects the GPU geometry was last built from, to skip acceleration structure rebuilds when
    // nothing that affects it changed
    applied_objects: Vec<SceneObject>,

    // Add object dialog
    show_add_object_dialog: bool,
    new_object_position: [f32; 3],
    new_object_radius: f32,
    new_object_color: [f32; 3],

    // File upload dialog (WASM only)
    #[allow(dead_code)]
    show_file_upload_dialog: bool,

    // UI visibility
    show_ui: bool,

    // Track if we've initialized based on screen size
    ui_initialized: bool,
}

struct State {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: winit::dpi::PhysicalSize<u32>,
    window: Arc<winit::window::Window>,

    // Raytracing resources
    raytracer: Raytracer,

    // Accumulation resources
    accumulation_pipeline: wgpu::ComputePipeline,
    accumulation_bind_group: wgpu::BindGroup,
    accumulation_uniform_buffer: wgpu::Buffer,

    // Display resources
    display_pipeline: wgpu::RenderPipeline,
    display_bind_group: wgpu::BindGroup,
    // `DisplaySettings` for display.wgsl: exposure, sRGB encoding
    display_uniform: wgpu::Buffer,
    display_bind_group_layout: wgpu::BindGroupLayout,
    output_texture: wgpu::Texture,
    sampler: wgpu::Sampler,

    // Environment map
    environment_path: String,
    pending_environment_change: Option<String>,

    // Scene data
    camera: Camera,
    scene_uniform: SceneUniform,

    // Scene meshes
    // `None` when the scene was loaded from a glb file (then the scene is not editable)
    bunny_mesh: Option<Mesh>,
    original_mesh: Option<Mesh>,
    // The meshes of a scene loaded from a glb file, as loaded (empty for the default scene);
    // kept so the acceleration structure can be rebuilt over them
    locked_meshes: Vec<Mesh>,

    // Camera control
    camera_position: Vec3,
    camera_yaw: f64,   // Rotation around Y axis
    camera_pitch: f64, // Rotation up/down

    // Translation controls: held keys as (forward, back, left, right, up, down)
    move_keys: [bool; 6],
    move_speed: f64, // world units per second

    // Mouse state
    last_mouse_pos: Option<(f64, f64)>,
    mouse_pressed: bool,

    // Render mode
    use_raytracing: bool, // true = raytracing, false = normals view

    // Heatmap of the per-pixel metrics (shown instead of the accumulated image)
    heat_frames: u32, // frames averaged into the heatmap; 0 = start over
    last_heat_metric: Option<HeatmapMetric>,

    // Temporal accumulation
    accumulation_buffer: wgpu::Buffer,
    accumulation_texture: wgpu::Texture,
    accumulated_frames: u32,
    camera_moved: bool,

    // Each frame is traced as many small GPU jobs, sized from measured cost (native only).
    trace_schedule: TraceSchedule,

    // FPS tracking
    frame_count: u32,
    fps_timer: Instant,
    current_fps: f32,

    // UI
    egui_renderer: egui_wgpu::Renderer,
    egui_state: egui_winit::State,
    egui_ctx: egui::Context,
    ui_state: UIState,
}

impl State {
    #[cfg(not(target_arch = "wasm32"))]
    fn discover_environment_maps() -> Vec<String> {
        let mut maps = Vec::new();
        if let Ok(entries) = fs::read_dir("data") {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                if let Some(ext) = path.extension().and_then(|ext| ext.to_str()) {
                    let ext_lower = ext.to_ascii_lowercase();
                    if ext_lower == "exr" {
                        maps.push(path.to_string_lossy().into_owned());
                    }
                }
            }
        }

        if !maps.iter().any(|p| p == DEFAULT_ENV_MAP) {
            maps.push(DEFAULT_ENV_MAP.to_string());
        }

        maps.sort();
        maps
    }

    #[cfg(target_arch = "wasm32")]
    fn discover_environment_maps() -> Vec<String> {
        vec![DEFAULT_ENV_MAP.to_string()]
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_environment_rgb(path: &str) -> Result<(u32, u32, Vec<u8>)> {
        eprintln!("🔍 Attempting to load environment map from: {}", path);
        let (width, height, rgb) = raytracer_core::load_environment_rgb(path, Some(MAX_ENV_DIM))?;
        eprintln!("✅ Loaded environment map: {}x{}", width, height);
        Ok((width, height, rgb))
    }

    #[cfg(target_arch = "wasm32")]
    async fn load_environment_rgb_async(path: &str) -> Result<(u32, u32, Vec<u8>)> {
        use rust_raytracer::texture::Texture;
        use wasm_bindgen::JsCast;
        use wasm_bindgen_futures::JsFuture;
        use web_sys::{Request, RequestInit, RequestMode, Response};

        eprintln!(
            "🔍 [WASM] Attempting to load environment map from: {}",
            path
        );

        let opts = RequestInit::new();
        opts.set_method("GET");
        opts.set_mode(RequestMode::Cors);

        let request = Request::new_with_str_and_init(path, &opts)
            .map_err(|e| anyhow!("Failed to create request: {:?}", e))?;

        let window = web_sys::window().ok_or_else(|| anyhow!("No window object"))?;
        let resp_value = JsFuture::from(window.fetch_with_request(&request))
            .await
            .map_err(|e| anyhow!("Fetch failed: {:?}", e))?;

        let resp: Response = resp_value
            .dyn_into()
            .map_err(|_| anyhow!("Response is not a Response object"))?;

        if !resp.ok() {
            return Err(anyhow!(
                "HTTP error {}: {}",
                resp.status(),
                resp.status_text()
            ));
        }

        let array_buffer = JsFuture::from(
            resp.array_buffer()
                .map_err(|e| anyhow!("Failed to get array buffer: {:?}", e))?,
        )
        .await
        .map_err(|e| anyhow!("Failed to read array buffer: {:?}", e))?;

        let uint8_array = js_sys::Uint8Array::new(&array_buffer);
        let bytes = uint8_array.to_vec();

        eprintln!("✅ [WASM] Downloaded {} bytes", bytes.len());

        // Create a temporary file path for the EXR loader
        let mut texture = Texture::from_exr_bytes(&bytes)
            .map_err(|err| anyhow!("Failed to decode EXR: {}", err))?;

        eprintln!(
            "✅ [WASM] Loaded environment map: {}x{}",
            texture.width, texture.height
        );

        texture.downsample_to_max_dim(MAX_ENV_DIM);

        eprintln!(
            "📊 [WASM] Final texture: {}x{}, {} bytes",
            texture.width,
            texture.height,
            texture.data.len()
        );

        Ok((texture.width, texture.height, texture.data))
    }

    fn request_environment_change(&mut self, path: String) {
        self.pending_environment_change = Some(path);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn reload_environment_map(&mut self, path: &str) -> Result<()> {
        match Self::load_environment_rgb(path) {
            Ok((width, height, rgb)) => {
                self.raytracer
                    .set_environment(&self.device, &self.queue, width, height, &rgb);
                self.environment_path = path.to_string();
                self.reset_accumulation_history();
                self.camera_moved = true;
                eprintln!("✅ Environment map updated to {}", path);
                Ok(())
            }
            Err(err) => {
                eprintln!("❌ Failed to reload environment map '{}': {}", path, err);
                Err(err)
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn reload_environment_map(&mut self, path: &str) -> Result<()> {
        let _ = path;
        eprintln!("⚠️ Environment map reloading is not supported on WASM");
        Ok(())
    }

    /// `scene_path`: a .glb file to render instead of the default scene (native only).
    async fn new(window: Arc<winit::window::Window>, scene_path: Option<String>) -> Result<Self> {
        let size = window.inner_size();
        // Some web platforms report zero-sized canvases until the first layout pass; clamp to 1 so surface configuration succeeds.
        let width = size.width.max(1);
        let height = size.height.max(1);

        let render_settings = RenderSettings {
            samples_per_pixel: 1, // 1 sample for real-time interactivity
            max_bounces: 2,       // Reduced bounces for speed
        };
        let scene_locked = scene_path.is_some();
        let scene = match scene_path.as_deref() {
            Some(path) => DefaultScene::from_glb(width, height, path)?,
            None => {
                // Setup scene. The scene itself is shared with the offline renderer; only the
                // bunny loading differs per platform.
                #[cfg(not(target_arch = "wasm32"))]
                let original_bunny =
                    Mesh::from_obj_file("data/bunny.obj", DefaultScene::bunny_material())
                        .map_err(|err| anyhow!("failed to load bunny OBJ: {err}"))?;

                #[cfg(target_arch = "wasm32")]
                let original_bunny = {
                    let bunny_obj = include_str!("../../data/bunny.obj");
                    log::info!(
                        "🔍 WASM BUILD: Embedded OBJ data length: {} bytes",
                        bunny_obj.len()
                    );

                    if bunny_obj.is_empty() {
                        log::error!("❌ CRITICAL: Embedded OBJ data is EMPTY!");
                        return Err(anyhow!("Embedded bunny.obj is empty"));
                    }

                    let original = Mesh::from_obj_str(bunny_obj, DefaultScene::bunny_material())
                        .map_err(|err| {
                            log::error!("❌ Failed to parse OBJ: {}", err);
                            anyhow!("failed to parse embedded bunny OBJ: {err}")
                        })?;

                    log::info!(
                        "✅ Parsed mesh: {} vertices, {} faces",
                        original.vertices.len(),
                        original.faces.len() / 3
                    );

                    if original.vertices.is_empty() {
                        log::error!("❌ CRITICAL: Mesh has NO VERTICES after parsing!");
                        return Err(anyhow!("Mesh has no vertices"));
                    }
                    original
                };
                DefaultScene::new(width, height, original_bunny)
            }
        };
        let accel = AccelKind::default();
        let build_start = Instant::now();
        let scene_data = GpuSceneData::new(&scene, width, height, render_settings, accel);
        let accel_build_info = Self::accel_build_info(
            scene_data.uniform.resolution[2],
            build_start.elapsed().as_secs_f64(),
        );
        log::info!("GPU data: {} ({})", accel.label(), accel_build_info);
        let scene_uniform = scene_data.uniform;
        let DefaultScene {
            camera,
            original_bunny,
            meshes,
            ..
        } = scene;
        // Only the default scene has an editable bunny; a glb scene is shown as loaded.
        let (bunny, locked_meshes) = if scene_locked {
            (None, meshes)
        } else {
            (meshes.into_iter().next(), Vec::new())
        };

        // Create WGPU instance
        let instance = wgpu::Instance::default();

        let surface = instance.create_surface(window.clone())?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: if cfg!(target_arch = "wasm32") {
                    wgpu::PowerPreference::LowPower
                } else {
                    wgpu::PowerPreference::HighPerformance
                },
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .context("failed to find GPU adapter")?;

        let (device, queue) =
            raytracer_core::request_device(&adapter, "gpu-raytracer-device").await?;

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(surface_caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode: surface_caps.present_modes[0],
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            // Don't queue frames behind a slow trace: that only adds lag and GPU pressure.
            desired_maximum_frame_latency: 1,
        };
        surface.configure(&device, &config);

        // Create texture for display
        let output_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("output-texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        // Create accumulation texture for temporal accumulation
        let accumulation_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("accumulation-texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        // Discover available environment maps and select initial path
        let available_env_maps = Self::discover_environment_maps();
        let selected_environment = available_env_maps
            .iter()
            .position(|p| p == DEFAULT_ENV_MAP)
            .unwrap_or(0);
        let active_environment = available_env_maps
            .get(selected_environment)
            .cloned()
            .unwrap_or_else(|| DEFAULT_ENV_MAP.to_string());

        // Load environment map (HDR texture)
        #[cfg(not(target_arch = "wasm32"))]
        let env_texture_data = match Self::load_environment_rgb(&active_environment) {
            Ok(data) => Some(data),
            Err(error) => {
                eprintln!(
                    "❌ Failed to load environment map '{}': {}, using default",
                    active_environment, error
                );
                None
            }
        };

        #[cfg(target_arch = "wasm32")]
        let env_texture_data: Option<(u32, u32, Vec<u8>)> = {
            match Self::load_environment_rgb_async(&active_environment).await {
                Ok(data) => {
                    eprintln!("✅ [WASM] Successfully loaded environment map");
                    Some(data)
                }
                Err(error) => {
                    eprintln!(
                        "❌ [WASM] Failed to load environment map '{}': {}, using default",
                        active_environment, error
                    );
                    None
                }
            }
        };

        // Create environment texture (or default test pattern if loading failed)
        let (env_width, env_height, env_data) = env_texture_data.unwrap_or_else(|| {
            eprintln!("⚠️ Using default test pattern environment texture");
            // Create a simple 4x4 test pattern: red, green, blue, yellow gradient
            let mut data = Vec::new();
            for y in 0..4 {
                for x in 0..4 {
                    data.push((x * 255 / 3) as u8); // Red gradient
                    data.push((y * 255 / 3) as u8); // Green gradient
                    data.push(128); // Blue constant
                }
            }
            (4u32, 4u32, data)
        });

        let raytracer = Raytracer::new(
            &device,
            &queue,
            &scene_data,
            width,
            height,
            (env_width, env_height, &env_data),
        );

        // Create accumulation buffer for temporal accumulation
        let accumulation_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accumulation-buffer"),
            size: raytracer.image_size(),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Create accumulation pipeline
        let accumulation_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("accumulation-shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "../shaders/accumulate.wgsl"
            ))),
        });

        let accumulation_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("accumulation-bind-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let accumulation_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accumulation-uniform"),
            size: 16, // vec4<u32>: width, height, accumulated_frames, padded_width
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let accumulation_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("accumulation-bind-group"),
            layout: &accumulation_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: raytracer.image().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: accumulation_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: accumulation_uniform_buffer.as_entire_binding(),
                },
            ],
        });

        let accumulation_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("accumulation-pipeline-layout"),
                bind_group_layouts: &[&accumulation_bind_group_layout],
                push_constant_ranges: &[],
            });

        let accumulation_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("accumulation-pipeline"),
                layout: Some(&accumulation_pipeline_layout),
                module: &accumulation_shader,
                entry_point: "main",
            });

        // Create display pipeline
        let display_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("display-shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "../shaders/display.wgsl"
            ))),
        });

        let display_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("display-bind-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("display-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let texture_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Written every frame in `render` (see `display_settings`).
        let display_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("display-uniform"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let display_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("display-bind-group"),
            layout: &display_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: display_uniform.as_entire_binding(),
                },
            ],
        });

        let display_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("display-pipeline-layout"),
                bind_group_layouts: &[&display_bind_group_layout],
                push_constant_ranges: &[],
            });

        let display_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("display-pipeline"),
            layout: Some(&display_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &display_shader,
                entry_point: "vs_main",
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &display_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
        });

        // Initialize egui
        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1);

        // Initialize UI state
        let mut ui_state = UIState {
            environment_maps: available_env_maps.clone(),
            selected_environment,
            environment_strength: 1.0,
            samples_per_pixel: render_settings.samples_per_pixel,
            max_bounces: render_settings.max_bounces,
            exposure_ev: 0.0,
            heatmap: None,
            accel,
            accel_build_info,
            mesh_color: bunny.as_ref().map_or([1.0; 3], |bunny| {
                [
                    bunny.material.color.x as f32,
                    bunny.material.color.y as f32,
                    bunny.material.color.z as f32,
                ]
            }),
            mesh_position: [0.0, -1.0, 4.0],
            mesh_roughness: 0.5,
            mesh_metallic: 0.0,
            last_applied_mesh_position: [0.0, -1.0, 4.0],
            applied_objects: Vec::new(),
            scene_locked,
            objects: vec![
                SceneObject {
                    name: "Ground Sphere".to_string(),
                    position: [0.0, -1001.0, 0.0],
                    radius: 1000.0,
                    color: [1.0, 1.0, 1.0],
                    roughness: 0.25,
                    metallic: 0.0, // Diffuse ground
                    glass: false,
                    enabled: true,
                },
                SceneObject {
                    name: "Green Metallic Sphere".to_string(),
                    position: [2.0, 0.0, 5.0],
                    radius: 1.0,
                    color: [0.8, 1.0, 0.8],
                    roughness: 0.1,
                    metallic: 1.0, // Shiny metal
                    glass: false,
                    enabled: true,
                },
                SceneObject {
                    name: "Glass Sphere".to_string(),
                    position: [-1.6, 0.0, 5.0],
                    radius: 1.0,
                    color: [1.0, 1.0, 1.0], // Clear glass (white = untinted)
                    roughness: 0.0,
                    metallic: 0.0,
                    glass: true,
                    enabled: true,
                },
            ],
            show_add_object_dialog: false,
            new_object_position: [0.0, 0.0, 5.0],
            new_object_radius: 1.0,
            new_object_color: [1.0, 1.0, 1.0],
            show_file_upload_dialog: false,
            show_ui: true, // Will be adjusted on first frame based on screen size
            ui_initialized: false,
        };
        ui_state.applied_objects = ui_state.objects.clone();

        let mut state = Self {
            surface,
            device,
            queue,
            config,
            size,
            window,
            raytracer,
            heat_frames: 0,
            last_heat_metric: None,
            bunny_mesh: bunny,
            original_mesh: original_bunny,
            locked_meshes,
            accumulation_pipeline,
            accumulation_bind_group,
            accumulation_uniform_buffer,
            display_pipeline,
            display_bind_group,
            display_bind_group_layout,
            display_uniform,
            output_texture,
            sampler,
            environment_path: active_environment.clone(),
            pending_environment_change: None,
            camera_position: camera.position,
            // Start looking where the scene's camera looks (a glb file's own camera, or one
            // framing the model). `look_direction` is the backward vector; see
            // `backward_from_yaw_pitch` for the angles.
            camera_yaw: camera
                .look_direction
                .x
                .atan2(camera.look_direction.z)
                .to_degrees(),
            camera_pitch: (-camera.look_direction.normalize().y)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees()
                .clamp(-89.0, 89.0),
            // Mouse look is yaw/pitch about the world Y axis, so drop any roll of the
            // scene's camera (a tilted `up` would turn into roll as soon as the yaw changes).
            camera: Camera {
                up: Vec3::new(0.0, 1.0, 0.0),
                ..camera
            },
            scene_uniform,
            move_keys: [false; 6],
            move_speed: 2.0,
            last_mouse_pos: None,
            mouse_pressed: false,
            use_raytracing: true, // Start with raytracing mode
            accumulation_buffer,
            accumulation_texture,
            accumulated_frames: 0,
            camera_moved: false,
            trace_schedule: TraceSchedule::new(),
            frame_count: 0,
            fps_timer: Instant::now(),
            current_fps: 0.0,
            egui_renderer,
            egui_state,
            egui_ctx,
            ui_state,
        };

        // Force initial camera update to sync everything
        state.update_camera(0.0);

        eprintln!(
            "Camera initialized at pos: {:?}, yaw: {}, pitch: {}",
            state.camera_position, state.camera_yaw, state.camera_pitch
        );

        Ok(state)
    }

    fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);

            // Recreate output buffers with the new size (rows are padded for copy alignment)
            self.raytracer
                .resize(&self.device, new_size.width, new_size.height);
            let buffer_size = self.raytracer.image_size();
            self.heat_frames = 0;

            self.accumulation_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("accumulation-buffer"),
                size: buffer_size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            self.output_texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("output-texture"),
                size: wgpu::Extent3d {
                    width: new_size.width,
                    height: new_size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });

            self.accumulation_texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("accumulation-texture"),
                size: wgpu::Extent3d {
                    width: new_size.width,
                    height: new_size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });

            // Reset accumulation on resize
            self.accumulated_frames = 0;
            self.camera_moved = true;

            // Recreate bind groups with new buffers/textures
            let output_view = self
                .output_texture
                .create_view(&wgpu::TextureViewDescriptor::default());

            self.display_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("display-bind-group"),
                layout: &self.display_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&output_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.display_uniform.as_entire_binding(),
                    },
                ],
            });

            // Recreate accumulation bind group with new buffers
            self.accumulation_bind_group =
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("accumulation-bind-group"),
                    layout: &self.accumulation_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.raytracer.image().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.accumulation_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.accumulation_uniform_buffer.as_entire_binding(),
                        },
                    ],
                });

            // Update camera aspect ratio with new dimensions
            self.camera.width = new_size.width as f64;
            self.camera.height = new_size.height as f64;

            // Recalculate camera frame with new aspect ratio
            let (lower_left_corner, horizontal, vertical) = camera_frame(&self.camera);

            // Update scene uniform with new dimensions and camera frame
            self.scene_uniform.resolution[0] = new_size.width;
            self.scene_uniform.resolution[1] = new_size.height;
            self.scene_uniform.lower_left_corner = vec3_to_array(lower_left_corner, 0.0);
            self.scene_uniform.horizontal = vec3_to_array(horizontal, 0.0);
            self.scene_uniform.vertical = vec3_to_array(vertical, 0.0);
            // Update padded width for buffer alignment
            self.scene_uniform.render_config[2] = self.raytracer.padded_width();
            self.raytracer
                .write_uniform(&self.queue, &self.scene_uniform);
        }
    }

    fn update_camera(&mut self, _delta_time: f64) {
        self.apply_translation(_delta_time);

        // Calculate camera direction from yaw and pitch
        // Yaw: 0° = +Z, 90° = +X, 180° = -Z, 270° = -X
        let yaw_rad = self.camera_yaw.to_radians();
        let pitch_rad = self.camera_pitch.to_radians();

        let forward = backward_from_yaw_pitch(yaw_rad, pitch_rad);

        // Update camera
        self.camera.position = self.camera_position;
        self.camera.look_direction = forward;

        // Debug: Print camera info on first update (when delta_time is 0.0)
        if _delta_time == 0.0 {
            eprintln!("Camera look direction: {:?}", forward);
        }

        // Recalculate camera frame
        let (lower_left_corner, horizontal, vertical) = camera_frame(&self.camera);

        // Update scene uniform
        self.scene_uniform.camera_position = vec3_to_array(self.camera.position, 0.0);
        self.scene_uniform.lower_left_corner = vec3_to_array(lower_left_corner, 0.0);
        self.scene_uniform.horizontal = vec3_to_array(horizontal, 0.0);
        self.scene_uniform.vertical = vec3_to_array(vertical, 0.0);

        // Upload to GPU
        self.raytracer
            .write_uniform(&self.queue, &self.scene_uniform);
    }

    /// Moves the camera according to the held movement keys (WASD + Q/E).
    fn apply_translation(&mut self, delta_time: f64) {
        let [fwd, back, left, right, up, down] = self.move_keys;
        let axis = |pos: bool, neg: bool| pos as i8 as f64 - neg as i8 as f64;
        let (f, r, u) = (axis(fwd, back), axis(right, left), axis(up, down));
        if (f == 0.0 && r == 0.0 && u == 0.0) || delta_time <= 0.0 {
            return;
        }

        // `look_direction` is the backward vector, so the camera looks along its negation.
        let yaw = self.camera_yaw.to_radians();
        let pitch = self.camera_pitch.to_radians();
        let forward = -backward_from_yaw_pitch(yaw, pitch);
        let right_dir = forward.cross(&self.camera.up).normalize();

        let step = self.move_speed * delta_time.min(0.1);
        self.camera_position = self.camera_position
            + forward * (f * step)
            + right_dir * (r * step)
            + self.camera.up * (u * step);
        self.camera_moved = true;
    }

    fn position_changed(pos1: &[f32; 3], pos2: &[f32; 3]) -> bool {
        pos1[0] != pos2[0] || pos1[1] != pos2[1] || pos1[2] != pos2[2]
    }

    fn handle_mouse_motion(&mut self, delta_x: f64, delta_y: f64) {
        let sensitivity = 0.2;
        // Dragging moves the view like grabbing the scene, horizontally and vertically.
        self.camera_yaw += delta_x * sensitivity;
        self.camera_pitch += delta_y * sensitivity; // Fixed: inverted

        // Clamp pitch to avoid gimbal lock
        self.camera_pitch = self.camera_pitch.clamp(-89.0, 89.0);

        // Mark camera as moved to reset accumulation
        self.camera_moved = true;

        eprintln!(
            "Mouse delta: ({:.2}, {:.2}) -> Yaw: {:.1}°, Pitch: {:.1}°",
            delta_x, delta_y, self.camera_yaw, self.camera_pitch
        );
    }

    fn update_scene_from_ui(&mut self) {
        // Set reasonable default lighting values (not exposed in UI but available for future use)
        let default_light_dir = Vec3::new(3.0, -3.0, 3.0).normalize();
        let default_light_strength = 0.8_f32;
        let default_light_color = Vec3::new(1.0, 1.0, 1.0);
        let default_ambient = Vec3::new(0.1, 0.1, 0.1) * 0.2;

        self.scene_uniform.light_direction =
            vec3_to_array(default_light_dir, default_light_strength);
        self.scene_uniform.light_color = vec3_to_array(default_light_color, 0.0);
        self.scene_uniform.ambient_color = [
            default_ambient.x as f32,
            default_ambient.y as f32,
            default_ambient.z as f32,
            self.ui_state.environment_strength,
        ];
        // A scene loaded from a glb file is never edited: its geometry stays as uploaded.
        // Check if mesh properties have changed
        let mesh_changed = match &self.bunny_mesh {
            Some(bunny) => {
                bunny.material.color.x != self.ui_state.mesh_color[0] as f64
                    || bunny.material.color.y != self.ui_state.mesh_color[1] as f64
                    || bunny.material.color.z != self.ui_state.mesh_color[2] as f64
                    || bunny.material.roughness != self.ui_state.mesh_roughness as f64
                    || bunny.material.metallic != self.ui_state.mesh_metallic as f64
                    || Self::position_changed(
                        &self.ui_state.last_applied_mesh_position,
                        &self.ui_state.mesh_position,
                    )
            }
            None => false,
        };

        let objects_changed =
            !self.ui_state.scene_locked && self.ui_state.objects != self.ui_state.applied_objects;

        let accel_changed = self.ui_state.accel != self.raytracer.accel_kind();

        if let (true, Some(original_mesh)) = (mesh_changed, self.original_mesh.as_ref()) {
            // Rebuild mesh with new transformations
            let mut mesh = original_mesh.clone();

            mesh.material = Material::new_mixed(
                Vec3::new(
                    self.ui_state.mesh_color[0] as f64,
                    self.ui_state.mesh_color[1] as f64,
                    self.ui_state.mesh_color[2] as f64,
                ),
                self.ui_state.mesh_roughness as f64,
                self.ui_state.mesh_metallic as f64,
            );

            // Apply transformations (fixed scale and rotation from initialization)
            mesh.rotate_y(180.0);
            mesh.transform(
                10.0,
                Vec3::new(
                    self.ui_state.mesh_position[0] as f64,
                    self.ui_state.mesh_position[1] as f64,
                    self.ui_state.mesh_position[2] as f64,
                ),
            );
            self.bunny_mesh = Some(mesh);
            self.ui_state.last_applied_mesh_position = self.ui_state.mesh_position;
        }

        // The meshes and spheres share one acceleration structure, so a change to either
        // (or to the kind of structure) rebuilds the lot.
        if mesh_changed || objects_changed || accel_changed {
            self.rebuild_geometry();
        }

        self.scene_uniform.render_config[0] = self.ui_state.samples_per_pixel;
        self.scene_uniform.render_config[1] = self.ui_state.max_bounces;
        self.scene_uniform.render_config[3] = self.accumulated_frames; // Frame seed for temporal variation

        // Upload uniform buffer
        self.raytracer
            .write_uniform(&self.queue, &self.scene_uniform);

        // Reset accumulation when scene changes
        self.accumulated_frames = 0;
        self.camera_moved = true;
    }

    /// Rebuilds the GPU geometry and acceleration structure (of kind `ui_state.accel`) from
    /// the current meshes and enabled objects. A glb scene is rebuilt from its meshes as
    /// loaded.
    fn rebuild_geometry(&mut self) {
        let (meshes, spheres): (&[Mesh], Vec<Sphere>) = if self.ui_state.scene_locked {
            (&self.locked_meshes, Vec::new())
        } else {
            let spheres = self
                .ui_state
                .objects
                .iter()
                .filter(|obj| obj.enabled)
                .map(|obj| {
                    let color = Vec3::new(
                        obj.color[0] as f64,
                        obj.color[1] as f64,
                        obj.color[2] as f64,
                    );
                    let material = if obj.glass {
                        Material::new_dielectric(color, obj.roughness as f64)
                    } else {
                        Material::new_mixed(color, obj.roughness as f64, obj.metallic as f64)
                    };
                    Sphere::new(
                        Vec3::new(
                            obj.position[0] as f64,
                            obj.position[1] as f64,
                            obj.position[2] as f64,
                        ),
                        obj.radius as f64,
                        material,
                    )
                })
                .collect();
            (self.bunny_mesh.as_slice(), spheres)
        };

        let build_start = Instant::now();
        let geometry = build_geometry(meshes, &spheres, self.ui_state.accel);
        self.ui_state.accel_build_info = Self::accel_build_info(
            geometry.accel.primitives.len() as u32,
            build_start.elapsed().as_secs_f64(),
        );
        log::info!(
            "Rebuilt geometry: {} ({})",
            geometry.accel_kind.label(),
            self.ui_state.accel_build_info
        );
        self.raytracer
            .set_geometry(&self.device, &self.queue, &geometry);
        self.scene_uniform.set_geometry(&geometry);
        self.ui_state.applied_objects = self.ui_state.objects.clone();
    }

    fn accel_build_info(primitives: u32, seconds: f64) -> String {
        format!(
            "{primitives} primitives, built in {:.1} ms",
            seconds * 1000.0
        )
    }

    fn padded_bytes_per_row(&self) -> u32 {
        raytracer_core::padded_bytes_per_row(self.size.width)
    }

    fn reset_accumulation_history(&mut self) {
        self.heat_frames = 0;
        let padded_bytes_per_row = self.padded_bytes_per_row();
        if padded_bytes_per_row == 0 || self.size.height == 0 {
            self.accumulated_frames = 0;
            return;
        }

        let buffer_size = (padded_bytes_per_row as u64 * self.size.height as u64) as usize;
        let zero_data = vec![0u8; buffer_size];
        self.queue
            .write_buffer(&self.accumulation_buffer, 0, &zero_data);
        self.accumulated_frames = 0;
    }

    fn build_ui(&mut self) -> egui::FullOutput {
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let current_fps = self.current_fps;
        let use_raytracing = self.use_raytracing;
        let current_environment_path = self.environment_path.clone();
        let accumulated_frames = self.accumulated_frames;
        let mut needs_update = false;
        let mut requested_environment: Option<String> = None;
        let mut toggle_render_mode = false;

        let full_output = {
            let ui_state = &mut self.ui_state;
            self.egui_ctx.run(raw_input, |ctx| {
            // Configure better touch interaction for mobile
            ctx.style_mut(|style| {
                // Increase spacing for better touch targets
                style.spacing.interact_size.y = style.spacing.interact_size.y.max(32.0);
                style.spacing.slider_width = style.spacing.slider_width.max(150.0);
                // Increase scroll bar width for easier touch interaction
                style.spacing.scroll.bar_width = style.spacing.scroll.bar_width.max(12.0);
                style.spacing.scroll.bar_outer_margin = 4.0;
            });

            // Initialize UI state based on screen size on first frame
            let screen_width = ctx.screen_rect().width();
            if !ui_state.ui_initialized {
                ui_state.show_ui = screen_width >= 768.0; // Hide UI by default on mobile
                ui_state.ui_initialized = true;
            }

            if ui_state.show_ui {
                // Adjust panel width based on screen size
                let panel_width = if screen_width < 768.0 {
                    // Mobile: use most of the screen width
                    (screen_width * 0.85).max(280.0).min(screen_width - 40.0)
                } else {
                    // Desktop: fixed width
                    320.0
                };

                egui::SidePanel::right("scene_editor")
                    .default_width(panel_width)
                    .max_width(screen_width - 40.0)
                    .resizable(screen_width >= 768.0)
                    .show(ctx, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            ui.heading("Scene Editor");
                            ui.separator();

                            ui.collapsing("Environment Lighting", |ui| {
                                if ui_state.environment_maps.is_empty() {
                                    ui.label("No HDR maps found in ./data (looking for .exr).");
                                } else {
                                    if ui_state.selected_environment
                                        >= ui_state.environment_maps.len()
                                    {
                                        ui_state.selected_environment = 0;
                                    }
                                    let current_label = Path::new(current_environment_path.as_str())
                                        .file_name()
                                        .and_then(|name| name.to_str())
                                        .unwrap_or(current_environment_path.as_str());
                                    let mut env_changed = false;
                                    egui::ComboBox::from_label("HDR Map")
                                        .selected_text(current_label)
                                        .show_ui(ui, |ui| {
                                            for (idx, path) in ui_state.environment_maps.iter().enumerate() {
                                                let label = Path::new(path)
                                                    .file_name()
                                                    .and_then(|name| name.to_str())
                                                    .unwrap_or(path);
                                                if ui
                                                    .selectable_value(
                                                        &mut ui_state.selected_environment,
                                                        idx,
                                                        label,
                                                    )
                                                    .changed()
                                                {
                                                    env_changed = true;
                                                }
                                            }
                                        });
                                    if env_changed {
                                        requested_environment =
                                            ui_state.environment_maps.get(ui_state.selected_environment).cloned();
                                    }
                                    if ui.button("Reload Selected").clicked() {
                                        requested_environment =
                                            ui_state.environment_maps.get(ui_state.selected_environment).cloned();
                                    }
                                }

                                ui.add_space(10.0);

                                ui.label("Environment Strength:");
                                if ui
                                    .add(egui::Slider::new(&mut ui_state.environment_strength, 0.0..=5.0))
                                    .changed()
                                {
                                    needs_update = true;
                                }

                                ui.add_space(10.0);
                                ui.separator();

                                #[cfg(not(target_arch = "wasm32"))]
                                {
                                    ui.label("📁 Upload Custom HDR Map:");
                                    ui.label("Place .exr files in the ./data folder");
                                    ui.label("and restart the application.");
                                }

                                #[cfg(target_arch = "wasm32")]
                                {
                                    ui.label("📁 Add Custom HDR Maps:");
                                    if ui.button("How to upload...").clicked() {
                                        ui_state.show_file_upload_dialog = true;
                                    }
                                }

                                ui.add_space(5.0);
                                let active_display =
                                    format!("{}", Path::new(current_environment_path.as_str()).display());
                                ui.label("Current map:");
                                ui.monospace(active_display);
                                ui.label(
                                    "HDR data is tone-mapped when loaded. Re-select to apply file edits.",
                                );
                            });

                            ui.add_space(10.0);
                            ui.collapsing("Render Settings", |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Samples/pixel:");
                                    if ui
                                        .add(egui::Slider::new(
                                            &mut ui_state.samples_per_pixel,
                                            1..=16,
                                        ))
                                        .changed()
                                    {
                                        needs_update = true;
                                    }
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Max bounces:");
                                    if ui.add(egui::Slider::new(&mut ui_state.max_bounces, 1..=5)).changed() {
                                        needs_update = true;
                                    }
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Exposure (EV):");
                                    ui.add(egui::Slider::new(&mut ui_state.exposure_ev, -8.0..=8.0));
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Heatmap:");
                                    egui::ComboBox::from_id_source("heatmap_metric")
                                        .selected_text(ui_state.heatmap.map_or("Off", HeatmapMetric::label))
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(&mut ui_state.heatmap, None, "Off");
                                            for metric in HeatmapMetric::ALL {
                                                ui.selectable_value(
                                                    &mut ui_state.heatmap,
                                                    Some(metric),
                                                    metric.label(),
                                                );
                                            }
                                        });
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Acceleration:");
                                    egui::ComboBox::from_id_source("accel_kind")
                                        .selected_text(ui_state.accel.label())
                                        .show_ui(ui, |ui| {
                                            for kind in AccelKind::ALL {
                                                if ui
                                                    .selectable_value(&mut ui_state.accel, kind, kind.label())
                                                    .changed()
                                                {
                                                    needs_update = true;
                                                }
                                            }
                                        });
                                });
                                ui.label(&ui_state.accel_build_info);
                                if ui_state.heatmap.is_some() {
                                    ui.label(if use_raytracing {
                                        "Dark = 0, bright = maximum (auto-scaled)."
                                    } else {
                                        "Switch to raytracing mode to see the heatmap."
                                    });
                                }
                            });

                            ui.add_space(10.0);
                            if ui_state.scene_locked {
                                ui.label("Scene loaded from a glb file: the mesh and objects can't be edited.");
                            }
                            ui.add_enabled_ui(!ui_state.scene_locked, |ui| {
                            ui.collapsing("Mesh", |ui| {
                                ui.label("Bunny Color:");
                                if ui.color_edit_button_rgb(&mut ui_state.mesh_color).changed() {
                                    needs_update = true;
                                }

                                ui.add_space(5.0);
                                ui.horizontal(|ui| {
                                    ui.label("Position:");
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut ui_state.mesh_position[0])
                                                .speed(0.1)
                                                .prefix("X:"),
                                        )
                                        .changed()
                                    {
                                                                               needs_update = true;
                                    }
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut ui_state.mesh_position[1])
                                                .speed(0.1)
                                                .prefix("Y:"),
                                        )
                                        .changed()
                                    {
                                        needs_update = true;
                                    }
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut ui_state.mesh_position[2])
                                                .speed(0.1)
                                                .prefix("Z:"),
                                        )
                                        .changed()
                                    {
                                        needs_update = true;
                                    }
                                });

                                ui.horizontal(|ui| {
                                    ui.label("Roughness:");
                                    if ui
                                        .add(egui::Slider::new(
                                            &mut ui_state.mesh_roughness,
                                            0.0..=1.0,
                                        ))
                                        .changed()
                                    {
                                        needs_update = true;
                                    }
                                });

                                ui.horizontal(|ui| {
                                    ui.label("Metallic:");
                                    if ui
                                        .add(egui::Slider::new(
                                            &mut ui_state.mesh_metallic,
                                            0.0..=1.0,
                                        ))
                                        .changed()
                                    {
                                        needs_update = true;
                                    }
                                });
                            });

                            ui.add_space(10.0);
                            ui.collapsing("Objects", |ui| {
                                let mut to_remove = None;
                                for (idx, obj) in ui_state.objects.iter_mut().enumerate() {
                                    ui.group(|ui| {
                                        ui.horizontal(|ui| {
                                            if ui.checkbox(&mut obj.enabled, "").changed() {
                                                needs_update = true;
                                            }
                                            ui.label(&obj.name);
                                            if ui.button("🗑").clicked() {
                                                to_remove = Some(idx);
                                            }
                                        });

                                        if obj.enabled {
                                            ui.horizontal(|ui| {
                                                ui.label("Pos:");
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(&mut obj.position[0])
                                                            .speed(0.1)
                                                            .prefix("X:"),
                                                    )
                                                    .changed()
                                                {
                                                    needs_update = true;
                                                }
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(&mut obj.position[1])
                                                            .speed(0.1)
                                                            .prefix("Y:"),
                                                    )
                                                    .changed()
                                                {
                                                    needs_update = true;
                                                }
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(&mut obj.position[2])
                                                            .speed(0.1)
                                                            .prefix("Z:"),
                                                    )
                                                    .changed()
                                                {
                                                    needs_update = true;
                                                }
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label("Radius:");
                                                if ui
                                                    .add(egui::Slider::new(
                                                        &mut obj.radius,
                                                        0.1..=5.0,
                                                    ))
                                                    .changed()
                                                {
                                                    needs_update = true;
                                                }
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label("Roughness:");
                                                if ui
                                                    .add(egui::Slider::new(
                                                        &mut obj.roughness,
                                                        0.0..=1.0,
                                                    ))
                                                    .changed()
                                                {
                                                    needs_update = true;
                                                }
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label("Metallic:");
                                                if ui
                                                    .add(egui::Slider::new(
                                                        &mut obj.metallic,
                                                        0.0..=1.0,
                                                    ))
                                                    .changed()
                                                {
                                                    needs_update = true;
                                                }
                                            });
                                            if ui
                                                .checkbox(&mut obj.glass, "Glass (refractive)")
                                                .changed()
                                            {
                                                needs_update = true;
                                            }
                                            if ui.color_edit_button_rgb(&mut obj.color).changed() {
                                                needs_update = true;
                                            }
                                        }
                                    });
                                }

                                if let Some(idx) = to_remove {
                                    ui_state.objects.remove(idx);
                                    needs_update = true;
                                }

                                ui.add_space(10.0);
                                if ui.button("+ Add Sphere").clicked() {
                                    ui_state.show_add_object_dialog = true;
                                }
                            });
                            });
                        });
                    });
            }

            // Add object dialog as a modal window
            if ui_state.show_add_object_dialog {
                egui::Window::new("Add Sphere")
                    .collapsible(false)
                    .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                    .show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Position:");
                            ui.add(
                                egui::DragValue::new(&mut ui_state.new_object_position[0])
                                    .speed(0.1),
                            );
                            ui.add(
                                egui::DragValue::new(&mut ui_state.new_object_position[1])
                                    .speed(0.1),
                            );
                            ui.add(
                                egui::DragValue::new(&mut ui_state.new_object_position[2])
                                    .speed(0.1),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label("Radius:");
                            ui.add(egui::Slider::new(
                                &mut ui_state.new_object_radius,
                                0.1..=5.0,
                            ));
                        });
                        ui.label("Color:");
                        ui.color_edit_button_rgb(&mut ui_state.new_object_color);

                        ui.horizontal(|ui| {
                            if ui.button("Add").clicked() {
                                ui_state.objects.push(SceneObject {
                                    name: format!("Sphere {}", ui_state.objects.len() + 1),
                                    position: ui_state.new_object_position,
                                    radius: ui_state.new_object_radius,
                                    color: ui_state.new_object_color,
                                    roughness: 0.5,
                                    metallic: 0.0,
                                    glass: false,
                                    enabled: true,
                                });
                                ui_state.show_add_object_dialog = false;
                                needs_update = true;
                            }
                            if ui.button("Cancel").clicked() {
                                ui_state.show_add_object_dialog = false;
                            }
                        });
                    });
            }

            // File upload dialog (WASM only)
            #[cfg(target_arch = "wasm32")]
            if ui_state.show_file_upload_dialog {
                egui::Window::new("Upload HDR Environment Map")
                    .collapsible(false)
                    .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                    .show(ctx, |ui| {
                        ui.heading("How to add custom HDR maps:");
                        ui.add_space(10.0);

                        ui.label("To use your own HDR environment maps:");
                        ui.add_space(5.0);

                        ui.label("1. Place your .exr files in the /data folder");
                        ui.label("2. Rebuild the WASM app with: trunk build --release");
                        ui.label("3. The new maps will appear in the dropdown");

                        ui.add_space(10.0);
                        ui.separator();
                        ui.add_space(10.0);

                        ui.label("💡 Tip: You can find free HDR maps at:");
                        if ui.link("polyhaven.com/hdris").clicked() {
                            if let Some(window) = web_sys::window() {
                                let _ = window.open_with_url("https://polyhaven.com/hdris");
                            }
                        }

                        ui.add_space(10.0);
                        ui.label("Supported format: OpenEXR (.exr)");
                        ui.label("HDR maps are tone-mapped when loaded.");

                        ui.add_space(10.0);
                        if ui.button("Close").clicked() {
                            ui_state.show_file_upload_dialog = false;
                        }
                    });
            }

            // FPS overlay - make it more compact on mobile
            let screen_width = ctx.screen_rect().width();
            let screen_height = ctx.screen_rect().height();
            let is_mobile = screen_width < 768.0;

            egui::Area::new(egui::Id::new("fps"))
                .fixed_pos(egui::pos2(10.0, 10.0))
                .show(ctx, |ui| {
                    ui.visuals_mut().override_text_color = Some(egui::Color32::from_rgba_premultiplied(255, 255, 255, 230));

                    if is_mobile {
                        // Compact view for mobile
                        ui.label(format!("FPS: {:.1} | {} | Frames: {}",
                            current_fps,
                            if use_raytracing { "RT" } else { "N" },
                            accumulated_frames
                        ));
                        ui.label("Touch & drag to rotate camera");
                    } else {
                        // Full view for desktop
                        ui.label(format!("FPS: {:.1}", current_fps));
                        ui.label(format!(
                            "Mode: {}",
                            if use_raytracing {
                                "Raytracing"
                            } else {
                                "Normals"
                            }
                        ));
                        ui.label(format!("Accumulated Frames: {}", accumulated_frames));
                        ui.label("Press TAB to toggle UI");
                        ui.label("Press SPACE to toggle render mode");
                    }
                });

            // Add floating action buttons for mobile
            if is_mobile {
                // UI toggle button (bottom right)
                egui::Area::new(egui::Id::new("mobile_ui_toggle"))
                    .fixed_pos(egui::pos2(screen_width - 60.0, screen_height - 130.0))
                    .show(ctx, |ui| {
                        let button_size = egui::vec2(50.0, 50.0);
                        ui.style_mut().spacing.button_padding = egui::vec2(12.0, 12.0);

                        if ui.add_sized(button_size, egui::Button::new(if ui_state.show_ui { "📐" } else { "🎛️" }))
                            .on_hover_text(if ui_state.show_ui { "Hide UI" } else { "Show UI" })
                            .clicked()
                        {
                            ui_state.show_ui = !ui_state.show_ui;
                        }
                    });

                // Render mode toggle button (bottom right, above UI toggle)
                egui::Area::new(egui::Id::new("mobile_mode_toggle"))
                    .fixed_pos(egui::pos2(screen_width - 60.0, screen_height - 70.0))
                    .show(ctx, |ui| {
                        let button_size = egui::vec2(50.0, 50.0);
                        ui.style_mut().spacing.button_padding = egui::vec2(12.0, 12.0);

                        if ui.add_sized(button_size, egui::Button::new(if use_raytracing { "🔆" } else { "🔵" }))
                            .on_hover_text(if use_raytracing { "Switch to Normals" } else { "Switch to Raytracing" })
                            .clicked()
                        {
                            toggle_render_mode = true;
                        }
                    });
            }
            })
        };

        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output.clone());

        if let Some(path) = requested_environment {
            self.request_environment_change(path);
        }

        // Toggle render mode if requested from mobile UI
        if toggle_render_mode {
            self.use_raytracing = !self.use_raytracing;
            self.accumulated_frames = 0;
            self.scene_uniform.render_config[3] = 0;
            self.camera_moved = true;
            #[cfg(target_arch = "wasm32")]
            log::info!(
                "Switched to {} mode",
                if self.use_raytracing {
                    "Raytracing"
                } else {
                    "Normals"
                }
            );
        }

        // Update scene if needed
        if needs_update {
            self.update_scene_from_ui();
        }

        full_output
    }

    /// Traces the whole image as short GPU jobs (see `Raytracer::trace_in_bands`), so a slow
    /// scene neither stalls the desktop nor trips the driver's timeout.
    fn trace_frame(&mut self, mode: RenderMode) {
        self.raytracer.trace_in_bands(
            &self.device,
            &self.queue,
            &mut self.scene_uniform,
            mode,
            &mut self.trace_schedule,
        );
    }

    /// The `DisplaySettings` uniform of display.wgsl: (exposure scale, encode sRGB in the
    /// shader, unused, unused). Heatmaps are shown without exposure. sRGB encoding is done in
    /// the shader only when the surface format doesn't do it already (e.g. a WebGPU canvas).
    fn display_settings(&self, showing_heatmap: bool) -> [f32; 4] {
        let scale = if showing_heatmap {
            1.0
        } else {
            exposure_scale(self.ui_state.exposure_ev)
        };
        let encode_srgb = if self.config.format.is_srgb() { 0.0 } else { 1.0 };
        [scale, encode_srgb, 0.0, 0.0]
    }

    fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        if let Some(path) = self.pending_environment_change.take() {
            self.reload_environment_map(&path).unwrap_or_else(|err| {
                eprintln!("❌ Failed to apply environment '{}': {}", path, err)
            });
        }

        // Update FPS
        self.frame_count += 1;
        let elapsed = self.fps_timer.elapsed().as_secs_f32();
        if elapsed >= 1.0 {
            self.current_fps = self.frame_count as f32 / elapsed;
            self.frame_count = 0;
            self.fps_timer = Instant::now();

            let mode_name = if self.use_raytracing {
                "Raytracing"
            } else {
                "Normals"
            };
            self.window.set_title(&format!(
                "GPU Raytracer - {} - {:.1} FPS",
                mode_name, self.current_fps
            ));
        }

        // Update frame seed for temporal variation in random sampling
        self.scene_uniform.render_config[3] = self.accumulated_frames;

        // Trace the frame in bands (separate short submissions) before acquiring the
        // swapchain image, so we don't hold it during the slow part.
        self.trace_frame(if self.use_raytracing {
            RenderMode::PathTrace
        } else {
            RenderMode::Normals
        });

        let output = self.surface.get_current_texture()?;
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("render-encoder"),
            });

        // Temporal accumulation logic
        let bytes_per_pixel = 16u32; // 4 f32s per pixel
        let padded_bytes_per_row = self.padded_bytes_per_row();

        if self.camera_moved {
            // Clear accumulation buffer when camera moves or scene changes
            self.reset_accumulation_history();
            self.camera_moved = false;
        }

        // Run accumulation compute shader to blend current frame with history
        let padded_width_pixels = padded_bytes_per_row / bytes_per_pixel;
        let accumulation_uniform_data: [u32; 4] = [
            self.size.width,
            self.size.height,
            self.accumulated_frames,
            padded_width_pixels,
        ];
        self.queue.write_buffer(
            &self.accumulation_uniform_buffer,
            0,
            bytemuck::cast_slice(&accumulation_uniform_data),
        );

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("accumulation-pass"),
                timestamp_writes: None,
            });

            cpass.set_pipeline(&self.accumulation_pipeline);
            cpass.set_bind_group(0, &self.accumulation_bind_group, &[]);
            let workgroup_size = [8u32, 8u32];
            let dispatch_x = (self.size.width + workgroup_size[0] - 1).div_ceil(workgroup_size[0]);
            let dispatch_y = (self.size.height + workgroup_size[1] - 1).div_ceil(workgroup_size[1]);
            cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }

        self.accumulated_frames += 1;

        // Heatmap of the path tracing metrics, shown instead of the accumulated image. Only in
        // raytracing mode: the normals shader writes no metrics.
        let heatmap_metric = if self.use_raytracing {
            self.ui_state.heatmap
        } else {
            None
        };
        if heatmap_metric != self.last_heat_metric {
            self.last_heat_metric = heatmap_metric;
            self.heat_frames = 0; // a different statistic: start the running mean over
        }
        if let Some(metric) = heatmap_metric {
            self.raytracer
                .encode_heatmap(&self.queue, &mut encoder, metric, self.heat_frames);
            self.heat_frames += 1;
        }
        let display_buffer = if heatmap_metric.is_some() {
            self.raytracer.heatmap_image()
        } else {
            &self.accumulation_buffer
        };

        // Copy accumulated buffer to texture for display
        // Note: bytes_per_row must be a multiple of 256 (COPY_BYTES_PER_ROW_ALIGNMENT)
        encoder.copy_buffer_to_texture(
            wgpu::ImageCopyBuffer {
                buffer: display_buffer,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: None,
                },
            },
            wgpu::ImageCopyTexture {
                texture: &self.output_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.size.width,
                height: self.size.height,
                depth_or_array_layers: 1,
            },
        );

        // Build and prepare UI
        let full_output = self.build_ui();
        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: self.window.scale_factor() as f32,
        };

        // Update egui textures
        for (id, image_delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, image_delta);
        }

        // Update egui buffers
        self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );

        // Display settings for this frame (after build_ui, so slider changes apply at once).
        let display = self.display_settings(heatmap_metric.is_some());
        self.queue
            .write_buffer(&self.display_uniform, 0, bytemuck::cast_slice(&display));

        // Display on screen
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("display-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.display_pipeline);
            rpass.set_bind_group(0, &self.display_bind_group, &[]);
            rpass.draw(0..6, 0..1);

            // Render egui on top
            self.egui_renderer
                .render(&mut rpass, &paint_jobs, &screen_descriptor);
        }

        // Free egui textures
        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        Ok(())
    }
}

/// The camera's `look_direction` (the backward vector) for yaw and pitch in radians. Yaw 0
/// looks along -Z; positive yaw turns left (towards -X), positive pitch looks up. Spherical, so every pitch up to +-90 degrees
/// is reachable and `asin(-y)` recovers it.
fn backward_from_yaw_pitch(yaw: f64, pitch: f64) -> Vec3 {
    Vec3::new(yaw.sin() * pitch.cos(), -pitch.sin(), yaw.cos() * pitch.cos())
}

// Platform-specific entry points
#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<()> {
    use clap::Parser;

    /// Interactive GPU path tracer.
    #[derive(Debug, Parser)]
    #[command(version)]
    struct Cli {
        /// Render the meshes of this .glb file instead of the default scene. The scene
        /// editor is disabled for it.
        #[arg(long, value_name = "FILE")]
        scene: Option<String>,
    }

    pollster::block_on(run(Cli::parse().scene))
}

#[cfg(target_arch = "wasm32")]
fn main() {
    // On WASM, the real entry point is the start() function
    // This main() is just to satisfy the binary target requirement
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn start() {
    // Set up panic hook for better error messages in browser console
    console_error_panic_hook::set_once();

    // Initialize console logging
    console_log::init_with_level(log::Level::Info).expect("Could not initialize logger");

    log::info!("WASM module loaded, starting application...");

    // Spawn the async runtime
    wasm_bindgen_futures::spawn_local(async {
        log::info!("Async runtime started");
        match run(None).await {
            Ok(_) => log::info!("Application exited normally"),
            Err(e) => {
                log::error!("Application failed: {:?}", e);
                // Also try to show in a more visible way
                web_sys::window().and_then(|w| {
                    w.alert_with_message(&format!("Failed to start: {:?}", e))
                        .ok()
                });
            }
        }
    });
}

async fn run(scene_path: Option<String>) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    log::info!("Creating event loop...");

    let event_loop = EventLoop::new().context("Failed to create event loop")?;

    #[cfg(target_arch = "wasm32")]
    log::info!("Event loop created successfully");

    #[cfg(target_arch = "wasm32")]
    log::info!("Creating window...");

    let window = Arc::new(
        WindowBuilder::new()
            .with_title("GPU Raytracer - Drag mouse to rotate camera")
            .with_inner_size(winit::dpi::LogicalSize::new(800, 600))
            .with_visible(true)
            .build(&event_loop)?,
    );

    // Attach canvas to DOM for web
    #[cfg(target_arch = "wasm32")]
    {
        use winit::platform::web::WindowExtWebSys;

        if let Some(win) = web_sys::window() {
            if let Some(doc) = win.document() {
                if let Some(body) = doc.body() {
                    if let Some(canvas) = window.canvas() {
                        let canvas_elem: web_sys::HtmlCanvasElement = canvas;

                        // Style the canvas to fill the viewport
                        canvas_elem
                            .set_attribute("style", "width: 100%; height: 100%; display: block;")
                            .ok();

                        let device_pixel_ratio = win.device_pixel_ratio();
                        let width = win
                            .inner_width()
                            .ok()
                            .and_then(|v| v.as_f64())
                            .unwrap_or(800.0);
                        let height = win
                            .inner_height()
                            .ok()
                            .and_then(|v| v.as_f64())
                            .unwrap_or(600.0);

                        // Set canvas pixel size to match the viewport
                        canvas_elem.set_width((width * device_pixel_ratio).round() as u32);
                        canvas_elem.set_height((height * device_pixel_ratio).round() as u32);

                        let canvas_node: web_sys::Element = canvas_elem.clone().into();
                        body.append_child(&canvas_node).ok();

                        // Update winit's logical size so the camera aspect matches the viewport
                        let _ =
                            window.request_inner_size(winit::dpi::LogicalSize::new(width, height));
                    }
                }
            }
        }

        log::info!("Canvas attached to document body and resized to viewport");
    }

    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("Window created, initializing GPU...");

    #[cfg(target_arch = "wasm32")]
    log::info!("Window created, initializing GPU...");

    #[cfg(target_arch = "wasm32")]
    log::info!("Calling State::new()...");

    let mut state = State::new(window.clone(), scene_path)
        .await
        .context("Failed to create State")?;

    #[cfg(target_arch = "wasm32")]
    log::info!("State created successfully");

    #[cfg(not(target_arch = "wasm32"))]
    {
        eprintln!("GPU initialized, starting event loop...");
        eprintln!("Controls:");
        eprintln!("  - Click and drag to rotate camera");
        eprintln!("  - Press SPACE to toggle between raytracing and normals view");
    }

    #[cfg(target_arch = "wasm32")]
    {
        log::info!("GPU initialized, starting event loop...");
        log::info!("Controls:");
        log::info!("  - Click and drag to rotate camera");
        log::info!("  - Press SPACE to toggle between raytracing and normals view");
    }

    state.window.focus_window();
    state.window.request_redraw();

    #[cfg(target_arch = "wasm32")]
    {
        use winit::platform::web::WindowExtWebSys;
        if let Some(canvas) = state.window.canvas() {
            let width = canvas.width().max(1);
            let height = canvas.height().max(1);
            state.resize(winit::dpi::PhysicalSize::new(width, height));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let mut last_update = Instant::now();

    #[cfg(target_arch = "wasm32")]
    let mut last_update = web_time::Instant::now();

    event_loop.run(move |event, target| {
        match event {
            Event::WindowEvent {
                ref event,
                window_id,
            } if window_id == state.window.id() => {
                // Let egui handle the event first
                let event_response = state.egui_state.on_window_event(&state.window, event);

                // Skip input handling if egui consumed the event
                if event_response.consumed {
                    state.window.request_redraw();
                    return;
                }

                match event {
                    WindowEvent::CloseRequested => target.exit(),
                    WindowEvent::Resized(physical_size) => {
                        state.resize(*physical_size);
                    }
                    WindowEvent::KeyboardInput {
                        event: key_event, ..
                    } => {
                        #[allow(clippy::collapsible_if)]
                        if let winit::keyboard::PhysicalKey::Code(keycode) = key_event.physical_key
                        {
                            use winit::keyboard::KeyCode;
                            let idx = match keycode {
                                KeyCode::KeyW => Some(0),
                                KeyCode::KeyS => Some(1),
                                KeyCode::KeyA => Some(2),
                                KeyCode::KeyD => Some(3),
                                KeyCode::KeyE => Some(4),
                                KeyCode::KeyQ => Some(5),
                                _ => None,
                            };
                            if let Some(i) = idx {
                                state.move_keys[i] = key_event.state == ElementState::Pressed;
                            }
                        }
                        if key_event.state == ElementState::Pressed {
                            if let winit::keyboard::PhysicalKey::Code(keycode) =
                                key_event.physical_key
                            {
                                match keycode {
                                    winit::keyboard::KeyCode::Space => {
                                        state.use_raytracing = !state.use_raytracing;
                                        state.accumulated_frames = 0;
                                        state.scene_uniform.render_config[3] = 0;
                                        state.camera_moved = true;
                                        let mode = if state.use_raytracing {
                                            "Raytracing"
                                        } else {
                                            "Normals"
                                        };
                                        #[cfg(not(target_arch = "wasm32"))]
                                        eprintln!("Switched to {} mode", mode);
                                        #[cfg(target_arch = "wasm32")]
                                        log::info!("Switched to {} mode", mode);
                                    }
                                    winit::keyboard::KeyCode::Tab => {
                                        state.ui_state.show_ui = !state.ui_state.show_ui;
                                        let ui_status = if state.ui_state.show_ui {
                                            "shown"
                                        } else {
                                            "hidden"
                                        };
                                        #[cfg(not(target_arch = "wasm32"))]
                                        eprintln!("UI: {}", ui_status);
                                        #[cfg(target_arch = "wasm32")]
                                        log::info!("UI: {}", ui_status);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    WindowEvent::MouseInput {
                        state: button_state,
                        button,
                        ..
                    } => {
                        if *button == winit::event::MouseButton::Left {
                            state.mouse_pressed = *button_state == ElementState::Pressed;
                            #[cfg(not(target_arch = "wasm32"))]
                            eprintln!(
                                "Mouse button: {}",
                                if state.mouse_pressed {
                                    "PRESSED"
                                } else {
                                    "RELEASED"
                                }
                            );
                            if !state.mouse_pressed {
                                state.last_mouse_pos = None;
                            }
                        }
                    }
                    WindowEvent::CursorMoved { position, .. } => {
                        let current_pos = (position.x, position.y);

                        #[allow(clippy::collapsible_if)]
                        if state.mouse_pressed {
                            if let Some(last_pos) = state.last_mouse_pos {
                                let delta_x = current_pos.0 - last_pos.0;
                                let delta_y = current_pos.1 - last_pos.1;
                                state.handle_mouse_motion(delta_x, delta_y);
                            }
                        }

                        state.last_mouse_pos = Some(current_pos);
                    }
                    WindowEvent::Touch(touch) => {
                        // Handle touch events for mobile devices
                        match touch.phase {
                            TouchPhase::Started => {
                                state.mouse_pressed = true;
                                state.last_mouse_pos = Some((touch.location.x, touch.location.y));
                            }
                            TouchPhase::Moved => {
                                let current_pos = (touch.location.x, touch.location.y);
                                #[allow(clippy::collapsible_if)]
                                if state.mouse_pressed {
                                    if let Some(last_pos) = state.last_mouse_pos {
                                        let delta_x = current_pos.0 - last_pos.0;
                                        let delta_y = current_pos.1 - last_pos.1;
                                        state.handle_mouse_motion(delta_x, delta_y);
                                    }
                                }
                                state.last_mouse_pos = Some(current_pos);
                            }
                            TouchPhase::Ended | TouchPhase::Cancelled => {
                                state.mouse_pressed = false;
                                state.last_mouse_pos = None;
                            }
                        }
                    }
                    WindowEvent::RedrawRequested => {
                        // Update camera based on elapsed time
                        #[cfg(not(target_arch = "wasm32"))]
                        let now = Instant::now();
                        #[cfg(target_arch = "wasm32")]
                        let now = web_time::Instant::now();

                        let delta_time = (now - last_update).as_secs_f64();
                        last_update = now;

                        state.update_camera(delta_time);

                        match state.render() {
                            Ok(_) => {}
                            Err(wgpu::SurfaceError::Lost) => {
                                #[cfg(not(target_arch = "wasm32"))]
                                eprintln!("Surface lost, resizing...");
                                #[cfg(target_arch = "wasm32")]
                                log::warn!("Surface lost, resizing...");
                                state.resize(state.size);
                            }
                            Err(wgpu::SurfaceError::OutOfMemory) => {
                                #[cfg(not(target_arch = "wasm32"))]
                                eprintln!("Out of memory!");
                                #[cfg(target_arch = "wasm32")]
                                log::error!("Out of memory!");
                                target.exit();
                            }
                            Err(e) => {
                                #[cfg(not(target_arch = "wasm32"))]
                                eprintln!("Render error: {:?}", e);
                                #[cfg(target_arch = "wasm32")]
                                log::error!("Render error: {:?}", e);
                            }
                        }
                    }
                    _ => {}
                }
            }
            Event::AboutToWait => {
                state.window.request_redraw();
            }
            _ => {}
        }
    })?;

    Ok(())
}
