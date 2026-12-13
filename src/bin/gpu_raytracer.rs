use std::io::IsTerminal;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use clap::{Parser, ValueEnum};
use rust_raytracer::accel::AccelKind;
use rust_raytracer::gpu_scene::PixelMetrics;
use rust_raytracer::heatmap::HeatmapMetric;
use rust_raytracer::mesh::{GltfCamera, Mesh};
use rust_raytracer::vec3::Vec3;
use rust_raytracer::raytracer_core::{
    DefaultScene, GpuSceneData, Raytracer, Readback, RenderMode,
    RenderSettings, TraceSchedule, load_environment_rgb, request_device,
};
use rust_raytracer::tonemap::{exposure_scale, linear_to_srgb};

// Same default environment map as the live raytracer
const ENV_MAP_PATH: &str = "data/rogland_sunset_4k.exr";

/// Offline GPU path tracer. Writes the rendered image to stdout as a PPM
/// (redirect it to a file); statistics are printed to stderr.
#[derive(Debug, Parser)]
#[command(version)]
struct Cli {
    /// Render the meshes of this .glb file instead of the default scene
    #[arg(long, value_name = "FILE")]
    scene: Option<String>,

    /// Write a heatmap of a per-pixel statistic to stdout instead of the rendered image
    #[arg(long, value_enum, value_name = "METRIC")]
    heatmap: Option<HeatmapMetric>,

    /// Acceleration structure to trace with
    #[arg(long, value_enum, value_name = "KIND", default_value_t = AccelKind::default())]
    accel: AccelKind,

    /// Samples per pixel (lower it for slow acceleration structures, or the GPU driver may
    /// kill the long-running dispatch)
    #[arg(long, value_name = "N", default_value_t = 256)]
    samples: u32,

    /// Maximum path segments traced per sample. Light seen through glass or water needs
    /// more (camera -> water -> floor -> water -> light is 4)
    #[arg(long, value_name = "N", default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    bounces: u32,

    /// Exposure in stops (EV); values still above 1 afterwards clip
    #[arg(
        long,
        value_name = "EV",
        default_value_t = 0.0,
        allow_hyphen_values = true
    )]
    exposure: f32,

    /// Disable the environment map (sky): it emits no light and the background is black, so
    /// only the scene's emissive surfaces light it
    #[arg(long)]
    no_sky: bool,

    /// Place the camera here instead of using the file's camera (needs --scene and
    /// --camera-target; in the file's own coordinates, before it is recentered)
    #[arg(long, value_name = "X,Y,Z", value_parser = parse_vec3, allow_hyphen_values = true,
          requires_all = ["scene", "camera_target"])]
    camera_position: Option<Vec3>,

    /// Point the camera at this point (with --camera-position)
    #[arg(long, value_name = "X,Y,Z", value_parser = parse_vec3, allow_hyphen_values = true,
          requires = "camera_position")]
    camera_target: Option<Vec3>,

    /// Vertical field of view of the --camera-position camera, in degrees
    #[arg(long, value_name = "DEGREES", default_value_t = 55.0)]
    camera_fov: f64,

    /// Also write the raw per-pixel metrics to this file: the ASCII magic `PXM1`, then
    /// width and height as little-endian u32, then per pixel (rows top to bottom, like the
    /// image) the six u32 fields of `PixelMetrics`, summed over all samples
    #[arg(long, value_name = "FILE")]
    metrics_out: Option<std::path::PathBuf>,
}

/// Writes `pixels` (rows `padded_width` apart, bottom row first) in the `--metrics-out`
/// format.
fn write_metrics(
    path: &std::path::Path,
    pixels: &[PixelMetrics],
    width: u32,
    height: u32,
    padded_width: u32,
) -> Result<()> {
    let mut out = Vec::with_capacity(12 + (width * height) as usize * 24);
    out.extend_from_slice(b"PXM1");
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    for j in (0..height).rev() {
        let row = (j * padded_width) as usize;
        for p in &pixels[row..row + width as usize] {
            for field in bytemuck::cast_ref::<PixelMetrics, [u32; 6]>(p) {
                out.extend_from_slice(&field.to_le_bytes());
            }
        }
    }
    std::fs::write(path, out).with_context(|| format!("failed to write {}", path.display()))
}

/// Parses `X,Y,Z`.
fn parse_vec3(value: &str) -> Result<Vec3, String> {
    let parts: Vec<f64> = value
        .split(',')
        .map(|part| part.trim().parse::<f64>().map_err(|err| format!("'{part}': {err}")))
        .collect::<Result<_, _>>()?;
    match parts[..] {
        [x, y, z] => Ok(Vec3::new(x, y, z)),
        _ => Err(format!("expected X,Y,Z, got {} values", parts.len())),
    }
}

impl Cli {
    /// The camera given with --camera-position / --camera-target, if any.
    fn camera(&self) -> Option<GltfCamera> {
        let (position, target) = (self.camera_position?, self.camera_target?);
        Some(GltfCamera {
            position,
            forward: (target - position).normalize(),
            up: Vec3::new(0.0, 1.0, 0.0),
            yfov_degrees: Some(self.camera_fov),
        })
    }
}

/// The metric's command-line name, e.g. `traversal-steps`.
fn metric_name(metric: HeatmapMetric) -> String {
    metric
        .to_possible_value()
        .map(|value| value.get_name().to_string())
        .unwrap_or_default()
}

/// A one-line progress display on stderr (percentage, elapsed, estimated time left),
/// redrawn at most ten times a second. Silent when stderr is not a terminal, so logs and
/// redirected output stay clean.
struct Progress {
    started: Instant,
    last_draw: Option<Instant>,
    enabled: bool,
}

impl Progress {
    fn new() -> Self {
        Progress {
            started: Instant::now(),
            last_draw: None,
            enabled: std::io::stderr().is_terminal(),
        }
    }

    fn update(&mut self, fraction: f64) {
        let now = Instant::now();
        let due = self
            .last_draw
            .is_none_or(|last| now - last >= Duration::from_millis(100));
        if !self.enabled || !(due || fraction >= 1.0) {
            return;
        }
        self.last_draw = Some(now);
        let elapsed = self.started.elapsed().as_secs_f64();
        let remaining = if fraction > 0.0 {
            format!(
                "~{} left",
                format_seconds(elapsed * (1.0 - fraction) / fraction)
            )
        } else {
            "estimating".to_string()
        };
        const WIDTH: usize = 30;
        let filled = ((fraction * WIDTH as f64) as usize).min(WIDTH);
        eprint!(
            "\r\x1b[2Ktracing [{}{}] {:5.1}%  {} elapsed, {}",
            "#".repeat(filled),
            "-".repeat(WIDTH - filled),
            fraction * 100.0,
            format_seconds(elapsed),
            remaining
        );
    }

    fn finish(&self) {
        if self.enabled {
            eprintln!(
                "\r\x1b[2Ktraced in {}",
                format_seconds(self.started.elapsed().as_secs_f64())
            );
        }
    }
}

/// `75` -> `1m15s`, `9.3` -> `9.3s`.
fn format_seconds(seconds: f64) -> String {
    if seconds < 60.0 {
        format!("{seconds:.1}s")
    } else {
        let total = seconds.round() as u64;
        format!("{}m{:02}s", total / 60, total % 60)
    }
}

fn main() -> Result<()> {
    pollster::block_on(run(Cli::parse()))
}

/// Image-wide totals for one kind of ray (primary or bounced), summed over the per-pixel
/// `PixelMetrics` read back from the GPU.
#[derive(Debug, Default)]
struct RayStats {
    /// Rays traced.
    rays: u64,
    /// Acceleration structure nodes visited, over all these rays.
    traversal_steps: u64,
    /// Ray-primitive intersection tests, over all these rays.
    isect_checks: u64,
}

impl RayStats {
    fn add(&mut self, rays: u32, traversal_steps: u32, isect_checks: u32) {
        self.rays += rays as u64;
        self.traversal_steps += traversal_steps as u64;
        self.isect_checks += isect_checks as u64;
    }

    /// `total` averaged over the rays (0 if none were traced).
    fn per_ray(&self, total: u64) -> f64 {
        if self.rays == 0 {
            0.0
        } else {
            total as f64 / self.rays as f64
        }
    }

    fn report(&self, kind: &str) {
        eprintln!(
            "{kind} rays: {} traced; per ray: {:.1} traversal steps, {:.1} intersection tests",
            self.rays,
            self.per_ray(self.traversal_steps),
            self.per_ray(self.isect_checks)
        );
    }
}

/// Primary (camera) and bounced ray statistics of a render.
fn ray_stats(pixels: &[PixelMetrics]) -> (RayStats, RayStats) {
    let (mut primary, mut bounced) = (RayStats::default(), RayStats::default());
    for p in pixels {
        primary.add(p.primary_rays, p.primary_traversal_steps, p.primary_isect_checks);
        bounced.add(p.bounce_rays, p.bounce_traversal_steps, p.bounce_isect_checks);
    }
    (primary, bounced)
}

async fn run(options: Cli) -> Result<()> {
    let width: u32 = 1600;
    let height: u32 = 1200;

    // The same default scene as the live renderer (or a glb file), rendered at higher quality.
    let scene = match &options.scene {
        Some(path) => DefaultScene::from_glb_with_camera(width, height, path, options.camera())?,
        None => {
            let original_bunny =
                Mesh::from_obj_file("data/bunny.obj", DefaultScene::bunny_material())
                    .map_err(|err| anyhow!("failed to load bunny OBJ: {err}"))?;
            DefaultScene::new(width, height, original_bunny)
        }
    };
    let build_started = Instant::now();
    let mut scene_data = GpuSceneData::new(
        &scene,
        width,
        height,
        RenderSettings {
            samples_per_pixel: options.samples,
            max_bounces: options.bounces,
        },
        options.accel,
    );
    let build_seconds = build_started.elapsed().as_secs_f64();
    if options.no_sky {
        scene_data.uniform.ambient_color[3] = 0.0; // environment strength
    }
    eprintln!(
        "acceleration structure: {} ({} primitives), scene built in {:.1} ms",
        options.accel.label(),
        scene_data.uniform.resolution[2],
        build_seconds * 1e3
    );

    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .context("failed to find GPU adapter")?;

    let (device, queue) = request_device(&adapter, "gpu-raytracer-device").await?;

    // Full-resolution environment map (the live renderer downsamples for speed).
    // With --no-sky the map is never sampled at full strength; skip loading the large EXR.
    let (env_width, env_height, env_rgb) = if options.no_sky {
        (1, 1, vec![0u8; 3])
    } else {
        load_environment_rgb(ENV_MAP_PATH, None)?
    };
    let raytracer = Raytracer::new(
        &device,
        &queue,
        &scene_data,
        width,
        height,
        (env_width, env_height, &env_rgb),
    );
    let padded_width = raytracer.padded_width();

    // The outputs are STORAGE buffers and cannot be mapped for reading, so each is copied
    // into a staging buffer. With --heatmap the shared GPU pass colours the metrics into an
    // image with the same layout as the render; its colour scale is copied out to report it.
    let image_readback = Readback::new(&device, "image-readback", raytracer.image_size());
    let metrics_readback = Readback::new(&device, "metrics-readback", raytracer.metrics_size());
    let max_readback = Readback::new(&device, "heatmap-max-readback", 4);

    // Trace as many short GPU jobs (bands of rows x chunks of samples, one submission
    // each) rather than one dispatch with every sample of every pixel: on a complex scene
    // that dispatch outlasts the driver's timeout, and either way it starves the desktop.
    let mut schedule = TraceSchedule::new();
    let mut progress = Progress::new();
    let trace_started = Instant::now();
    raytracer.trace_in_bands_with_progress(
        &device,
        &queue,
        &mut scene_data.uniform,
        RenderMode::PathTrace,
        &mut schedule,
        |fraction| progress.update(fraction),
    );
    let trace_seconds = trace_started.elapsed().as_secs_f64();
    progress.finish();
    eprintln!(
        "traced in {:.3} s, {} GPU jobs, longest {:.1} ms",
        trace_seconds,
        schedule.jobs,
        schedule.longest_job_seconds * 1e3
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("raytracer-encoder"),
    });
    match options.heatmap {
        Some(metric) => {
            raytracer.encode_heatmap(&queue, &mut encoder, metric, 0);
            max_readback.copy_from(&mut encoder, raytracer.heatmap_max());
            image_readback.copy_from(&mut encoder, raytracer.heatmap_image());
        }
        None => image_readback.copy_from(&mut encoder, raytracer.image()),
    }
    metrics_readback.copy_from(&mut encoder, raytracer.metrics());
    queue.submit(Some(encoder.finish()));

    if let Some(metric) = options.heatmap {
        let max: Vec<f32> = max_readback.read(&device)?;
        eprintln!(
            "heatmap '{}': 0 (dark) to {:.2} (bright)",
            metric_name(metric),
            max[0]
        );
    }

    let per_pixel_metrics: Vec<PixelMetrics> = metrics_readback.read(&device)?;
    let (primary, bounced) = ray_stats(&per_pixel_metrics);
    primary.report("primary");
    bounced.report("bounced");
    if let Some(path) = &options.metrics_out {
        write_metrics(path, &per_pixel_metrics, width, height, padded_width)?;
    }

    // The image readback holds either the render (linear HDR: exposed and sRGB-encoded
    // here, clipping above 1) or, with --heatmap, the heatmap image (linear colours that are
    // only sRGB-encoded).
    {
        let pixels: Vec<f32> = image_readback.read(&device)?;
        let scale = match options.heatmap {
            Some(_) => 1.0,
            None => exposure_scale(options.exposure),
        };
        let encode = |linear: f32| (255.0 * linear_to_srgb(linear * scale) + 0.5) as u8;

        println!("P3");
        println!("{} {}", width, height);
        println!("255");

        for j in (0..height).rev() {
            for i in 0..width {
                let idx = ((j * padded_width) + i) as usize * 4;
                let r_linear = pixels[idx];
                let g_linear = pixels[idx + 1];
                let b_linear = pixels[idx + 2];

                let (ir, ig, ib) = (encode(r_linear), encode(g_linear), encode(b_linear));

                println!("{} {} {}", ir, ig, ib);
            }
        }
    }

    Ok(())
}
