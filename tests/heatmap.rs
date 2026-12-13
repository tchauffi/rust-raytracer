//! Runs the shared GPU heatmap pass on small, known per-pixel metrics and checks the
//! scale, the colours and the running mean over frames.
//!
//! Needs a Vulkan/Metal/DX12 adapter (a software one such as lavapipe is fine); the test
//! skips itself, with a message, when none is available.

use rust_raytracer::gpu_scene::PixelMetrics;
use rust_raytracer::heatmap::{HeatmapMetric, HeatmapPass};
use rust_raytracer::raytracer_core::padded_width;

const WIDTH: u32 = 16; // 16 px * 16 B = 256 B per row: already row-aligned, no padding
const HEIGHT: u32 = 4;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))?;
    pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("heatmap-test-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
        },
        None,
    ))
    .ok()
}

/// Copies `src` into a mappable buffer and returns its bytes.
fn read_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    size: u64,
) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-staging"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    queue.submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.expect("map failed"));
    device.poll(wgpu::Maintain::Wait);
    slice.get_mapped_range().to_vec()
}

fn pixels(device: &wgpu::Device, queue: &wgpu::Queue, heatmap: &HeatmapPass) -> Vec<[f32; 4]> {
    let bytes = read_buffer(device, queue, heatmap.image(), heatmap.image_size());
    bytemuck::cast_slice::<u8, [f32; 4]>(&bytes).to_vec()
}

fn max(device: &wgpu::Device, queue: &wgpu::Queue, heatmap: &HeatmapPass) -> f32 {
    let bytes = read_buffer(device, queue, heatmap.max_value(), 4);
    bytemuck::pod_read_unaligned(&bytes)
}

fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    heatmap: &HeatmapPass,
    metric: HeatmapMetric,
    frames: u32,
) {
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    heatmap.encode(queue, &mut encoder, metric, frames, WIDTH, HEIGHT);
    queue.submit(Some(encoder.finish()));
}

fn write_metrics(queue: &wgpu::Queue, buffer: &wgpu::Buffer, metrics: &[PixelMetrics]) {
    queue.write_buffer(buffer, 0, bytemuck::cast_slice(metrics));
}

/// Linear colour stored by the pass is the sRGB-decoded colormap colour (the display and
/// the PPM writer sRGB-encode it).
fn assert_color(actual: [f32; 4], expected_srgb: [f32; 3], what: &str) {
    let decode = |v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    for c in 0..3 {
        let expected = decode(expected_srgb[c]);
        assert!(
            (actual[c] - expected).abs() < 2e-3,
            "{what}: channel {c} was {}, expected {expected}",
            actual[c]
        );
    }
    assert_eq!(actual[3], 1.0, "{what}: alpha");
}

#[test]
fn heatmap_scale_colors_and_running_mean() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping heatmap test: no GPU adapter available");
        return;
    };
    assert_eq!(padded_width(WIDTH), WIDTH);
    let count = (WIDTH * HEIGHT) as usize;

    // Pixel i: one primary ray with i traversal steps (so i per primary ray); bounced rays
    // with 2i intersection tests over 2 rays, i per bounced ray (pixel 1: no bounced rays, to
    // check that the per-ray average does not divide by zero).
    let frame = |scale: u32| -> Vec<PixelMetrics> {
        (0..count as u32)
            .map(|i| PixelMetrics {
                primary_traversal_steps: i * scale,
                primary_rays: 1,
                bounce_isect_checks: 2 * i * scale,
                bounce_rays: if i == 1 { 0 } else { 2 },
                ..PixelMetrics::default()
            })
            .collect()
    };

    let metrics_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-metrics"),
        size: (count * std::mem::size_of::<PixelMetrics>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let heatmap = HeatmapPass::new(&device, &metrics_buffer, WIDTH, HEIGHT);

    // Frame 0: scaled by the maximum (63), darkest pixel at the dark end, brightest at the light end.
    write_metrics(&queue, &metrics_buffer, &frame(1));
    run(&device, &queue, &heatmap, HeatmapMetric::PrimaryTraversalSteps, 0);
    assert_eq!(max(&device, &queue, &heatmap), 63.0);
    let image = pixels(&device, &queue, &heatmap);
    assert_color(image[0], [0.001, 0.000, 0.014], "min of the colormap");
    assert_color(
        image[count - 1],
        [0.988, 1.000, 0.645],
        "max of the colormap",
    );

    // Frame 1 with doubled values: the running mean is 1.5x the first frame, so the maximum
    // is 94.5 and the brightest pixel is still at the light end.
    write_metrics(&queue, &metrics_buffer, &frame(2));
    run(&device, &queue, &heatmap, HeatmapMetric::PrimaryTraversalSteps, 1);
    assert_eq!(max(&device, &queue, &heatmap), 94.5);
    let image = pixels(&device, &queue, &heatmap);
    assert_color(
        image[count - 1],
        [0.988, 1.000, 0.645],
        "max after averaging",
    );

    // A different metric with frames = 0 starts over: intersection tests per bounced ray is i
    // for every pixel with 2 bounced rays (2i / 2), so the maximum is 63; pixel 1 has none
    // and is 0.
    write_metrics(&queue, &metrics_buffer, &frame(1));
    run(
        &device,
        &queue,
        &heatmap,
        HeatmapMetric::BounceIsectChecks,
        0,
    );
    assert_eq!(max(&device, &queue, &heatmap), 63.0);
    let image = pixels(&device, &queue, &heatmap);
    assert_color(image[1], [0.001, 0.000, 0.014], "no bounced rays");
    assert_color(image[count - 1], [0.988, 1.000, 0.645], "max per-ray ratio");

    // Colours in between are strictly brighter than the dark end.
    assert!(image[count / 2][0] > image[0][0]);
}
