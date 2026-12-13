//! GPU heatmap of the per-pixel metrics (`PixelMetrics`) written by the path tracer,
//! shared by the offline and live renderers.
//!
//! A [`HeatmapPass`] reads the metrics buffer, averages the chosen statistic over frames,
//! scales it by the image-wide maximum (found on the GPU, so no readback) and colours it.
//! The result lands in [`HeatmapPass::image`], which has the same layout as the path
//! tracer's image buffer, so anything that can display or save that can show the heatmap.

use wgpu::util::DeviceExt;

use crate::raytracer_core::{IMAGE_BYTES_PER_PIXEL, padded_width};

/// Source of the heatmap compute shader (with the shared `PixelMetrics` declaration prepended).
pub const HEATMAP_SHADER: &str = concat!(
    include_str!("shaders/pixel_metrics.wgsl"),
    include_str!("shaders/heatmap.wgsl")
);

/// A per-pixel statistic that can be visualised as a heatmap.
///
/// The discriminants are the metric ids in `shaders/heatmap.wgsl`; keep them in sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_arch = "wasm32"), derive(clap::ValueEnum))]
pub enum HeatmapMetric {
    /// Acceleration structure nodes visited per primary (camera) ray
    PrimaryTraversalSteps = 0,
    /// Ray-primitive intersection tests per primary (camera) ray
    PrimaryIsectChecks = 1,
    /// Acceleration structure nodes visited per bounced ray
    BounceTraversalSteps = 2,
    /// Ray-primitive intersection tests per bounced ray
    BounceIsectChecks = 3,
}

impl HeatmapMetric {
    pub const ALL: [HeatmapMetric; 4] = [
        Self::PrimaryTraversalSteps,
        Self::PrimaryIsectChecks,
        Self::BounceTraversalSteps,
        Self::BounceIsectChecks,
    ];

    /// Human-readable name, for UI.
    pub fn label(self) -> &'static str {
        match self {
            Self::PrimaryTraversalSteps => "Traversal steps per primary ray",
            Self::PrimaryIsectChecks => "Intersection tests per primary ray",
            Self::BounceTraversalSteps => "Traversal steps per bounced ray",
            Self::BounceIsectChecks => "Intersection tests per bounced ray",
        }
    }
}

/// Size of `HeatInfo` in `heatmap.wgsl`: two `vec4<u32>`.
const UNIFORM_SIZE: u64 = 32;

/// The heatmap compute pipelines plus the buffers that depend on the image size.
pub struct HeatmapPass {
    bind_group_layout: wgpu::BindGroupLayout,
    reduce_pipeline: wgpu::ComputePipeline,
    colorize_pipeline: wgpu::ComputePipeline,
    uniform: wgpu::Buffer,
    accum: wgpu::Buffer,
    max: wgpu::Buffer,
    image: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    padded_width: u32,
    image_size: u64,
}

impl HeatmapPass {
    /// `metrics` is the per-pixel metrics buffer the path tracer writes
    /// (see [`crate::raytracer_core::OutputBuffers`]).
    pub fn new(device: &wgpu::Device, metrics: &wgpu::Buffer, width: u32, height: u32) -> Self {
        let bind_group_layout = Self::create_bind_group_layout(device);

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("heatmap-shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(HEATMAP_SHADER)),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("heatmap-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = |label: &str, entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point,
            })
        };
        let reduce_pipeline = pipeline("heatmap-reduce-pipeline", "reduce_max");
        let colorize_pipeline = pipeline("heatmap-colorize-pipeline", "colorize");

        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("heatmap-uniform"),
            contents: &[0u8; UNIFORM_SIZE as usize],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let max = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("heatmap-max"),
            size: 4,
            // COPY_DST to zero it each frame, COPY_SRC so it can be read back.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let (accum, image, padded_width, image_size) =
            Self::create_sized_buffers(device, width, height);
        let bind_group = Self::create_bind_group(
            device,
            &bind_group_layout,
            &uniform,
            metrics,
            &accum,
            &max,
            &image,
        );

        HeatmapPass {
            bind_group_layout,
            reduce_pipeline,
            colorize_pipeline,
            uniform,
            accum,
            max,
            image,
            bind_group,
            padded_width,
            image_size,
        }
    }

    /// Recreates the size-dependent buffers. Call after the image (and so the metrics
    /// buffer) was recreated at a new size; the averaging history is lost, so pass
    /// `frames = 0` to the next [`Self::encode`].
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        metrics: &wgpu::Buffer,
        width: u32,
        height: u32,
    ) {
        let (accum, image, padded_width, image_size) =
            Self::create_sized_buffers(device, width, height);
        self.accum = accum;
        self.image = image;
        self.padded_width = padded_width;
        self.image_size = image_size;
        self.bind_group = Self::create_bind_group(
            device,
            &self.bind_group_layout,
            &self.uniform,
            metrics,
            &self.accum,
            &self.max,
            &self.image,
        );
    }

    /// The coloured heatmap: `vec4<f32>` per pixel in linear colour (apply gamma to view),
    /// laid out like the path tracer's image buffer.
    pub fn image(&self) -> &wgpu::Buffer {
        &self.image
    }

    pub fn image_size(&self) -> u64 {
        self.image_size
    }

    /// The image-wide maximum of the averaged metric, as one `f32` (4 bytes). Valid after
    /// the commands from [`Self::encode`] ran; copy it out to read it on the CPU.
    pub fn max_value(&self) -> &wgpu::Buffer {
        &self.max
    }

    /// Records the two heatmap dispatches. Run it after the path tracer pass of the same
    /// encoder. `frames` is how many frames were already averaged for this `metric`:
    /// pass 0 to start over (first frame, camera or scene change, new metric), then
    /// increase it by one per call.
    pub fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        metric: HeatmapMetric,
        frames: u32,
        width: u32,
        height: u32,
    ) {
        let info: [u32; 8] = [
            width,
            height,
            self.padded_width,
            metric as u32,
            frames,
            0,
            0,
            0,
        ];
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&info));
        encoder.clear_buffer(&self.max, 0, None);

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("heatmap-pass"),
            timestamp_writes: None,
        });
        let dispatch_x = width.div_ceil(8);
        let dispatch_y = height.div_ceil(8);
        cpass.set_bind_group(0, &self.bind_group, &[]);
        // Dispatches in one pass are ordered, so colorize sees the final maximum.
        cpass.set_pipeline(&self.reduce_pipeline);
        cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        cpass.set_pipeline(&self.colorize_pipeline);
        cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
    }

    fn create_sized_buffers(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Buffer, wgpu::Buffer, u32, u64) {
        let padded_width = padded_width(width);
        let pixels = padded_width as u64 * height as u64;
        let image_size = pixels * IMAGE_BYTES_PER_PIXEL as u64;
        let accum = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("heatmap-accum"),
            size: pixels * std::mem::size_of::<f32>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let image = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("heatmap-image"),
            size: image_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        (accum, image, padded_width, image_size)
    }

    fn create_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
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
            label: Some("heatmap-bind-layout"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Uniform), // HeatInfo
                buffer(1, read_only),                        // per-pixel metrics
                buffer(2, read_write),                       // running mean
                buffer(3, read_write),                       // maximum
                buffer(4, read_write),                       // coloured image
            ],
        })
    }

    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform: &wgpu::Buffer,
        metrics: &wgpu::Buffer,
        accum: &wgpu::Buffer,
        max: &wgpu::Buffer,
        image: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("heatmap-bind-group"),
            layout,
            entries: &[
                entry(0, uniform),
                entry(1, metrics),
                entry(2, accum),
                entry(3, max),
                entry(4, image),
            ],
        })
    }
}
