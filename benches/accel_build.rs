//! Construction time of the BVH and kD-tree builders.
//!
//! Only `AccelKind::build` is timed; scene loading and primitive generation happen once,
//! up front. Scenes from `data/` that are missing (or still Git LFS pointers) are skipped.
//!
//! Run with `cargo bench --bench accel_build`, or filter, e.g. `-- bunny`.

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rust_raytracer::accel::{AccelKind, BuildPrimitive};
use rust_raytracer::gpu_scene::build_primitives;
use rust_raytracer::material::Material;
use rust_raytracer::mesh::Mesh;
use rust_raytracer::raytracer_core::DefaultScene;
use rust_raytracer::vec3::Vec3;

const KINDS: [AccelKind; 2] = [AccelKind::Bvh, AccelKind::KdTree];

/// Scenes at or above this many primitives get fewer samples, so a run stays bounded.
const LARGE_SCENE: usize = 20_000;

/// `count` small random triangles scattered in a 100³ box, deterministic per `count`.
fn random_triangles(count: usize) -> Mesh {
    let mut rng = StdRng::seed_from_u64(count as u64);
    let point = |rng: &mut StdRng, scale: f64| {
        Vec3::new(
            rng.random_range(-scale..scale),
            rng.random_range(-scale..scale),
            rng.random_range(-scale..scale),
        )
    };
    let mut vertices = Vec::with_capacity(count * 3);
    for _ in 0..count {
        let center = point(&mut rng, 50.0);
        for _ in 0..3 {
            vertices.push(center + point(&mut rng, 0.5));
        }
    }
    let faces = (0..vertices.len()).collect();
    Mesh::new(
        vertices,
        faces,
        Vec::new(),
        Vec::new(),
        Material::new(Vec3::new(0.8, 0.8, 0.8), 0.5),
    )
}

fn load_scenes() -> Vec<(String, Vec<BuildPrimitive>)> {
    let mut scenes = Vec::new();
    for count in [8_000, 16_000, 32_000, 64_000, 128_000] {
        scenes.push((
            format!("random_{}k", count / 1000),
            build_primitives(&[random_triangles(count)], &[]),
        ));
    }

    let files: [(&str, fn() -> Result<Vec<Mesh>, Box<dyn std::error::Error>>); 3] = [
        ("bunny", || {
            Ok(vec![Mesh::from_obj_file(
                "data/bunny.obj",
                DefaultScene::bunny_material(),
            )?])
        }),
        ("cornell_caustic", || {
            Mesh::from_glb_file("data/cornell_caustic_extended.gltf")
        }),
        ("bathroom", || {
            Mesh::from_glb_file("data/bathroom_core.gltf")
        }),
    ];
    for (name, load) in files {
        match load() {
            Ok(meshes) => {
                let primitives = build_primitives(&meshes, &[]);
                if primitives.is_empty() {
                    eprintln!("skipping {name}: no primitives");
                } else {
                    scenes.push((name.to_string(), primitives));
                }
            }
            Err(err) => eprintln!("skipping {name}: {err}"),
        }
    }
    scenes
}

fn accel_build(c: &mut Criterion) {
    for (name, primitives) in load_scenes() {
        let mut group = c.benchmark_group(format!("accel_build/{name}"));
        group.throughput(Throughput::Elements(primitives.len() as u64));
        if primitives.len() >= LARGE_SCENE {
            group.sample_size(10);
            group.measurement_time(Duration::from_secs(50));
        }
        for kind in KINDS {
            group.bench_with_input(
                BenchmarkId::from_parameter(format!("{kind:?}")),
                &primitives,
                |b, primitives| b.iter(|| kind.build(black_box(primitives))),
            );
        }
        group.finish();
    }
}

criterion_group!(benches, accel_build);
criterion_main!(benches);
