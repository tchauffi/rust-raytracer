#!/usr/bin/env python3
"""Compare the BVH and kD-tree on one scene from several camera angles.

Renders every camera with every acceleration structure using `gpu_raytracer`, then
writes to the output directory:

- `results.csv` and `summary.md`: per-ray traversal/intersection statistics, build and
  trace times, and the kD-tree / BVH ratio per camera;
- `<camera>_<accel>.png`: the render;
- `heatmaps/<camera>_<accel>_<metric>.png`: a heatmap of each per-pixel metric, and
  `heatmaps/<camera>_<metric>.png` with BVH (left) and kD-tree (right) side by side.

The heatmaps come from the metrics each render already collects (no extra renders). Both
structures' heatmaps for a camera and metric share one colour scale, so they can be
compared directly: black is 0, pale yellow is the scale's top (the 99.5th percentile of
both structures' pixels; brighter pixels clip). The scales are listed in `summary.md`.

Both structures trace the same camera rays with the same random seed; bounced paths can
diverge slightly where the two find a hit at a marginally different distance, so bounced
ray counts may differ by a tiny fraction. Per-ray numbers are what to compare.

    scripts/compare_accel.py                        # bathroom, 512 spp, 8 bounces, no sky
    scripts/compare_accel.py --cameras file window  # a subset of the cameras
    scripts/compare_accel.py --samples 16           # quick check
"""

import argparse
import csv
import os
import pty
import re
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "target" / "release" / "gpu_raytracer"

ACCELS = ["bvh", "kd-tree"]

# Camera position and target in the glTF file's own coordinates; None = the file's camera.
# These are for data/bathroom_extended.gltf (same geometry and camera as bathroom_core.gltf,
# which lacks the material extensions: clearcoat, transmission, IOR, emissive strength).
# The room spans x in [-2.5, 2.5], y in [0, 2.8], z in [-2.5, -0.2], with the window on
# the x = -2.55 wall (centred at y 1.4, z -1.4).
CAMERAS = {
    "file": None,
    "top": ((0.8, 2.4, -0.8), (0.0, 0.0, -1.6)),
    "window": ((2.35, 1.4, -1.4), (-2.55, 1.4, -1.4)),
}

STAT_PATTERNS = {
    "build_ms": r"scene built in ([\d.]+) ms",
    "trace_s": r"traced in ([\d.]+) s,",
}
RAY_PATTERN = (
    r"^{kind} rays: (\d+) traced; per ray: ([\d.]+) traversal steps, ([\d.]+) intersection tests"
)
COLUMNS = [
    "camera", "accel", "build_ms", "trace_s",
    "primary_rays", "primary_steps", "primary_isects",
    "bounce_rays", "bounce_steps", "bounce_isects",
]
# Columns compared between the structures in the summary (lower is better for all).
COMPARED = ["build_ms", "trace_s", "primary_steps", "primary_isects", "bounce_steps", "bounce_isects"]

# Heatmap metrics: name -> (index of the count, index of the ray count) in a `PixelMetrics`
# record (see `--metrics-out` in src/bin/gpu_raytracer.rs). Names match `--heatmap`.
METRICS = {
    "primary-traversal-steps": (0, 2),
    "primary-isect-checks": (1, 2),
    "bounce-traversal-steps": (3, 5),
    "bounce-isect-checks": (4, 5),
}
SCALE_PERCENTILE = 99.5
# The colormap of src/shaders/heatmap.wgsl (inferno-style, sRGB).
COLORMAP_STOPS = [
    (0.001, 0.000, 0.014),
    (0.122, 0.047, 0.283),
    (0.341, 0.062, 0.429),
    (0.576, 0.148, 0.404),
    (0.798, 0.239, 0.298),
    (0.969, 0.490, 0.082),
    (0.988, 1.000, 0.645),
]
SIDE_BY_SIDE_GAP = 16  # pixels of white between the two heatmaps


def colormap_lut() -> list[bytes]:
    """256 RGB entries sampled from COLORMAP_STOPS."""
    lut = []
    segments = len(COLORMAP_STOPS) - 1
    for i in range(256):
        scaled = i / 255 * segments
        lo = min(int(scaled), segments - 1)
        f = scaled - lo
        a, b = COLORMAP_STOPS[lo], COLORMAP_STOPS[lo + 1]
        lut.append(bytes(round(255 * (x + (y - x) * f)) for x, y in zip(a, b)))
    return lut


LUT = colormap_lut()


def write_png(path: Path, width: int, height: int, rgb: bytes) -> None:
    """Writes 8-bit RGB pixels (rows top to bottom) as a PNG, using only the stdlib."""
    stride = width * 3
    raw = b"".join(b"\0" + rgb[y * stride : (y + 1) * stride] for y in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def ppm_to_png(ppm: bytes, png: Path) -> None:
    """Converts the renderer's ASCII PPM (P3) output to a PNG."""
    tokens = ppm.split()
    if tokens[0] != b"P3":
        raise ValueError("expected an ASCII PPM (P3)")
    width, height = int(tokens[1]), int(tokens[2])
    write_png(png, width, height, bytes(map(int, tokens[4 : 4 + width * height * 3])))


def read_metrics(path: Path) -> tuple[int, int, list[tuple[int, ...]]]:
    """Reads a `--metrics-out` file: (width, height, one 6-tuple of u32 per pixel)."""
    data = path.read_bytes()
    if data[:4] != b"PXM1":
        raise ValueError(f"{path}: not a gpu_raytracer metrics file")
    width, height = struct.unpack_from("<II", data, 4)
    return width, height, list(struct.iter_unpack("<6I", data[12:]))


def per_ray(pixels: list[tuple[int, ...]], metric: str) -> list[float]:
    count, rays = METRICS[metric]
    return [p[count] / p[rays] if p[rays] else 0.0 for p in pixels]


def percentile(values: list[float], pct: float) -> float:
    """`pct` percentile of the non-zero values (0 if there are none)."""
    nonzero = sorted(v for v in values if v > 0.0)
    if not nonzero:
        return 0.0
    return nonzero[min(len(nonzero) - 1, int(len(nonzero) * pct / 100))]


def colorize(values: list[float], scale: float) -> bytes:
    if scale <= 0.0:
        return LUT[0] * len(values)
    k = 255 / scale
    return b"".join(LUT[min(255, int(v * k))] for v in values)


def parse_stats(log: str) -> dict:
    stats = {}
    for key, pattern in STAT_PATTERNS.items():
        match = re.search(pattern, log)
        if not match:
            raise ValueError(f"no '{key}' in renderer output")
        stats[key] = float(match.group(1))
    for kind, prefix in [("primary", "primary"), ("bounced", "bounce")]:
        match = re.search(RAY_PATTERN.format(kind=kind), log, re.MULTILINE)
        if not match:
            raise ValueError(f"no {kind} ray statistics in renderer output")
        stats[f"{prefix}_rays"] = int(match.group(1))
        stats[f"{prefix}_steps"] = float(match.group(2))
        stats[f"{prefix}_isects"] = float(match.group(3))
    return stats


ANSI_ESCAPE = re.compile(rb"\x1b\[[0-9;]*[A-Za-z]")


def clean_log(raw: bytes) -> str:
    """The renderer's stderr without progress-bar redraws: per line, only the text after
    the last carriage return, with terminal escapes removed."""
    lines = raw.replace(b"\r\n", b"\n").split(b"\n")
    return "\n".join(
        ANSI_ESCAPE.sub(b"", line.rsplit(b"\r", 1)[-1]).decode(errors="replace") for line in lines
    )


def run_streaming(cmd: list[str], stdout_path: Path) -> tuple[int, bytes]:
    """Runs `cmd` with stdout going to `stdout_path` and stderr shown live on ours, and
    also returned. When our stderr is a terminal the child gets a pseudo-terminal, so it
    keeps drawing its progress bar."""
    if sys.stderr.isatty():
        read_fd, child_fd = pty.openpty()
    else:
        read_fd, child_fd = os.pipe()
    captured = []
    with open(stdout_path, "wb") as stdout:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=stdout, stderr=child_fd)
        os.close(child_fd)
        while True:
            try:
                data = os.read(read_fd, 4096)
            except OSError:  # EIO: the pty's other side closed
                break
            if not data:
                break
            sys.stderr.buffer.write(data)
            sys.stderr.buffer.flush()
            captured.append(data)
        os.close(read_fd)
        returncode = proc.wait()
    return returncode, b"".join(captured)


def render(args, camera, accel: str, out_png: Path, metrics_out: Path) -> str:
    """Runs one render (its output shown live), writes its PNG and raw metrics, returns
    the renderer's stderr."""
    cmd = [
        str(BINARY),
        "--scene", str(args.scene),
        "--accel", accel,
        "--samples", str(args.samples),
        "--bounces", str(args.bounces),
        "--metrics-out", str(metrics_out),
        "--exposure", str(0.75)
    ]
    if not args.sky:
        cmd.append("--no-sky")
    if camera is not None:
        position, target = camera
        cmd += ["--camera-position", ",".join(map(str, position)),
                "--camera-target", ",".join(map(str, target)),
                "--camera-fov", str(args.fov)]
    print("$ " + " ".join(cmd), flush=True)
    ppm_path = out_png.with_suffix(".ppm")
    returncode, raw_log = run_streaming(cmd, ppm_path)
    log = clean_log(raw_log)
    if returncode != 0:
        raise RuntimeError(f"gpu_raytracer exited with status {returncode}")
    ppm_to_png(ppm_path.read_bytes(), out_png)
    ppm_path.unlink()
    return log


def write_heatmaps(out: Path, camera: str, metrics_files: dict[str, Path]) -> dict[str, float]:
    """Writes the heatmaps of one camera; returns the colour scale's top per metric."""
    heat_dir = out / "heatmaps"
    heat_dir.mkdir(exist_ok=True)
    loaded = {accel: read_metrics(path) for accel, path in metrics_files.items()}
    width, height, _ = next(iter(loaded.values()))
    scales = {}
    for metric in METRICS:
        values = {accel: per_ray(pixels, metric) for accel, (_, _, pixels) in loaded.items()}
        scale = percentile([v for vs in values.values() for v in vs], SCALE_PERCENTILE)
        scales[metric] = scale
        images = {}
        for accel in ACCELS:
            if accel not in values:
                continue
            images[accel] = colorize(values[accel], scale)
            write_png(heat_dir / f"{camera}_{accel}_{metric}.png", width, height, images[accel])
        if all(a in images for a in ACCELS):
            gap = b"\xff" * (SIDE_BY_SIDE_GAP * 3)
            stride = width * 3
            rows = (
                images[ACCELS[0]][y * stride : (y + 1) * stride]
                + gap
                + images[ACCELS[1]][y * stride : (y + 1) * stride]
                for y in range(height)
            )
            write_png(heat_dir / f"{camera}_{metric}.png",
                      2 * width + SIDE_BY_SIDE_GAP, height, b"".join(rows))
    return scales


def fmt(value) -> str:
    return f"{value:.3g}" if isinstance(value, float) else str(value)


def write_summary(rows: list[dict], scales: dict[str, dict[str, float]], path: Path, args) -> str:
    lines = [
        f"# BVH vs kD-tree: {args.scene.name}",
        "",
        f"{args.samples} spp, {args.bounces} bounces, sky {'on' if args.sky else 'off'}. "
        "Steps/isects are per ray; ratio is kD-tree / BVH (< 1: kD-tree is better).",
        "",
        "| camera | accel | " + " | ".join(COMPARED) + " |",
        "|---|---|" + "---:|" * len(COMPARED),
    ]
    by_camera: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_camera.setdefault(row["camera"], {})[row["accel"]] = row
    for camera, accels in by_camera.items():
        for accel in ACCELS:
            if accel in accels:
                row = accels[accel]
                lines.append(f"| {camera} | {accel} | " + " | ".join(fmt(row[c]) for c in COMPARED) + " |")
        if all(a in accels for a in ACCELS):
            bvh, kd = accels["bvh"], accels["kd-tree"]
            ratios = [kd[c] / bvh[c] if bvh[c] else float("nan") for c in COMPARED]
            lines.append(f"| {camera} | **ratio** | " + " | ".join(f"**{r:.2f}**" for r in ratios) + " |")

    lines += [
        "",
        "## Heatmap scales",
        "",
        f"Top of each heatmap's colour scale (per ray, {SCALE_PERCENTILE}th percentile of both "
        "structures' pixels); the BVH and kD-tree heatmaps of a camera share it.",
        "",
        "| camera | " + " | ".join(METRICS) + " |",
        "|---|" + "---:|" * len(METRICS),
    ]
    for camera, metric_scales in scales.items():
        lines.append(f"| {camera} | " + " | ".join(fmt(metric_scales[m]) for m in METRICS) + " |")

    text = "\n".join(lines) + "\n"
    path.write_text(text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, default=Path("data/bathroom_extended.gltf"))
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--bounces", type=int, default=7)
    parser.add_argument("--sky", action="store_true", help="keep the environment map (off by default)")
    parser.add_argument("--fov", type=float, default=55.0, help="vertical FOV of the custom cameras")
    parser.add_argument("--cameras", nargs="+", choices=list(CAMERAS), default=list(CAMERAS))
    parser.add_argument("--keep-metrics", action="store_true",
                        help="keep the raw per-pixel metrics files (*.pxm, ~46 MB each at 1600x1200)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default: out/accel_compare/<timestamp>)")
    args = parser.parse_args()

    out = args.out or ROOT / "out" / "accel_compare" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run(["cargo", "build", "--release", "--bin", "gpu_raytracer"], cwd=ROOT, check=True)

    rows = []
    scales = {}
    total = len(args.cameras) * len(ACCELS)
    index = 0
    for camera_name in args.cameras:
        camera = CAMERAS[camera_name]
        metrics_files = {}
        for accel in ACCELS:
            index += 1
            stem = f"{camera_name}_{accel}"
            print(f"\n=== [{index}/{total}] {camera_name} / {accel} ===", flush=True)
            metrics_files[accel] = out / f"{stem}.pxm"
            log = render(args, camera, accel, out / f"{stem}.png", metrics_files[accel])
            (out / f"{stem}.log").write_text(log)
            stats = parse_stats(log)
            rows.append({"camera": camera_name, "accel": accel, **stats})
        print(f"\n=== heatmaps for {camera_name} ===", flush=True)
        scales[camera_name] = write_heatmaps(out, camera_name, metrics_files)
        if not args.keep_metrics:
            for path in metrics_files.values():
                path.unlink()

    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print()
    print(write_summary(rows, scales, out / "summary.md", args))
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
