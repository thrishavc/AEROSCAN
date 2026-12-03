
from pathlib import Path
import time
import csv
import statistics
import torch
from ultralytics import YOLO

# Paths
ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "AEROSCAN_test_images"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "results" / "metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "Baseline": MODEL_DIR / "baseline.pt",
    "Optimised": MODEL_DIR / "optimised.pt",
}

# Collect the same images for both models
image_paths = sorted([
    p for p in IMAGE_DIR.rglob("*")
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
])

if not image_paths:
    raise RuntimeError(f"No images found in {IMAGE_DIR}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. Check your NVIDIA GPU setup.")

device = 0
IMG_SIZE = 640
WARMUP_RUNS = 5
MEASURED_RUNS = 50

print(f"Images found: {len(image_paths)}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Image size: {IMG_SIZE} x {IMG_SIZE}")
print(f"Measured runs per model: {MEASURED_RUNS}")

results = []

for model_name, model_path in MODELS.items():
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"\nBenchmarking {model_name}...")
    model = YOLO(str(model_path))

    # Warm-up
    for i in range(WARMUP_RUNS):
        image = str(image_paths[i % len(image_paths)])
        model.predict(
            source=image,
            imgsz=IMG_SIZE,
            device=device,
            verbose=False
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Timed single-image predictions
    latencies = []

    for i in range(MEASURED_RUNS):
        image = str(image_paths[i % len(image_paths)])

        torch.cuda.synchronize()
        start = time.perf_counter()

        model.predict(
            source=image,
            imgsz=IMG_SIZE,
            device=device,
            verbose=False
        )

        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

    avg_ms = statistics.mean(latencies)
    median_ms = statistics.median(latencies)
    p95_ms = sorted(latencies)[int(0.95 * (len(latencies) - 1))]
    fps = 1000 / avg_ms

    peak_allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)

    row = {
        "Model": model_name,
        "Images": len(image_paths),
        "Measured Runs": MEASURED_RUNS,
        "Average Latency (ms)": round(avg_ms, 2),
        "Median Latency (ms)": round(median_ms, 2),
        "P95 Latency (ms)": round(p95_ms, 2),
        "Throughput (FPS)": round(fps, 2),
        "Peak Allocated VRAM (MB)": round(peak_allocated, 2),
        "Peak Reserved VRAM (MB)": round(peak_reserved, 2),
    }

    results.append(row)

    print("\nResults:")
    for key, value in row.items():
        print(f"{key}: {value}")

    del model
    torch.cuda.empty_cache()

# Save CSV
csv_path = OUTPUT_DIR / "local_rtx2050_benchmark.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"\nBenchmark saved to: {csv_path}")
