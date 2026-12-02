"""Simple sequential benchmark for a directory of JPG/PNG/WEBP images."""
import argparse
import csv
import statistics
import time
from pathlib import Path
import yaml
from PIL import Image
import onnxruntime as ort
from inference.pipeline import BeanVisionPipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="Folder containing sample images")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--output", default="benchmarks/results/benchmark.csv")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    cfg["models"] = {k: str((root / v).resolve()) for k, v in cfg["models"].items()}
    pipeline = BeanVisionPipeline(cfg, ort)
    paths = [p for p in Path(args.images).rglob("*") if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"}]
    if not paths:
        raise SystemExit("No supported images found.")
    rows = []
    for index, path in enumerate(paths):
        with Image.open(path) as im:
            image = im.convert("RGB")
        start = time.perf_counter()
        result = pipeline.predict(image)
        wall_ms = (time.perf_counter() - start) * 1000
        if index >= args.warmup:
            rows.append({
                "image": str(path), "beans": result["summary"]["beans_detected"],
                "wall_ms": round(wall_ms, 2),
                "segmentation_ms": result["inference"]["segmentation_ms"],
                "feature_ms": result["inference"]["feature_extraction_ms"],
                "classification_ms": result["inference"]["classification_ms"],
            })
        print(f"{index+1}/{len(paths)} {path.name}: {wall_ms:.1f} ms, {result['summary']['beans_detected']} beans")
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    values = [r["wall_ms"] for r in rows]
    if values:
        print(f"Measured images: {len(values)} | mean: {statistics.mean(values):.1f} ms | median: {statistics.median(values):.1f} ms")
    print(f"CSV saved: {output}")

if __name__ == "__main__":
    main()
