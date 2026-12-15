#!/usr/bin/env python3
"""Minimal local Jeveration (MLX) text-to-image CLI demo."""
import argparse
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "jeveration-mlx-port"))

from jeveration.mlx_pipeline import MLXPipeline


def main():
    p = argparse.ArgumentParser(description="Generate a 512x512 image in one forward pass with Jeveration (MLX).")
    p.add_argument("prompt", help="Text prompt to generate")
    p.add_argument("-o", "--out", default="output.png", help="Output PNG path (default: output.png)")
    p.add_argument("-s", "--seed", type=int, default=0, help="Random seed (default: 0)")
    p.add_argument("-w", "--weights", default=str(ROOT / "weights/mlx-int4"), help="Path to MLX weights folder")
    args = p.parse_args()

    t0 = time.perf_counter()
    pipe = MLXPipeline(args.weights)
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    image = pipe.text_to_image([args.prompt], pipe.generator(args.seed))[0]
    t_gen = time.perf_counter() - t1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out_path)
    print(f"Saved {out_path} (load: {t_load:.2f}s, generate: {t_gen:.2f}s)")


if __name__ == "__main__":
    main()
