"""Generate frozen-model inspection artifacts for selected Part III scenes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import rasterio
from rasterio.transform import Affine
import torch

from team1_detection.dataset import RasterPair, discover_pairs
from team1_detection.inference import DEFAULT_MODEL_PATH, DEFAULT_THRESHOLD, load_model, predict_spill


SELECTED_SCENES = (
    ("Oil", "00109"),
    ("Oil", "00118"),
    ("Lookalike", "00035"),
    ("No oil", "00143"),
)
TILE_SIZE = 256


def _has_valid_georeferencing(crs: Any, transform: Affine) -> bool:
    return crs is not None and transform != Affine.identity()


def _metrics(
    prediction: np.ndarray, target: np.ndarray, valid: np.ndarray
) -> dict[str, float | int]:
    predicted = (prediction == 1) & valid
    truth = (target == 1) & valid
    tp = int(np.count_nonzero(predicted & truth))
    fp = int(np.count_nonzero(predicted & ~truth))
    fn = int(np.count_nonzero(~predicted & truth))
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "dice": 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0,
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
        "precision": tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0),
        "recall": tp / (tp + fn) if (tp + fn) else 1.0,
    }


def _stretch(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    valid_values = values[valid]
    if not valid_values.size:
        return np.zeros(values.shape, dtype=np.uint8)
    lower, upper = np.percentile(valid_values, (2, 98))
    if lower == upper:
        result = np.zeros(values.shape, dtype=np.uint8)
    else:
        result = np.clip((values - lower) / (upper - lower), 0, 1)
        result = np.round(result * 255).astype(np.uint8)
    result[~valid] = 0
    return result


def _make_visualization(
    raw: np.ndarray,
    target: np.ndarray,
    probability: np.ndarray,
    binary: np.ndarray,
    destination: Path,
) -> None:
    valid = ~((raw[0] == 0) & (raw[1] == 0))
    band_1 = _stretch(raw[0], valid)
    band_2 = _stretch(raw[1], valid)
    composite = np.stack(
        [band_1, band_2, ((band_1.astype(np.uint16) + band_2) // 2).astype(np.uint8)],
        axis=-1,
    )
    panels = [
        (Image.fromarray(composite, mode="RGB"), "Raw SAR: Band 1 / Band 2 composite"),
        (Image.fromarray((target * 255).astype(np.uint8), mode="L").convert("RGB"), "Ground truth"),
        (Image.fromarray(np.round(probability * 255).astype(np.uint8), mode="L").convert("RGB"), "Predicted probability"),
        (Image.fromarray((binary * 255).astype(np.uint8), mode="L").convert("RGB"), "Predicted binary (0.55)"),
    ]
    panel_size = 512
    title_height = 30
    canvas = Image.new("RGB", (panel_size * len(panels), panel_size + title_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (panel, title) in enumerate(panels):
        panel.thumbnail((panel_size, panel_size), Image.Resampling.LANCZOS)
        x = index * panel_size + (panel_size - panel.width) // 2
        y = title_height + (panel_size - panel.height) // 2
        canvas.paste(panel, (x, y))
        draw.text((index * panel_size + 8, 8), title, fill="black")
    canvas.save(destination, format="PNG", optimize=True)


def _selected_pairs(dataset_root: Path) -> list[RasterPair]:
    pair_map = {
        (pair.category, pair.sample_id): pair for pair in discover_pairs(dataset_root)
    }
    missing = [identity for identity in SELECTED_SCENES if identity not in pair_map]
    if missing:
        raise FileNotFoundError(f"Selected Part III pairs not found: {missing}")
    return [pair_map[identity] for identity in SELECTED_SCENES]


def generate_demo_artifacts(
    *,
    dataset_root: Path,
    output_root: Path,
    checkpoint_path: Path = DEFAULT_MODEL_PATH,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run frozen inference and write aligned artifacts for selected scenes."""

    if DEFAULT_THRESHOLD != 0.55:
        raise RuntimeError("Demo generation is locked to final threshold 0.55")
    started = time.perf_counter()
    pairs = _selected_pairs(dataset_root)
    model = load_model(checkpoint_path, device=device)
    scenes = []

    for pair in pairs:
        scene_started = time.perf_counter()
        with rasterio.open(pair.image_path) as source:
            raw = source.read((1, 2), out_dtype="float32")
            crs = source.crs
            transform = source.transform
            source_tags = source.tags()
            height, width = source.height, source.width
        with rasterio.open(pair.mask_path) as mask_source:
            target = mask_source.read(1).astype(np.uint8, copy=False)
        if height % TILE_SIZE or width % TILE_SIZE:
            raise ValueError(f"Selected source is not divisible by {TILE_SIZE}: {pair.image_path}")

        probability = np.zeros((height, width), dtype=np.float32)
        binary = np.zeros((height, width), dtype=np.uint8)
        for row_off in range(0, height, TILE_SIZE):
            for col_off in range(0, width, TILE_SIZE):
                tile = raw[
                    :,
                    row_off : row_off + TILE_SIZE,
                    col_off : col_off + TILE_SIZE,
                ]
                tile_probability, tile_binary = predict_spill(
                    tile,
                    model=model,
                    threshold=DEFAULT_THRESHOLD,
                    device=device,
                )
                probability[
                    row_off : row_off + TILE_SIZE,
                    col_off : col_off + TILE_SIZE,
                ] = tile_probability
                binary[
                    row_off : row_off + TILE_SIZE,
                    col_off : col_off + TILE_SIZE,
                ] = tile_binary

        scene_dir = output_root / pair.category / pair.sample_id
        scene_dir.mkdir(parents=True, exist_ok=True)
        probability_path = scene_dir / "probability.npy"
        binary_path = scene_dir / "binary_mask.tif"
        comparison_path = scene_dir / "comparison.png"
        np.save(probability_path, probability, allow_pickle=False)

        georeferenced = _has_valid_georeferencing(crs, transform)
        profile: dict[str, Any] = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 1,
            "dtype": "uint8",
            "nodata": None,
            "compress": "deflate",
        }
        if georeferenced:
            profile.update(crs=crs, transform=transform)
        with rasterio.open(binary_path, "w", **profile) as destination:
            destination.write(binary, 1)
            destination.update_tags(**source_tags)
            destination.update_tags(
                model_checkpoint=str(checkpoint_path),
                threshold=str(DEFAULT_THRESHOLD),
            )
        _make_visualization(raw, target, probability, binary, comparison_path)

        valid = ~((raw[0] == 0) & (raw[1] == 0))
        valid_count = int(np.count_nonzero(valid))
        predicted_count = int(np.count_nonzero((binary == 1) & valid))
        target_count = int(np.count_nonzero((target == 1) & valid))
        scenes.append(
            {
                "category": pair.category,
                "sample_id": pair.sample_id,
                "image_path": str(pair.image_path.resolve()),
                "mask_path": str(pair.mask_path.resolve()),
                "input_shape": list(raw.shape),
                "output_shape": [height, width],
                "crs": str(crs) if crs else None,
                "transform": [
                    transform.a,
                    transform.b,
                    transform.c,
                    transform.d,
                    transform.e,
                    transform.f,
                ],
                "georeferenced": georeferenced,
                "valid_pixels": valid_count,
                "predicted_positive_pixels": predicted_count,
                "predicted_positive_fraction_of_valid": predicted_count / valid_count,
                "ground_truth_positive_pixels": target_count,
                "ground_truth_positive_fraction_of_valid": target_count / valid_count,
                "metrics": _metrics(binary, target, valid),
                "probability_min": float(probability.min()),
                "probability_max": float(probability.max()),
                "files": {
                    "probability_npy": str(probability_path.resolve()),
                    "binary_geotiff": str(binary_path.resolve()),
                    "comparison_png": str(comparison_path.resolve()),
                },
                "runtime_seconds": time.perf_counter() - scene_started,
            }
        )

    manifest = {
        "checkpoint": str(checkpoint_path.resolve()),
        "threshold": DEFAULT_THRESHOLD,
        "device": device,
        "tile_size": TILE_SIZE,
        "visualization_note": (
            "Display-only contrast stretch; Band 1 and Band 2 identities/order remain "
            "unverified. Numeric prediction artifacts are not rescaled."
        ),
        "scenes": scenes,
        "runtime_seconds": time.perf_counter() - started,
        "gpu_peak_memory_mb": (
            torch.cuda.max_memory_allocated(torch.device(device)) / (1024**2)
            if torch.device(device).type == "cuda"
            else None
        ),
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest["manifest_path"] = str(manifest_path.resolve())
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    report = generate_demo_artifacts(
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
