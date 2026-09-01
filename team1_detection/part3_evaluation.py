"""Fixed-threshold evaluation on the untouched Part III held-out test set."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from team1_detection.dataset import DEFAULT_TILE_SIZE, SarTileDataset, discover_pairs, filter_tileable_pairs
from team1_detection.inference import DEFAULT_MODEL_PATH, DEFAULT_THRESHOLD, load_model
from team1_detection.train import PreprocessedTileDataset


@dataclass
class SegmentationCounts:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    predicted_positive: int = 0
    valid_pixels: int = 0

    def add(
        self,
        *,
        true_positive: int,
        false_positive: int,
        false_negative: int,
        predicted_positive: int,
        valid_pixels: int,
    ) -> None:
        self.true_positive += true_positive
        self.false_positive += false_positive
        self.false_negative += false_negative
        self.predicted_positive += predicted_positive
        self.valid_pixels += valid_pixels

    def metrics(self) -> dict[str, float | int]:
        tp, fp, fn = self.true_positive, self.false_positive, self.false_negative
        return {
            **asdict(self),
            "predicted_positive_fraction": (
                self.predicted_positive / self.valid_pixels if self.valid_pixels else 0.0
            ),
            "dice": 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0,
            "iou": tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
            "precision": tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0),
            "recall": tp / (tp + fn) if (tp + fn) else 1.0,
        }


def _rank_scenes(
    scenes: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    oil = [scene for scene in scenes if scene["category"] == "Oil"]
    lookalike = [scene for scene in scenes if scene["category"] == "Lookalike"]
    no_oil = [scene for scene in scenes if scene["category"] == "No oil"]
    best_oil = sorted(
        oil, key=lambda scene: (-scene["dice"], -scene["iou"], scene["sample_id"])
    )[:5]
    worst_oil = sorted(
        oil, key=lambda scene: (scene["dice"], scene["iou"], scene["sample_id"])
    )[:5]
    false_positive_order = lambda scene: (
        -scene["predicted_positive_fraction"],
        -scene["predicted_positive"],
        scene["sample_id"],
    )
    return {
        "best_oil": best_oil,
        "worst_oil": worst_oil,
        "highest_false_positive_lookalike": sorted(
            lookalike, key=false_positive_order
        )[:5],
        "highest_false_positive_no_oil": sorted(no_oil, key=false_positive_order)[:5],
    }


def evaluate_part3(
    *,
    dataset_root: Path,
    checkpoint_path: Path = DEFAULT_MODEL_PATH,
    batch_size: int = 16,
    device: str = "cuda",
    tile_size: int = DEFAULT_TILE_SIZE,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Evaluate the finalized model once over all matched Part III tiles."""

    if DEFAULT_THRESHOLD != 0.55:
        raise RuntimeError("Part III evaluation is locked to final threshold 0.55")
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative")

    started = time.perf_counter()
    pairs = discover_pairs(dataset_root)
    selection = filter_tileable_pairs(pairs, tile_size=tile_size)
    raw_dataset = SarTileDataset(selection.included, tile_size=tile_size)
    loader = DataLoader(
        PreprocessedTileDataset(raw_dataset),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    model = load_model(checkpoint_path, device=device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_metadata = {
        "epoch": checkpoint.get("epoch"),
        "model_config": checkpoint.get("model_config"),
        "preprocessing": checkpoint.get("preprocessing"),
        "validation_metrics": checkpoint.get("validation_metrics"),
    }
    del checkpoint

    overall = SegmentationCounts()
    categories: dict[str, SegmentationCounts] = {
        category: SegmentationCounts() for category in ("Oil", "Lookalike", "No oil")
    }
    scenes: dict[tuple[str, str], SegmentationCounts] = {
        (pair.category, pair.sample_id): SegmentationCounts() for pair in selection.included
    }
    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)
        torch.cuda.synchronize(target_device)
    evaluation_started = time.perf_counter()
    batches_processed = 0
    samples_processed = 0

    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(target_device)
            target = batch["target"].to(target_device) >= 0.5
            valid = batch["valid_mask"].to(target_device) >= 0.5
            probability = torch.sigmoid(model(image))
            probability = torch.where(valid, probability, 0.0)
            prediction = (probability >= DEFAULT_THRESHOLD) & valid

            dimensions = tuple(range(1, prediction.ndim))
            batch_counts = zip(
                (prediction & target & valid).sum(dim=dimensions).cpu().tolist(),
                (prediction & ~target & valid).sum(dim=dimensions).cpu().tolist(),
                (~prediction & target & valid).sum(dim=dimensions).cpu().tolist(),
                prediction.sum(dim=dimensions).cpu().tolist(),
                valid.sum(dim=dimensions).cpu().tolist(),
            )
            for category, sample_id, counts in zip(
                batch["category"], batch["sample_id"], batch_counts
            ):
                values = {
                    "true_positive": counts[0],
                    "false_positive": counts[1],
                    "false_negative": counts[2],
                    "predicted_positive": counts[3],
                    "valid_pixels": counts[4],
                }
                overall.add(**values)
                categories[category].add(**values)
                scenes[(category, sample_id)].add(**values)
            batches_processed += 1
            samples_processed += image.shape[0]

    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    evaluation_seconds = time.perf_counter() - evaluation_started
    scene_results = []
    for (category, sample_id), counts in sorted(scenes.items()):
        scene_results.append(
            {
                "category": category,
                "sample_id": sample_id,
                "has_predicted_oil": counts.predicted_positive > 0,
                **counts.metrics(),
            }
        )

    category_results: dict[str, dict[str, Any]] = {}
    for category, counts in categories.items():
        category_scenes = [scene for scene in scene_results if scene["category"] == category]
        category_results[category] = {
            **counts.metrics(),
            "scene_count": len(category_scenes),
            "scenes_with_any_predicted_oil": sum(
                scene["has_predicted_oil"] for scene in category_scenes
            ),
        }

    return {
        "evaluation_kind": "final-held-out-part-iii",
        "threshold": DEFAULT_THRESHOLD,
        "checkpoint": str(checkpoint_path),
        "checkpoint_metadata": checkpoint_metadata,
        "dataset_root": str(dataset_root),
        "matched_scenes": dict(sorted(Counter(pair.category for pair in selection.included).items())),
        "excluded_scenes": [
            {
                "category": item.pair.category,
                "sample_id": item.pair.sample_id,
                "reason": item.reason,
            }
            for item in selection.excluded
        ],
        "tile_count": len(raw_dataset),
        "batch_size": batch_size,
        "batches_processed": batches_processed,
        "samples_processed": samples_processed,
        "device": str(target_device),
        "overall": overall.metrics(),
        "categories": category_results,
        "rankings": _rank_scenes(scene_results),
        "scenes": scene_results,
        "evaluation_seconds": evaluation_seconds,
        "total_runtime_seconds": time.perf_counter() - started,
        "gpu_peak_memory_mb": (
            torch.cuda.max_memory_allocated(target_device) / (1024**2)
            if target_device.type == "cuda"
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    report = evaluate_part3(
        dataset_root=args.dataset_root,
        checkpoint_path=args.checkpoint,
        batch_size=args.batch_size,
        device=args.device,
        tile_size=args.tile_size,
        num_workers=args.num_workers,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
