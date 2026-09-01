import pytest

from team1_detection.part3_evaluation import SegmentationCounts, _rank_scenes


def test_segmentation_counts_compute_metrics_and_false_positive_fraction() -> None:
    counts = SegmentationCounts()
    counts.add(
        true_positive=3,
        false_positive=1,
        false_negative=2,
        predicted_positive=4,
        valid_pixels=10,
    )

    assert counts.metrics() == pytest.approx(
        {
            "true_positive": 3,
            "false_positive": 1,
            "false_negative": 2,
            "predicted_positive": 4,
            "valid_pixels": 10,
            "predicted_positive_fraction": 0.4,
            "dice": 2 / 3,
            "iou": 0.5,
            "precision": 0.75,
            "recall": 0.6,
        }
    )


def _scene(category: str, sample_id: str, dice: float, fraction: float) -> dict:
    return {
        "category": category,
        "sample_id": sample_id,
        "dice": dice,
        "iou": dice / 2,
        "predicted_positive_fraction": fraction,
        "predicted_positive": int(fraction * 1000),
    }


def test_scene_rankings_are_objective_and_deterministic() -> None:
    scenes = []
    for index in range(7):
        scenes.append(_scene("Oil", f"{index:05d}", index / 10, 0.0))
        scenes.append(_scene("Lookalike", f"{index:05d}", 0.0, index / 100))
        scenes.append(_scene("No oil", f"{index:05d}", 0.0, (6 - index) / 100))

    rankings = _rank_scenes(scenes)

    assert [item["sample_id"] for item in rankings["best_oil"]] == [
        "00006", "00005", "00004", "00003", "00002"
    ]
    assert [item["sample_id"] for item in rankings["worst_oil"]] == [
        "00000", "00001", "00002", "00003", "00004"
    ]
    assert rankings["highest_false_positive_lookalike"][0]["sample_id"] == "00006"
    assert rankings["highest_false_positive_no_oil"][0]["sample_id"] == "00000"
