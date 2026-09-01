from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

import team1_detection.inference as inference
from team1_detection.inference import (
    DEFAULT_THRESHOLD,
    ModelConfig,
    load_model,
    predict_spill,
)
from team1_detection.preprocess import INITIAL_PREPROCESSING, PREPROCESSING_VERSION


class ConstantModel(torch.nn.Module):
    def __init__(self, probability: float) -> None:
        super().__init__()
        self.register_buffer("logit", torch.logit(torch.tensor(probability)))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.logit.expand(image.shape[0], 1, image.shape[2], image.shape[3])


def valid_image(height: int = 4, width: int = 5) -> np.ndarray:
    return np.stack(
        [
            np.full((height, width), -32.0, dtype=np.float32),
            np.full((height, width), -20.0, dtype=np.float32),
        ]
    )


def test_trained_model_configuration_and_default_threshold() -> None:
    assert ModelConfig() == ModelConfig(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=2,
        classes=1,
        activation=None,
    )
    assert DEFAULT_THRESHOLD == 0.55


def test_default_threshold_and_override() -> None:
    image = valid_image()
    model = ConstantModel(0.52)

    _, default_binary = predict_spill(image, model=model)
    _, override_binary = predict_spill(image, model=model, threshold=0.5)

    assert np.count_nonzero(default_binary) == 0
    assert np.all(override_binary == 1)


def test_output_shapes_dtypes_and_spatial_size_are_preserved() -> None:
    image = valid_image(17, 19)

    probability, binary = predict_spill(image, model=ConstantModel(0.8))

    assert probability.shape == (17, 19)
    assert binary.shape == (17, 19)
    assert probability.dtype == np.float32
    assert binary.dtype == np.uint8
    assert set(np.unique(binary)).issubset({0, 1})


def test_invalid_fill_pixels_have_zero_probability_and_binary() -> None:
    image = valid_image(2, 3)
    image[:, 0, 1] = 0.0

    probability, binary = predict_spill(image, model=ConstantModel(0.999))

    assert probability[0, 1] == 0.0
    assert binary[0, 1] == 0
    valid = np.array([[True, False, True], [True, True, True]])
    assert np.all(binary[valid] == 1)


def test_rejects_wrong_channel_count_and_invalid_threshold() -> None:
    with pytest.raises(ValueError, match="Expected input shape"):
        predict_spill(
            np.zeros((1, 2, 2), dtype=np.float32), model=ConstantModel(0.5)
        )
    with pytest.raises(ValueError, match="threshold"):
        predict_spill(valid_image(), model=ConstantModel(0.5), threshold=1.1)


def test_checkpoint_loading_is_strict_and_metadata_compatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_model = torch.nn.Conv2d(2, 1, kernel_size=1)
    checkpoint_path = tmp_path / "best.pt"
    config = ModelConfig()
    torch.save(
        {
            "model_state_dict": expected_model.state_dict(),
            "model_config": asdict(config),
            "preprocessing": {
                "version": PREPROCESSING_VERSION,
                **asdict(INITIAL_PREPROCESSING),
            },
        },
        checkpoint_path,
    )
    monkeypatch.setattr(
        inference,
        "_build_unetplusplus",
        lambda received: torch.nn.Conv2d(received.in_channels, received.classes, 1),
    )
    load_model.cache_clear()

    loaded = load_model(checkpoint_path, config=config)

    assert loaded.training is False
    for key, value in expected_model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)
