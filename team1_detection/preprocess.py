"""Shared preprocessing contract for Team 1 training and inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class PreprocessingConfig:
    """Per-band clipping and standardization values derived from Parts I/II."""

    lower: tuple[float, float] = (-48.043747, -41.623589)
    upper: tuple[float, float] = (-8.921562, -1.349968)
    mean: tuple[float, float] = (-32.133787, -20.273377)
    std: tuple[float, float] = (6.114013, 5.399526)

    def __post_init__(self) -> None:
        if any(value <= 0 for value in self.std):
            raise ValueError("standard deviations must be positive")
        if any(low >= high for low, high in zip(self.lower, self.upper)):
            raise ValueError("each lower clip bound must be below its upper bound")


INITIAL_PREPROCESSING = PreprocessingConfig()
PREPROCESSING_VERSION = "initial-zero-fill-v1"


def _validate_shape(shape: tuple[int, ...]) -> None:
    if len(shape) != 3 or shape[0] != 2:
        raise ValueError(f"Expected input shape (2, H, W), got {shape}")


def _preprocess_numpy(
    image: np.ndarray, config: PreprocessingConfig
) -> tuple[np.ndarray, np.ndarray]:
    _validate_shape(image.shape)
    if not (
        np.issubdtype(image.dtype, np.floating)
        or np.issubdtype(image.dtype, np.integer)
    ) or np.issubdtype(image.dtype, np.bool_):
        raise TypeError(f"Expected a real numeric NumPy dtype, got {image.dtype}")
    if not np.isfinite(image).all():
        raise ValueError("Input contains NaN or infinite values")

    raw = image.astype(np.float32, copy=True)
    valid = ~((raw[0] == 0) & (raw[1] == 0))
    normalized = np.empty_like(raw)
    for band in range(2):
        clipped = np.clip(raw[band], config.lower[band], config.upper[band])
        normalized[band] = (clipped - config.mean[band]) / config.std[band]
    normalized[:, ~valid] = 0.0
    return normalized, valid[np.newaxis].astype(np.float32)


def _preprocess_tensor(
    image: torch.Tensor, config: PreprocessingConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_shape(tuple(image.shape))
    if image.dtype == torch.bool or image.is_complex():
        raise TypeError(f"Expected a real numeric torch dtype, got {image.dtype}")
    if not torch.isfinite(image).all():
        raise ValueError("Input contains NaN or infinite values")

    raw = image.to(dtype=torch.float32)
    valid = ~((raw[0] == 0) & (raw[1] == 0))
    bands = []
    for band in range(2):
        clipped = torch.clamp(
            raw[band], min=config.lower[band], max=config.upper[band]
        )
        bands.append((clipped - config.mean[band]) / config.std[band])
    normalized = torch.stack(bands)
    normalized = torch.where(valid.unsqueeze(0), normalized, 0.0)
    return normalized, valid.unsqueeze(0).to(dtype=torch.float32)


def preprocess_sar(
    image: np.ndarray | torch.Tensor,
    *,
    config: PreprocessingConfig = INITIAL_PREPROCESSING,
) -> tuple[np.ndarray, np.ndarray] | tuple[torch.Tensor, torch.Tensor]:
    """Normalize a raw two-band tile and return its explicit valid-pixel mask."""

    if isinstance(image, np.ndarray):
        return _preprocess_numpy(image, config)
    if isinstance(image, torch.Tensor):
        return _preprocess_tensor(image, config)
    raise TypeError("image must be a NumPy array or torch.Tensor")
