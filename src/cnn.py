"""Multitask CNN for ratio and scale classification."""

from __future__ import annotations

import keras
from keras import layers
import numpy as np
from dataset import LoadedDataset


def build_cnn(n_ratios: int, n_scales: int, filters: tuple[int, ...] = (32, 64, 128), lr: float = 1e-4, dropout: float = 0.3, size: int = 64) -> keras.Model:
    """Build convolution blocks, a shared 128D layer, and two output heads."""
    inputs = keras.Input((size, size, 1))
    x = inputs
    for f in filters:
        x = layers.Conv2D(f, 3, activation="relu")(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Flatten()(x)
    embedding = layers.Dense(128, activation="relu", name="embedding")(x)

    def branch(n_classes: int, name: str) -> keras.KerasTensor:
        h = layers.Dense(128, activation="relu")(embedding)
        h = layers.Dropout(dropout)(h)
        return layers.Dense(n_classes, activation="softmax", name=name)(h)

    model = keras.Model(inputs, {"ratio": branch(n_ratios, "ratio"), "scale": branch(n_scales, "scale")})
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss={"ratio": "sparse_categorical_crossentropy", "scale": "sparse_categorical_crossentropy"},
        loss_weights={"ratio": 6, "scale": 1},
        metrics={"ratio": "accuracy", "scale": "accuracy"},
    )
    return model


def targets(data: LoadedDataset, indices: np.ndarray) -> dict[str, np.ndarray]:
    return {"ratio": data["y_ratio"][indices], "scale": data["y_scale"][indices]}


def analysis_model(model: keras.Model) -> keras.Model:
    """Return ratio and scale probabilities with the shared 128D embedding."""

    dense = next(c for c in model.layers if isinstance(c, layers.Dense))
    ratio_output, scale_output = sorted(model.outputs, key=lambda t: -t.shape[-1])
    return keras.Model(model.inputs, [ratio_output, scale_output, dense.output])


def predict(model: keras.Model, images: np.ndarray, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict both class distributions and embeddings for a batch of images."""
    return analysis_model(model).predict(images, batch_size=batch_size, verbose=0)
