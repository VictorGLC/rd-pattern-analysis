"""Frozen VGG16 and DINOv3 backbones with trainable classifier heads."""

from __future__ import annotations

import keras
import numpy as np
from keras import layers
from PIL import Image

MODEL_NAMES = {
    "cnn": "CNN",
    "vgg16": "VGG16",
    "dinov3_convnext_tiny": "DINOv3 ConvNeXt-Tiny",
    "dinov3_vitb16": "DINOv3 ViT-B/16",
}
MODEL_REPOSITORIES = {
    "dinov3_convnext_tiny": "zeromodels/dinov3-convnext-tiny-pretrain-lvd1689m",
    "dinov3_vitb16": "zeromodels/dinov3-vitb16-pretrain-lvd1689m",
}


def load_backbone(name: str) -> tuple[keras.Model, object | None]:
    """Load a feature extractor and its image processor (None for VGG16)."""
    if name == "vgg16":
        return keras.applications.VGG16(weights="imagenet", include_top=False, pooling="avg"), None
    from zeromodels.models.dino_v3 import DinoV3ConvNeXtModel, DinoV3ImageProcessor, DinoV3ViTModel

    classe = DinoV3ConvNeXtModel if "convnext" in name else DinoV3ViTModel
    return classe.from_weights(MODEL_REPOSITORIES[name]), DinoV3ImageProcessor.from_weights(MODEL_REPOSITORIES[name])


def extract_embeddings(name: str, backbone: keras.Model, processor: object | None, images: np.ndarray, batch_size: int = 16) -> np.ndarray:
    """Extract one feature vector per grayscale image using model preprocessing."""
    vectors = []
    for i in range(0, len(images), batch_size):
        pil = [Image.fromarray(np.uint8(np.rint(np.clip(x[..., 0], 0, 1) * 255))).convert("RGB")
               for x in images[i:i + batch_size]]
        if name == "vgg16":
            rgb = np.stack([np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR)) for im in pil])
            inputs = keras.applications.vgg16.preprocess_input(rgb.astype("float32"))
        else:
            inputs = np.concatenate([np.asarray(processor(im)["pixel_values"]) for im in pil]).astype("float32")
        output = keras.ops.convert_to_numpy(backbone(inputs, training=False))
        if name == "dinov3_convnext_tiny":
            output = output.mean(axis=(1, 2))  # (B, 7, 7, 768) -> (B, 768)
        elif name == "dinov3_vitb16":
            output = output[:, 5:, :].mean(axis=1)  # Drop CLS and four register tokens.
        vectors.append(output.astype("float32"))
    return np.concatenate(vectors)


def build_head(dimension: int, n_ratios: int = 8, n_scales: int = 3) -> keras.Model:
    """Build a shared 128D layer and two classification heads."""
    inputs = keras.Input((dimension,))
    h = layers.Dense(128, activation="relu", name="embedding_128")(inputs)

    def branch(n: int, name: str) -> keras.KerasTensor:
        x = layers.Dense(128, activation="relu")(h)
        x = layers.Dropout(0.3)(x)
        return layers.Dense(n, activation="softmax", name=name)(x)

    model = keras.Model(inputs, {"ratio": branch(n_ratios, "ratio"), "scale": branch(n_scales, "scale")})
    model.compile(
        keras.optimizers.Adam(1e-4),
        loss={"ratio": "sparse_categorical_crossentropy", "scale": "sparse_categorical_crossentropy"},
        loss_weights={"ratio": 6.0, "scale": 1.0},
        metrics={"ratio": "accuracy", "scale": "accuracy"},
    )
    return model


def head_embedding(head: keras.Model) -> keras.Model:
    return keras.Model(head.input, head.get_layer("embedding_128").output)
