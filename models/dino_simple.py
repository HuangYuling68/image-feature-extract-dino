from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Union, cast

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from transformers import AutoImageProcessor, AutoModel


DINO_MODEL_CANDIDATES = {
    "dinov2-small": "facebook/dinov2-small",
    "dinov2-base": "facebook/dinov2-base",
    "dinov2-large": "facebook/dinov2-large",
    "dinov2-giant": "facebook/dinov2-giant",
    "dinov3-vits16": "dinov3_vits16",
    "dinov3-vits16plus": "dinov3_vits16plus",
    "dinov3-vitb16": "dinov3_vitb16",
    "dinov3-vitl16": "dinov3_vitl16",
    "dinov3-vith16plus": "dinov3_vith16plus",
    "dinov3-vit7b16": "dinov3_vit7b16",
    "dinov3_vits16": "dinov3_vits16",
    "dinov3_vits16plus": "dinov3_vits16plus",
    "dinov3_vitb16": "dinov3_vitb16",
    "dinov3_vitl16": "dinov3_vitl16",
    "dinov3_vith16plus": "dinov3_vith16plus",
    "dinov3_vit7b16": "dinov3_vit7b16",
}

DINOV3_REPO_DIR = Path(r"D:\DINOv3\dinov3")
DINOV3_WEIGHTS_DIR = Path(r"D:\DINOv3\DINOv3-ViT-LVD-1689M")
DINOV3_CHECKPOINTS = {
    "dinov3_vits16": "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "dinov3_vits16plus": "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
    "dinov3_vitb16": "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "dinov3_vitl16": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    "dinov3_vith16plus": "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth",
    "dinov3_vit7b16": "dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth",
}


def resolve_model_name(model_name: str) -> str:
    return DINO_MODEL_CANDIDATES.get(model_name, model_name)


def _is_dinov3_model(model_name: str) -> bool:
    return "dinov3" in model_name.lower()


def _resolve_dinov3_hub_name(model_name: str) -> str:
    normalized = model_name.lower().replace("-", "_").replace("/", "_")

    for hub_name in DINOV3_CHECKPOINTS:
        if hub_name in normalized:
            return hub_name

    raise ValueError(
        f"Unsupported DINOv3 model: {model_name}. "
        f"Choose from: {', '.join(DINOV3_CHECKPOINTS)}."
    )


class DinoV3HubBackbone(nn.Module):
    def __init__(self, model_name: str) -> None:
        super().__init__()

        hub_name = _resolve_dinov3_hub_name(model_name)
        checkpoint_path = DINOV3_WEIGHTS_DIR / DINOV3_CHECKPOINTS[hub_name]

        self.model = torch.hub.load(
            str(DINOV3_REPO_DIR),
            hub_name,
            source="local",
            weights=str(checkpoint_path),
        )

        hidden_size = self._infer_hidden_size()
        num_register_tokens = int(getattr(self.model, "num_register_tokens", 0) or 0)
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_register_tokens=num_register_tokens,
        )

    def _infer_hidden_size(self) -> int:
        for attr in ("embed_dim", "num_features"):
            value = getattr(self.model, attr, None)
            if value is not None:
                return int(value)

        for module in self.model.modules():
            normalized_shape = getattr(module, "normalized_shape", None)
            if normalized_shape:
                return int(normalized_shape[0])

        raise ValueError("Could not infer hidden_size from the DINOv3 backbone.")

    def forward(self, pixel_values: Tensor):
        features = self.model.forward_features(pixel_values)

        if isinstance(features, dict):
            cls_token = features["x_norm_clstoken"].unsqueeze(1)
            patch_tokens = features["x_norm_patchtokens"]
            reg_tokens = features.get("x_norm_regtokens")

            if reg_tokens is None:
                last_hidden_state = torch.cat([cls_token, patch_tokens], dim=1)
            else:
                last_hidden_state = torch.cat([cls_token, reg_tokens, patch_tokens], dim=1)
        else:
            last_hidden_state = cast(Tensor, features)

        return SimpleNamespace(last_hidden_state=last_hidden_state)


class DinoV3ImageProcessor:
    def __init__(self, size: int = 224) -> None:
        self.size = size
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, images, return_tensors: str = "pt"):
        if return_tensors != "pt":
            raise ValueError("DinoV3ImageProcessor only supports return_tensors='pt'.")

        if not isinstance(images, list):
            images = [images]

        pixel_values = []
        for image in images:
            image = image.convert("RGB").resize((self.size, self.size))
            array = np.asarray(image, dtype=np.float32) / 255.0
            array = (array - self.mean) / self.std
            tensor = torch.from_numpy(array).permute(2, 0, 1)
            pixel_values.append(tensor)

        return {"pixel_values": torch.stack(pixel_values)}


def build_backbone(model_name: str) -> nn.Module:
    if _is_dinov3_model(model_name):
        return DinoV3HubBackbone(model_name)

    return AutoModel.from_pretrained(model_name)


def build_image_processor(model_name: str = "facebook/dinov2-base"):
    model_name = resolve_model_name(model_name)
    if _is_dinov3_model(model_name):
        return DinoV3ImageProcessor()

    return AutoImageProcessor.from_pretrained(model_name)


class MLPClassifierHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [512]

        layers: List[nn.Module] = []
        in_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features)


class DinoAttributeClassifier(nn.Module):
    def __init__(
        self,
        model_name: str = "facebook/dinov2-base",
        num_classes: int = 4,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.2,
        freeze_backbone: bool = True,
        pooling: str = "cls",
    ) -> None:
        super().__init__()

        model_name = resolve_model_name(model_name)

        self.model_name = model_name
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone
        self.pooling = pooling

        self.backbone = build_backbone(model_name)

        if not hasattr(self.backbone.config, "hidden_size"):
            raise ValueError(f"Backbone config has no hidden_size: {model_name}")

        self.feature_dim = int(self.backbone.config.hidden_size)

        if pooling == "cls_mean":
            classifier_input_dim = self.feature_dim * 2
        else:
            classifier_input_dim = self.feature_dim

        self.classifier = MLPClassifierHead(
            input_dim=classifier_input_dim,
            num_classes=num_classes,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

        if self.freeze_backbone:
            self.freeze_backbone_parameters()

    def freeze_backbone_parameters(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.freeze_backbone = True

    def unfreeze_backbone_parameters(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True
        self.freeze_backbone = False

    def get_trainable_parameters(self):
        return (param for param in self.parameters() if param.requires_grad)

    def extract_features(self, pixel_values: Tensor) -> Tensor:
        context = torch.no_grad() if self.freeze_backbone else nullcontext()

        with context:
            outputs = self.backbone(pixel_values=pixel_values)

        last_hidden_state = cast(Tensor, outputs.last_hidden_state)

        cls_feature = last_hidden_state[:, 0]

        if self.pooling == "cls":
            features = cls_feature

        elif self.pooling == "mean":
            patch_features = last_hidden_state[:, 1:]
            features = patch_features.mean(dim=1)

        elif self.pooling == "cls_mean":
            patch_features = last_hidden_state[:, 1:]
            mean_feature = patch_features.mean(dim=1)
            features = torch.cat([cls_feature, mean_feature], dim=-1)

        else:
            raise ValueError(
                f"Unsupported pooling: {self.pooling}. "
                f"Choose from: cls, mean, cls_mean."
            )

        return features.float()

    def forward(
        self,
        pixel_values: Tensor,
        return_features: bool = False,
    ) -> Union[Tensor, Dict[str, Tensor]]:
        features = self.extract_features(pixel_values)
        logits = self.classifier(features)

        if return_features:
            return {
                "logits": logits,
                "features": features,
            }

        return logits

    @torch.inference_mode()
    def predict_proba(self, pixel_values: Tensor) -> Tensor:
        self.eval()
        logits = cast(Tensor, self.forward(pixel_values))
        return torch.softmax(logits, dim=-1)

    @torch.inference_mode()
    def predict_label(self, pixel_values: Tensor) -> Tensor:
        probs = self.predict_proba(pixel_values)
        return torch.argmax(probs, dim=-1)


def build_model(
    model_name: str = "facebook/dinov2-base",
    num_classes: int = 4,
    hidden_dims: Optional[List[int]] = None,
    dropout: float = 0.2,
    freeze_backbone: bool = True,
    pooling: str = "cls",
) -> DinoAttributeClassifier:
    return DinoAttributeClassifier(
        model_name=model_name,
        num_classes=num_classes,
        hidden_dims=hidden_dims,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
        pooling=pooling,
    )


if __name__ == "__main__":
    model = build_model(
        model_name="facebook/dinov2-base",
        num_classes=4,
        hidden_dims=[512],
        dropout=0.2,
        freeze_backbone=True,
        pooling="cls",
    )

    print(model)
    print(f"model_name: {model.model_name}")
    print(f"feature_dim: {model.feature_dim}")
    print(f"num_classes: {model.num_classes}")
    print(f"freeze_backbone: {model.freeze_backbone}")
