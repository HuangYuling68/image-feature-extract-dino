from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, cast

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

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs.json"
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


def load_project_config() -> Dict[str, Any]:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Project config not found: {CONFIG_PATH}"
        )

    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        config = json.load(f)

    if not isinstance(config, dict):
        raise ValueError(
            f"Project config must be a JSON object: {CONFIG_PATH}"
        )

    return config


def get_dinov3_paths() -> tuple[Path, Path]:
    config = load_project_config()
    repo_dir = Path(config["dinov3_repo_dir"]).expanduser()
    weights_dir = Path(config["dinov3_weights_dir"]).expanduser()

    return repo_dir, weights_dir


def is_dinov3_model(model_name: str) -> bool:
    return "dinov3" in model_name.lower()


def resolve_dinov3_hub_name(model_name: str) -> str:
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

        hub_name = resolve_dinov3_hub_name(model_name)
        repo_dir, weights_dir = get_dinov3_paths()
        checkpoint_path = weights_dir / DINOV3_CHECKPOINTS[hub_name]

        self.model = torch.hub.load(
            str(repo_dir),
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
                last_hidden_state = torch.cat(
                    [cls_token, reg_tokens, patch_tokens],
                    dim=1,
                )
        else:
            last_hidden_state = cast(Tensor, features)

        return SimpleNamespace(last_hidden_state=last_hidden_state)

    def get_intermediate_patch_tokens(
        self,
        pixel_values: Tensor,
        layer_index: int,
    ):
        outputs = self.model.get_intermediate_layers(
            pixel_values,
            n=[layer_index],
            return_class_token=False,
            return_extra_tokens=False,
            norm=True,
        )
        patch_tokens = outputs[0]
        return SimpleNamespace(last_hidden_state=patch_tokens)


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
    if is_dinov3_model(model_name):
        return DinoV3HubBackbone(model_name)

    return AutoModel.from_pretrained(model_name)


def build_image_processor(model_name: str = "facebook/dinov2-base"):
    model_name = resolve_model_name(model_name)
    if is_dinov3_model(model_name):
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
