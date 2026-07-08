from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Union, cast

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


class DinoTransformerAttributeClassifier(nn.Module):
    """
    使用 DINO 的 CLS token 和 patch tokens 作为输入，
    再经过若干层任务专用 Transformer Encoder，
    最终使用更新后的 CLS token 进行分类。
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov2-base",
        num_classes: int = 4,
        num_encoder_layers: int = 2,
        num_attention_heads: Optional[int] = None,
        encoder_ffn_dim: Optional[int] = None,
        encoder_dropout: float = 0.1,
        hidden_dims: Optional[List[int]] = None,
        classifier_dropout: float = 0.2,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()

        model_name = resolve_model_name(model_name)

        self.model_name = model_name
        self.num_classes = num_classes
        self.num_encoder_layers = num_encoder_layers
        self.freeze_backbone = freeze_backbone

        self.backbone = build_backbone(model_name)

        if not hasattr(self.backbone.config, "hidden_size"):
            raise ValueError(
                f"Backbone config has no hidden_size: {model_name}"
            )

        self.feature_dim = int(self.backbone.config.hidden_size)

        # DINOv3 或带 register tokens 的 DINO 模型可能包含额外 token。
        # 当前模型只保留 CLS token 和真正的 patch tokens。
        self.num_register_tokens = int(
            getattr(
                self.backbone.config,
                "num_register_tokens",
                0,
            )
            or 0
        )

        if num_attention_heads is None:
            # 常见 DINO 模型每个注意力头使用约 64 维：
            # small: 384 / 6
            # base: 768 / 12
            # large: 1024 / 16
            # giant: 1536 / 24
            num_attention_heads = max(
                1,
                self.feature_dim // 64,
            )

        if self.feature_dim % num_attention_heads != 0:
            raise ValueError(
                f"feature_dim={self.feature_dim} must be divisible by "
                f"num_attention_heads={num_attention_heads}"
            )

        if num_encoder_layers < 1:
            raise ValueError(
                "num_encoder_layers must be greater than or equal to 1"
            )

        if encoder_ffn_dim is None:
            encoder_ffn_dim = self.feature_dim * 2

        self.num_attention_heads = num_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.feature_dim,
            nhead=self.num_attention_heads,
            dim_feedforward=self.encoder_ffn_dim,
            dropout=encoder_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.task_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=self.num_encoder_layers,
        )

        self.task_output_norm = nn.LayerNorm(self.feature_dim)

        self.classifier = MLPClassifierHead(
            input_dim=self.feature_dim,
            num_classes=num_classes,
            hidden_dims=hidden_dims,
            dropout=classifier_dropout,
        )

        if self.freeze_backbone:
            self.freeze_backbone_parameters()

    def freeze_backbone_parameters(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.backbone.eval()
        self.freeze_backbone = True

    def unfreeze_backbone_parameters(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True

        self.freeze_backbone = False

    def train(self, mode: bool = True):
        super().train(mode)

        # 整个模型进入 train 模式时，冻结的 DINO 仍保持 eval 模式，
        # 避免其 dropout 或 stochastic depth 影响缓存和训练结果。
        if self.freeze_backbone:
            self.backbone.eval()

        return self

    def get_trainable_parameters(self):
        return (
            param
            for param in self.parameters()
            if param.requires_grad
        )

    def extract_dino_tokens(
        self,
        pixel_values: Tensor,
    ) -> Tensor:
        """
        返回：
            visual_tokens:
                [batch_size, 1 + num_patches, feature_dim]

        第一个 token 是 DINO CLS token，
        后面是 DINO patch tokens。
        """

        context = (
            torch.no_grad()
            if self.freeze_backbone
            else nullcontext()
        )

        with context:
            outputs = self.backbone(
                pixel_values=pixel_values,
            )

        last_hidden_state = cast(
            Tensor,
            outputs.last_hidden_state,
        )

        cls_token = last_hidden_state[:, :1]

        patch_start_index = 1 + self.num_register_tokens
        patch_tokens = last_hidden_state[:, patch_start_index:]

        if patch_tokens.size(1) == 0:
            raise RuntimeError(
                "No patch tokens were extracted from the backbone. "
                f"last_hidden_state shape: "
                f"{tuple(last_hidden_state.shape)}, "
                f"num_register_tokens: {self.num_register_tokens}"
            )

        visual_tokens = torch.cat(
            [
                cls_token,
                patch_tokens,
            ],
            dim=1,
        )

        return visual_tokens

    def extract_features(
        self,
        pixel_values: Tensor,
    ) -> Tensor:
        """
        返回任务 Transformer 更新后的 CLS 特征：

            [batch_size, feature_dim]
        """

        visual_tokens = self.extract_dino_tokens(
            pixel_values
        )

        encoded_tokens = self.task_encoder(
            visual_tokens
        )

        encoded_tokens = self.task_output_norm(
            encoded_tokens
        )

        task_cls_feature = encoded_tokens[:, 0]

        return task_cls_feature

    def forward(
        self,
        pixel_values: Tensor,
        return_features: bool = False,
    ) -> Union[Tensor, Dict[str, Tensor]]:
        features = self.extract_features(
            pixel_values
        )

        logits = self.classifier(features)

        if return_features:
            return {
                "logits": logits,
                "features": features,
            }

        return logits

    @torch.inference_mode()
    def predict_proba(
        self,
        pixel_values: Tensor,
    ) -> Tensor:
        self.eval()

        logits = cast(
            Tensor,
            self.forward(pixel_values),
        )

        return torch.softmax(
            logits,
            dim=-1,
        )

    @torch.inference_mode()
    def predict_label(
        self,
        pixel_values: Tensor,
    ) -> Tensor:
        probs = self.predict_proba(
            pixel_values
        )

        return torch.argmax(
            probs,
            dim=-1,
        )


def build_model(
    model_name: str = "facebook/dinov2-base",
    num_classes: int = 4,
    num_encoder_layers: int = 2,
    num_attention_heads: Optional[int] = None,
    encoder_ffn_dim: Optional[int] = None,
    encoder_dropout: float = 0.1,
    hidden_dims: Optional[List[int]] = None,
    classifier_dropout: float = 0.2,
    freeze_backbone: bool = True,
) -> DinoTransformerAttributeClassifier:
    return DinoTransformerAttributeClassifier(
        model_name=model_name,
        num_classes=num_classes,
        num_encoder_layers=num_encoder_layers,
        num_attention_heads=num_attention_heads,
        encoder_ffn_dim=encoder_ffn_dim,
        encoder_dropout=encoder_dropout,
        hidden_dims=hidden_dims,
        classifier_dropout=classifier_dropout,
        freeze_backbone=freeze_backbone,
    )


if __name__ == "__main__":
    model = build_model(
        model_name="facebook/dinov2-base",
        num_classes=4,
        num_encoder_layers=2,
        num_attention_heads=12,
        encoder_ffn_dim=1536,
        encoder_dropout=0.1,
        hidden_dims=[512],
        classifier_dropout=0.2,
        freeze_backbone=True,
    )

    print(model)
    print(f"model_name: {model.model_name}")
    print(f"feature_dim: {model.feature_dim}")
    print(f"num_classes: {model.num_classes}")
    print(f"num_encoder_layers: {model.num_encoder_layers}")
    print(f"num_attention_heads: {model.num_attention_heads}")
    print(f"encoder_ffn_dim: {model.encoder_ffn_dim}")
    print(f"num_register_tokens: {model.num_register_tokens}")
    print(f"freeze_backbone: {model.freeze_backbone}")
