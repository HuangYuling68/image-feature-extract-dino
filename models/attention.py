from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, List, Optional, Union, cast

import torch
import torch.nn as nn
from torch import Tensor

from models.dino import MLPClassifierHead, build_backbone, resolve_model_name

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
