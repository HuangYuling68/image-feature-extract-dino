from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, List, Optional, Sequence, Union, cast

import torch
import torch.nn as nn
from torch import Tensor

from models.dino import MLPClassifierHead, build_backbone, resolve_model_name

class ClassAttention(nn.Module):
    """
    CaiT 风格 Class-Attention：

    只使用 CLS token 作为 Query，
    使用 CLS + patch tokens 作为 Key / Value，
    最终只返回更新后的 CLS token。

    输入:
        tokens: [B, 1 + N, D]

    输出:
        updated_cls: [B, 1, D]
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        attention_dropout: float = 0.0,
        projection_dropout: float = 0.0,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                f"dim={dim} must be divisible by num_heads={num_heads}"
            )

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(
            dim,
            dim,
            bias=qkv_bias,
        )

        self.k = nn.Linear(
            dim,
            dim,
            bias=qkv_bias,
        )

        self.v = nn.Linear(
            dim,
            dim,
            bias=qkv_bias,
        )

        self.attention_dropout = nn.Dropout(
            attention_dropout
        )

        self.proj = nn.Linear(
            dim,
            dim,
        )

        self.proj_dropout = nn.Dropout(
            projection_dropout
        )

    def forward(
        self,
        tokens: Tensor,
    ) -> Tensor:
        batch_size, num_tokens, dim = tokens.shape

        cls_token = tokens[:, :1]

        q = self.q(cls_token)
        k = self.k(tokens)
        v = self.v(tokens)

        q = q.reshape(
            batch_size,
            1,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        k = k.reshape(
            batch_size,
            num_tokens,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        v = v.reshape(
            batch_size,
            num_tokens,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        attention_scores = (
            q @ k.transpose(-2, -1)
        ) * self.scale

        attention_probs = attention_scores.softmax(
            dim=-1
        )

        attention_probs = self.attention_dropout(
            attention_probs
        )

        updated_cls = attention_probs @ v

        updated_cls = updated_cls.transpose(
            1,
            2,
        ).reshape(
            batch_size,
            1,
            dim,
        )

        updated_cls = self.proj(
            updated_cls
        )

        updated_cls = self.proj_dropout(
            updated_cls
        )

        return updated_cls


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        return self.net(x)


class CaiTClassAttentionBlock(nn.Module):
    """
    CaiT Class-Attention Block。

    只更新 CLS token：
        CLS <- CLS + ClassAttention(CLS, CLS + patches)
        CLS <- CLS + MLP(CLS)

    patch tokens 原样保留。
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        attention_dropout: float = 0.0,
        dropout: float = 0.1,
        layer_scale_init_value: Optional[float] = 1e-4,
    ) -> None:
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)

        self.class_attention = ClassAttention(
            dim=dim,
            num_heads=num_heads,
            attention_dropout=attention_dropout,
            projection_dropout=dropout,
        )

        self.norm2 = nn.LayerNorm(dim)

        self.ffn = FeedForward(
            dim=dim,
            hidden_dim=ffn_dim,
            dropout=dropout,
        )

        if layer_scale_init_value is None:
            self.gamma1 = None
            self.gamma2 = None
        else:
            self.gamma1 = nn.Parameter(
                layer_scale_init_value * torch.ones(dim)
            )
            self.gamma2 = nn.Parameter(
                layer_scale_init_value * torch.ones(dim)
            )

    def forward(
        self,
        tokens: Tensor,
    ) -> Tensor:
        cls_token = tokens[:, :1]
        patch_tokens = tokens[:, 1:]

        attn_out = self.class_attention(
            self.norm1(tokens)
        )

        if self.gamma1 is not None:
            attn_out = attn_out * self.gamma1.view(
                1,
                1,
                -1,
            )

        cls_token = cls_token + attn_out

        ffn_out = self.ffn(
            self.norm2(cls_token)
        )

        if self.gamma2 is not None:
            ffn_out = ffn_out * self.gamma2.view(
                1,
                1,
                -1,
            )

        cls_token = cls_token + ffn_out

        tokens = torch.cat(
            [
                cls_token,
                patch_tokens,
            ],
            dim=1,
        )

        return tokens


class DinoLayerWeightedFusion(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        layer_indices: Sequence[int],
        init: str = "last",
        temperature: float = 1.0,
    ) -> None:
        super().__init__()

        if len(layer_indices) < 2:
            raise ValueError(
                "DinoLayerWeightedFusion requires at least two layers."
            )
        if temperature <= 0:
            raise ValueError("layer_fusion_temperature must be greater than 0")

        self.layer_indices = list(layer_indices)
        self.temperature = temperature
        self.layer_norms = nn.ModuleList(
            nn.LayerNorm(feature_dim)
            for _ in self.layer_indices
        )

        logits = torch.zeros(len(self.layer_indices))
        if init == "last":
            logits.fill_(-2.0)
            logits[-1] = 2.0
        elif init == "uniform":
            pass
        else:
            raise ValueError(
                "layer_fusion_init must be either 'last' or 'uniform'"
            )

        self.layer_logits = nn.Parameter(logits)

    def get_weights(self) -> Tensor:
        return torch.softmax(
            self.layer_logits / self.temperature,
            dim=0,
        )

    def forward(
        self,
        tokens_by_layer: Sequence[Tensor],
    ) -> Tensor:
        if len(tokens_by_layer) != len(self.layer_indices):
            raise ValueError(
                f"Expected {len(self.layer_indices)} token tensors, "
                f"got {len(tokens_by_layer)}."
            )

        weights = self.get_weights()
        fused_tokens = None

        for index, tokens in enumerate(tokens_by_layer):
            tokens = self.layer_norms[index](tokens)
            weighted_tokens = tokens * weights[index]

            if fused_tokens is None:
                fused_tokens = weighted_tokens
            else:
                fused_tokens = fused_tokens + weighted_tokens

        if fused_tokens is None:
            raise RuntimeError("No DINO tokens were provided for fusion.")

        return fused_tokens


class DinoCaiTAttributeClassifier(nn.Module):
    """
    DINO + CaiT Class-Attention 属性分类模型。

    流程：
        image
          ↓
        DINO backbone
          ↓
        CLS token + patch tokens
          ↓
        CaiT Class-Attention Blocks
            只更新 CLS token
          ↓
        final CLS token
          ↓
        classifier
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov2-base",
        num_classes: int = 4,
        num_encoder_layers: int = 2,
        num_attention_heads: Optional[int] = None,
        encoder_ffn_dim: Optional[int] = None,
        encoder_dropout: float = 0.1,
        attention_dropout: float = 0.0,
        layer_scale_init_value: Optional[float] = 1e-4,
        hidden_dims: Optional[List[int]] = None,
        classifier_dropout: float = 0.2,
        freeze_backbone: bool = True,
        dino_layer_index: int = -1,
        dino_layer_indices: Optional[Sequence[int]] = None,
        layer_fusion_init: str = "last",
        layer_fusion_temperature: float = 1.0,
    ) -> None:
        super().__init__()

        model_name = resolve_model_name(model_name)

        self.model_name = model_name
        self.num_classes = num_classes
        self.num_encoder_layers = num_encoder_layers
        self.freeze_backbone = freeze_backbone
        self.dino_layer_index = dino_layer_index
        self.dino_layer_indices = (
            list(dino_layer_indices)
            if dino_layer_indices
            else []
        )

        if self.dino_layer_index < -1:
            raise ValueError(
                "dino_layer_index must be -1 or a non-negative block index"
            )
        for layer_index in self.dino_layer_indices:
            if layer_index < -1:
                raise ValueError(
                    "dino_layer_indices must contain -1 or non-negative "
                    "block indices"
                )
        self.backbone = build_backbone(model_name)

        if not hasattr(self.backbone.config, "hidden_size"):
            raise ValueError(
                f"Backbone config has no hidden_size: {model_name}"
            )

        self.feature_dim = int(
            self.backbone.config.hidden_size
        )

        self.layer_fusion = (
            DinoLayerWeightedFusion(
                feature_dim=self.feature_dim,
                layer_indices=self.dino_layer_indices,
                init=layer_fusion_init,
                temperature=layer_fusion_temperature,
            )
            if len(self.dino_layer_indices) > 1
            else None
        )

        self.task_cls = nn.Parameter(
            torch.zeros(1, 1, self.feature_dim)
        )

        nn.init.trunc_normal_(
            self.task_cls,
            std=0.02,
        )

        self.num_register_tokens = int(
            getattr(
                self.backbone.config,
                "num_register_tokens",
                0,
            )
            or 0
        )

        if num_attention_heads is None:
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
        self.encoder_dropout = encoder_dropout
        self.attention_dropout = attention_dropout
        self.layer_scale_init_value = layer_scale_init_value

        self.class_attention_blocks = nn.ModuleList(
            [
                CaiTClassAttentionBlock(
                    dim=self.feature_dim,
                    num_heads=self.num_attention_heads,
                    ffn_dim=self.encoder_ffn_dim,
                    attention_dropout=self.attention_dropout,
                    dropout=self.encoder_dropout,
                    layer_scale_init_value=self.layer_scale_init_value,
                )
                for _ in range(self.num_encoder_layers)
            ]
        )

        self.task_output_norm = nn.LayerNorm(
            self.feature_dim
        )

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

    def train(
        self,
        mode: bool = True,
    ):
        super().train(mode)

        if self.freeze_backbone:
            self.backbone.eval()

        return self

    def get_trainable_parameters(self):
        return (
            param
            for param in self.parameters()
            if param.requires_grad
        )

    def get_layer_fusion_parameters(self):
        if self.layer_fusion is None:
            return ()

        return tuple(
            param
            for param in self.layer_fusion.parameters()
            if param.requires_grad
        )

    def get_layer_fusion_summary(self) -> Optional[Dict[str, object]]:
        if self.layer_fusion is None:
            return None

        weights = (
            self.layer_fusion
            .get_weights()
            .detach()
            .cpu()
            .tolist()
        )

        return {
            "layer_indices": self.layer_fusion.layer_indices,
            "weights": weights,
            "temperature": self.layer_fusion.temperature,
        }

    def extract_dino_tokens_from_layer(
        self,
        pixel_values: Tensor,
        layer_index: int,
    ) -> Tensor:
        context = (
            torch.no_grad()
            if self.freeze_backbone
            else nullcontext()
        )

        with context:
            if layer_index == -1:
                outputs = self.backbone(
                    pixel_values=pixel_values,
                )
                last_hidden_state = cast(
                    Tensor,
                    outputs.last_hidden_state,
                )
                patch_tokens = last_hidden_state[
                    :,
                    1 + self.num_register_tokens:,
                ]
            elif hasattr(
                self.backbone,
                "get_intermediate_patch_tokens",
            ):
                outputs = self.backbone.get_intermediate_patch_tokens(
                    pixel_values=pixel_values,
                    layer_index=layer_index,
                )
                patch_tokens = cast(
                    Tensor,
                    outputs.last_hidden_state,
                )
            else:
                outputs = self.backbone(
                    pixel_values=pixel_values,
                    output_hidden_states=True,
                )
                hidden_states = outputs.hidden_states
                hidden_state_index = layer_index + 1

                if hidden_state_index >= len(hidden_states):
                    raise ValueError(
                        f"dino_layer_index={layer_index} "
                        f"is out of range for "
                        f"{len(hidden_states) - 1} DINO layers."
                    )

                patch_tokens = hidden_states[hidden_state_index][
                    :,
                    1 + self.num_register_tokens:,
                ]

        if patch_tokens.size(1) == 0:
            raise RuntimeError(
                "No patch tokens were extracted from the backbone. "
                f"patch_tokens shape: "
                f"{tuple(patch_tokens.shape)}, "
                f"num_register_tokens: {self.num_register_tokens}"
            )

        return patch_tokens

    def extract_dino_tokens(
        self,
        pixel_values: Tensor,
    ) -> Tensor:
        if self.layer_fusion is None:
            layer_index = (
                self.dino_layer_indices[0]
                if len(self.dino_layer_indices) == 1
                else self.dino_layer_index
            )
            return self.extract_dino_tokens_from_layer(
                pixel_values=pixel_values,
                layer_index=layer_index,
            )

        tokens_by_layer = [
            self.extract_dino_tokens_from_layer(
                pixel_values=pixel_values,
                layer_index=layer_index,
            )
            for layer_index in self.dino_layer_indices
        ]

        return self.layer_fusion(tokens_by_layer)

    def extract_features(
        self,
        pixel_values: Tensor,
    ) -> Tensor:
        """
        返回经过 Class-Attention 更新后的 CLS 特征:

            [batch_size, feature_dim]

        tokens:
            [task_CLS, patch_1, patch_2, ...]
        """

        tokens = self.extract_dino_tokens(pixel_values)

        batch_size = tokens.size(0)

        task_cls = self.task_cls.expand(batch_size, -1, -1)

        tokens = torch.cat([task_cls, tokens], dim=1)

        for block in self.class_attention_blocks:
            tokens = block(tokens)

        cls_feature = tokens[:, 0]

        cls_feature = self.task_output_norm(
            cls_feature
        )

        return cls_feature

    def forward(
        self,
        pixel_values: Tensor,
        return_features: bool = False,
    ) -> Union[Tensor, Dict[str, Tensor]]:
        features = self.extract_features(
            pixel_values
        )

        logits = self.classifier(
            features
        )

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
    attention_dropout: float = 0.0,
    layer_scale_init_value: Optional[float] = 1e-4,
    hidden_dims: Optional[List[int]] = None,
    classifier_dropout: float = 0.2,
    freeze_backbone: bool = True,
    dino_layer_index: int = -1,
    dino_layer_indices: Optional[Sequence[int]] = None,
    layer_fusion_init: str = "last",
    layer_fusion_temperature: float = 1.0,
) -> DinoCaiTAttributeClassifier:
    return DinoCaiTAttributeClassifier(
        model_name=model_name,
        num_classes=num_classes,
        num_encoder_layers=num_encoder_layers,
        num_attention_heads=num_attention_heads,
        encoder_ffn_dim=encoder_ffn_dim,
        encoder_dropout=encoder_dropout,
        attention_dropout=attention_dropout,
        layer_scale_init_value=layer_scale_init_value,
        hidden_dims=hidden_dims,
        classifier_dropout=classifier_dropout,
        freeze_backbone=freeze_backbone,
        dino_layer_index=dino_layer_index,
        dino_layer_indices=dino_layer_indices,
        layer_fusion_init=layer_fusion_init,
        layer_fusion_temperature=layer_fusion_temperature,
    )


if __name__ == "__main__":
    model = build_model(
        model_name="facebook/dinov2-base",
        num_classes=4,
        num_encoder_layers=2,
        num_attention_heads=12,
        encoder_ffn_dim=1536,
        encoder_dropout=0.1,
        attention_dropout=0.0,
        layer_scale_init_value=1e-4,
        hidden_dims=[512],
        classifier_dropout=0.2,
        freeze_backbone=True,
        dino_layer_index=-1,
        dino_layer_indices=None,
        layer_fusion_init="last",
        layer_fusion_temperature=1.0,
    )

    print(model)
    print(f"model_name: {model.model_name}")
    print(f"feature_dim: {model.feature_dim}")
    print(f"dino_layer_index: {model.dino_layer_index}")
    print(f"dino_layer_indices: {model.dino_layer_indices}")
    print(f"num_classes: {model.num_classes}")
    print(f"num_encoder_layers: {model.num_encoder_layers}")
    print(f"num_attention_heads: {model.num_attention_heads}")
    print(f"encoder_ffn_dim: {model.encoder_ffn_dim}")
    print(f"num_register_tokens: {model.num_register_tokens}")
    print(f"freeze_backbone: {model.freeze_backbone}")
