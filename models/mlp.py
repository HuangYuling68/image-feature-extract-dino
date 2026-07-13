from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, List, Optional, Union, cast

import torch
import torch.nn as nn
from torch import Tensor

from models.dino import MLPClassifierHead, build_backbone, resolve_model_name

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
