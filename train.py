from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm

from dataset import build_dataloaders
from models.dino_attention import build_model as build_attention_model
from models.dino_simple import (
    build_image_processor,
    build_model as build_simple_model,
    resolve_model_name,
)


CATEGORY_NAME = "pipe_elbow"
ATTRIBUTE_NAME = "material_appearance"

DEFAULT_OUTPUT_DIR = (
    Path("outputs")
    / "models"
    / CATEGORY_NAME
    / ATTRIBUTE_NAME
)

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if (
        device_arg == "cuda"
        and not torch.cuda.is_available()
    ):
        print(
            "CUDA requested but not available. "
            "Using CPU instead."
        )
        return torch.device("cpu")

    return torch.device(device_arg)


def move_batch_to_device(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return {
        "pixel_values": batch["pixel_values"].to(device),
        "labels": batch["labels"].to(device),
    }


def is_best_metric_improved(
    current_metrics: Dict[str, float],
    best_f1: float,
    best_loss: float,
) -> bool:
    current_f1 = current_metrics["f1_macro"]
    current_loss = current_metrics["loss"]

    if current_f1 > best_f1:
        return True

    if current_loss < best_loss:
        return True

    return False


def is_best_f1_improved(
    current_metrics: Dict[str, float],
    best_f1: float,
) -> bool:
    return current_metrics["f1_macro"] > best_f1


def compute_metrics(
    labels,
    preds,
) -> Dict[str, float]:
    labels = np.asarray(labels)
    preds = np.asarray(preds)

    return {
        "acc": float(
            accuracy_score(labels, preds)
        ),
        "precision_macro": float(
            precision_score(
                labels,
                preds,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                labels,
                preds,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                labels,
                preds,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                labels,
                preds,
                average="weighted",
                zero_division=0,
            )
        ),
    }


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()

    total_loss = 0.0
    all_labels = []
    all_preds = []

    for batch in tqdm(
        loader,
        desc="train",
        leave=False,
    ):
        batch = move_batch_to_device(
            batch,
            device,
        )

        pixel_values = batch["pixel_values"]
        labels = batch["labels"]

        optimizer.zero_grad()

        logits = model(pixel_values)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        preds = torch.argmax(
            logits,
            dim=-1,
        )

        total_loss += (
            loss.item()
            * labels.size(0)
        )

        all_labels.extend(
            labels.detach().cpu().tolist()
        )
        all_preds.extend(
            preds.detach().cpu().tolist()
        )

    avg_loss = total_loss / max(
        len(loader.dataset),
        1,
    )

    metrics = compute_metrics(
        all_labels,
        all_preds,
    )
    metrics["loss"] = float(avg_loss)

    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    desc: str,
):
    model.eval()

    total_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []

    for batch in tqdm(
        loader,
        desc=desc,
        leave=False,
    ):
        batch = move_batch_to_device(
            batch,
            device,
        )

        pixel_values = batch["pixel_values"]
        labels = batch["labels"]

        logits = model(pixel_values)
        loss = criterion(logits, labels)

        probs = torch.softmax(
            logits,
            dim=-1,
        )
        preds = torch.argmax(
            logits,
            dim=-1,
        )

        total_loss += (
            loss.item()
            * labels.size(0)
        )

        all_labels.extend(
            labels.detach().cpu().tolist()
        )
        all_preds.extend(
            preds.detach().cpu().tolist()
        )
        all_probs.extend(
            probs.detach().cpu().tolist()
        )

    avg_loss = total_loss / max(
        len(loader.dataset),
        1,
    )

    metrics = compute_metrics(
        all_labels,
        all_preds,
    )
    metrics["loss"] = float(avg_loss)

    return (
        metrics,
        all_labels,
        all_preds,
        all_probs,
    )


def print_metrics(
    prefix: str,
    metrics: Dict[str, float],
) -> None:
    print(
        f"{prefix}: "
        f"loss={metrics['loss']:.4f} "
        f"acc={metrics['acc']:.4f} "
        f"precision_macro="
        f"{metrics['precision_macro']:.4f} "
        f"recall_macro="
        f"{metrics['recall_macro']:.4f} "
        f"f1_macro="
        f"{metrics['f1_macro']:.4f} "
        f"f1_weighted="
        f"{metrics['f1_weighted']:.4f}"
    )


def save_json(
    data: Any,
    path: Path,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    category_name: str,
    attribute_name: str,
    model_type: str,
    model_name: str,
    num_classes: int,
    label2id,
    id2label,
    class_weights: torch.Tensor,
    val_metrics: Dict[str, float],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "epoch": epoch,
        "category_name": category_name,
        "attribute_name": attribute_name,
        "model_type": model_type,
        "model_name": model_name,
        "num_classes": num_classes,
        "label2id": label2id,
        "id2label": id2label,
        "class_weights": (
            class_weights
            .detach()
            .cpu()
        ),
        "model_state_dict": (
            model.state_dict()
        ),
        "classifier_state_dict": (
            model.classifier.state_dict()
        ),
        "optimizer_state_dict": (
            optimizer.state_dict()
        ),
        "val_metrics": val_metrics,
        "args": vars(args),
    }

    torch.save(
        checkpoint,
        path,
    )


def build_test_predictions_df(
    info,
    labels,
    preds,
    probs,
):
    test_df = info["test_df"].copy()

    id2label = info["id2label"]

    pred_labels = [
        id2label[int(x)]
        for x in preds
    ]
    true_labels = [
        id2label[int(x)]
        for x in labels
    ]

    test_df["true_id"] = labels
    test_df["pred_id"] = preds
    test_df["true_label"] = true_labels
    test_df["pred_label"] = pred_labels
    test_df["correct"] = (
        test_df["true_id"]
        == test_df["pred_id"]
    )

    for class_id, class_name in id2label.items():
        test_df[f"prob_{class_name}"] = [
            row[int(class_id)]
            for row in probs
        ]

    return test_df


def build_selected_model(
    args: argparse.Namespace,
    model_name: str,
    num_classes: int,
) -> nn.Module:
    hidden_dims = [args.hidden_dim] if args.hidden_dim > 0 else [256]

    freeze_backbone = not args.unfreeze_backbone

    if args.model_type == "simple":
        model = build_simple_model(
            model_name=model_name,
            num_classes=num_classes,
            hidden_dims=hidden_dims,
            dropout=args.dropout,
            freeze_backbone=freeze_backbone,
            pooling=args.pooling,
        )

        return model

    if args.model_type == "attention":
        num_attention_heads = (
            args.num_attention_heads
            if args.num_attention_heads > 0
            else None
        )

        encoder_ffn_dim = (
            args.encoder_ffn_dim
            if args.encoder_ffn_dim > 0
            else None
        )

        model = build_attention_model(
            model_name=model_name,
            num_classes=num_classes,
            num_encoder_layers=args.num_encoder_layers,
            num_attention_heads=num_attention_heads,
            encoder_ffn_dim=encoder_ffn_dim,
            encoder_dropout=args.encoder_dropout,
            hidden_dims=hidden_dims,
            classifier_dropout=args.dropout,
            freeze_backbone=freeze_backbone,
        )

        return model

    raise ValueError(
        f"Unsupported model_type: "
        f"{args.model_type}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--category_name",
        type=str,
        default=CATEGORY_NAME,
    )
    parser.add_argument(
        "--attribute_name",
        type=str,
        default=ATTRIBUTE_NAME,
    )

    parser.add_argument(
        "--model_type",
        type=str,
        default="simple",
        choices=[
            "simple",
            "attention",
        ],
        help=(
            "simple: models/dino_simple.py; "
            "attention: models/dino_attention.py"
        ),
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="dinov3_vits16",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=512,
        help=(
            "MLP classifier hidden dimension. "
            "Set to 0 to use a linear classifier."
        ),
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
    )

    # dino_simple.py 使用的参数
    parser.add_argument(
        "--pooling",
        type=str,
        default="cls",
        choices=[
            "cls",
            "mean",
            "cls_mean",
        ],
        help=(
            "Only used when "
            "--model_type simple."
        ),
    )

    # dino_attention.py 使用的参数
    parser.add_argument(
        "--num_encoder_layers",
        type=int,
        default=2,
        help=(
            "Number of task-specific "
            "Transformer Encoder layers. "
            "Only used for attention model."
        ),
    )
    parser.add_argument(
        "--num_attention_heads",
        type=int,
        default=0,
        help=(
            "Number of attention heads. "
            "Set to 0 to let the model "
            "select automatically."
        ),
    )
    parser.add_argument(
        "--encoder_ffn_dim",
        type=int,
        default=0,
        help=(
            "Transformer FFN dimension. "
            "Set to 0 to let the model "
            "select automatically."
        ),
    )
    parser.add_argument(
        "--encoder_dropout",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--unfreeze_backbone",
        action="store_true",
        help=(
            "Train the DINO backbone. "
            "By default the backbone is frozen."
        ),
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=[
            "auto",
            "cpu",
            "cuda",
        ],
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--use_weighted_sampler",
        action="store_true",
    )
    parser.add_argument(
        "--disable_augmentation",
        action="store_true",
    )

    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=5,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = get_device(
        args.device
    )

    # 分开保存 simple 和 attention，
    # 防止同一个属性下的 checkpoint 相互覆盖。
    output_dir = (
        Path(args.output_dir)
        / args.model_type
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_name = resolve_model_name(
        args.model_name
    )

    print(f"Using device: {device}")
    print(f"Category: {args.category_name}")
    print(f"Attribute: {args.attribute_name}")
    print(f"Model type: {args.model_type}")
    print(f"DINO model: {model_name}")
    print(f"Output dir: {output_dir}")
    print(
        "Freeze backbone: "
        f"{not args.unfreeze_backbone}"
    )

    processor = build_image_processor(model_name)


    train_loader,val_loader,test_loader,info = build_dataloaders(
        category_name=args.category_name,
        attribute_name=args.attribute_name,
        processor=processor,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_weighted_sampler=args.use_weighted_sampler,
        seed=args.seed,
        enable_augmentation= not args.disable_augmentation,
    )

    num_classes = info["num_classes"]
    label2id = info["label2id"]
    id2label = info["id2label"]

    class_weights = (
        info["class_weights"]
        .to(device)
    )

    print(f"Label mapping: {label2id}")
    print(
        "Dataset sizes: "
        f"train={len(train_loader.dataset)}, "
        f"val={len(val_loader.dataset)}, "
        f"test={len(test_loader.dataset)}"
    )
    print(
        "Class weights: "
        f"{class_weights.detach().cpu().tolist()}"
    )

    model = build_selected_model(
        args=args,
        model_name=model_name,
        num_classes=num_classes,
    ).to(device)

    print(model)

    if args.model_type == "simple":
        print(
            "Simple model config: "
            f"pooling={args.pooling}, "
            f"hidden_dim={args.hidden_dim}"
        )
    else:
        print(
            "Attention model config: "
            f"num_encoder_layers="
            f"{args.num_encoder_layers}, "
            f"num_attention_heads="
            f"{args.num_attention_heads}, "
            f"encoder_ffn_dim="
            f"{args.encoder_ffn_dim}, "
            f"encoder_dropout="
            f"{args.encoder_dropout}, "
            f"hidden_dim="
            f"{args.hidden_dim}"
        )
    
    if not args.use_weighted_sampler:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights
        )
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.get_trainable_parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = -1

    epochs_without_improvement = 0
    history = []

    best_model_path = (
        output_dir
        / f"{args.attribute_name}_best.pt"
    )
    latest_model_path = (
        output_dir
        / f"{args.attribute_name}_latest.pt"
    )

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        print(
            f"\nEpoch {epoch}/{args.epochs}"
        )

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        (
            val_metrics,
            _,
            _,
            _,
        ) = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            desc="val",
        )

        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
        )

        print_metrics(
            f"epoch {epoch} train",
            train_metrics,
        )
        print_metrics(
            f"epoch {epoch} val",
            val_metrics,
        )

        save_checkpoint(
            path=latest_model_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            category_name=args.category_name,
            attribute_name=args.attribute_name,
            model_type=args.model_type,
            model_name=model_name,
            num_classes=num_classes,
            label2id=label2id,
            id2label=id2label,
            class_weights=class_weights,
            val_metrics=val_metrics,
            args=args,
        )

        improved = is_best_metric_improved(
            current_metrics=val_metrics,
            best_f1=best_val_f1,
            best_loss=best_val_loss
        )
        f1_improved = is_best_f1_improved(
            current_metrics=val_metrics,
            best_f1=best_val_f1,
        )

        if improved:
            epochs_without_improvement = 0

            if (
                val_metrics["loss"]
                < best_val_loss
            ):
                best_val_loss = (
                    val_metrics["loss"]
                )

        else:
            epochs_without_improvement += 1

            print(
                "No improvement for "
                f"{epochs_without_improvement} "
                "epoch(s). "
                f"Best val f1_macro="
                f"{best_val_f1:.4f}, "
                f"best val loss="
                f"{best_val_loss:.4f}, "
                f"best epoch="
                f"{best_epoch}."
            )

        if f1_improved:
            best_val_f1 = (
                val_metrics["f1_macro"]
            )
            best_epoch = epoch

            save_checkpoint(
                path=best_model_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                category_name=args.category_name,
                attribute_name=args.attribute_name,
                model_type=args.model_type,
                model_name=model_name,
                num_classes=num_classes,
                label2id=label2id,
                id2label=id2label,
                class_weights=class_weights,
                val_metrics=val_metrics,
                args=args,
            )

            print(
                "Saved best checkpoint to "
                f"{best_model_path}"
            )

        save_json(history,output_dir / "history.json")

        if epochs_without_improvement >= args.early_stop_patience:
            print(
                "Early stopping triggered. "
                "No improvement for "
                f"{args.early_stop_patience} "
                "consecutive epochs."
            )
            break

    if not best_model_path.exists():
        raise RuntimeError(
            "Best checkpoint was not created: "
            f"{best_model_path}"
        )

    checkpoint = torch.load(
        best_model_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    (
        test_metrics,
        test_labels,
        test_preds,
        test_probs,
    ) = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        desc="test",
    )

    print_metrics(
        "best checkpoint test",
        test_metrics,
    )
    print(f"Best epoch: {best_epoch}")

    cm = confusion_matrix(
        test_labels,
        test_preds,
        labels=list(range(num_classes)),
    ).tolist()

    final_metrics = {
        "category_name": args.category_name,
        "attribute_name": args.attribute_name,
        "model_type": args.model_type,
        "model_name": model_name,
        "best_epoch": best_epoch,
        "label2id": label2id,
        "id2label": id2label,
        "class_weights": (
            class_weights
            .detach()
            .cpu()
            .tolist()
        ),
        "test_metrics": test_metrics,
        "confusion_matrix": cm,
        "args": vars(args),
    }

    metrics_path = (
        output_dir
        / "metrics.json"
    )

    save_json(
        final_metrics,
        metrics_path,
    )

    test_pred_df = (
        build_test_predictions_df(
            info=info,
            labels=test_labels,
            preds=test_preds,
            probs=test_probs,
        )
    )

    test_pred_path = (
        output_dir
        / "test_predictions.csv"
    )

    test_pred_df.to_csv(
        test_pred_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Wrote metrics: {metrics_path}"
    )
    print(
        "Wrote test predictions: "
        f"{test_pred_path}"
    )


if __name__ == "__main__":
    main()
