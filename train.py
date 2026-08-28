import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from models.attention import build_model as build_attention_model
from models.cait import build_model as build_cait_model
from models.mlp import build_model as build_simple_model
from models.dino import build_image_processor, resolve_model_name


CONFIG_PATH = Path(__file__).resolve().parent / "configs.json"


def load_config_defaults(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Training config not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    if not isinstance(config, dict):
        raise ValueError(
            f"Training config must be a JSON object: {config_path}"
        )

    return config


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


def get_task_state_dict(
    model: nn.Module,
) -> Dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
        if not name.startswith("backbone.")
    }


def load_task_checkpoint(
    model: nn.Module,
    checkpoint: Dict[str, Any],
) -> None:
    model.load_state_dict(
        checkpoint["task_model_state_dict"],
        strict=False,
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
        "checkpoint_type": "task_head_only",
        "excluded_state_prefixes": [
            "backbone.",
        ],
        "task_model_state_dict": get_task_state_dict(
            model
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

    if args.model_type == "cait":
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

        layer_scale_init_value = (
            args.layer_scale_init_value
            if args.layer_scale_init_value >= 0
            else None
        )

        model = build_cait_model(
            model_name=model_name,
            num_classes=num_classes,
            num_encoder_layers=args.num_encoder_layers,
            num_attention_heads=num_attention_heads,
            encoder_ffn_dim=encoder_ffn_dim,
            encoder_dropout=args.encoder_dropout,
            attention_dropout=args.attention_dropout,
            layer_scale_init_value=layer_scale_init_value,
            hidden_dims=hidden_dims,
            classifier_dropout=args.dropout,
            freeze_backbone=freeze_backbone,
            dino_layer_index=args.dino_layer_index,
            dino_layer_indices=args.dino_layer_indices,
            layer_fusion_init=args.layer_fusion_init,
            layer_fusion_temperature=args.layer_fusion_temperature,
        )

        return model

    raise ValueError(
        f"Unsupported model_type: "
        f"{args.model_type}"
    )


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(
        add_help=False,
    )
    config_parser.add_argument(
        "--config",
        type=str,
        default=None,
    )
    config_parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        choices=[
            "simple",
            "attention",
            "cait",
        ],
    )

    config_args, _ = config_parser.parse_known_args()
    config_path = (
        Path(config_args.config)
        if config_args.config
        else CONFIG_PATH
    )
    config_defaults = load_config_defaults(config_path)
    selected_model_type = (
        config_args.model_type
        or config_defaults.get("model_type", "cait")
    )

    def default(name: str, fallback: Any) -> Any:
        return config_defaults.get(name, fallback)


    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default=str(config_path),
        help="Path to a JSON training config.",
    )
    parser.add_argument(
        "--category_name",
        type=str,
        default=default("category_name", "pipe_elbow"),
    )
    parser.add_argument(
        "--attribute_name",
        type=str,
        default=default("attribute_name", "material_appearance"),
    )

    parser.add_argument(
        "--model_type",
        type=str,
        default=default("model_type", selected_model_type),
        choices=[
            "simple",
            "attention",
            "cait",
        ],
        help=(
            "simple: models/mlp.py; "
            "attention: models/attention.py; "
            "cait: models/cait.py"
        ),
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default=default("model_name", "dinov3_vits16"),
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=default("output_dir", "outputs"),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=default("epochs", 20),
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=default("batch_size", 16),
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=default("num_workers", 0),
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=default("lr", 1e-4),
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=default("weight_decay", 1e-4),
    )

    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=default("hidden_dim", 512),
        help=(
            "MLP classifier hidden dimension. "
            "Set to 0 to use a linear classifier."
        ),
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=default("dropout", 0.2),
    )

    # mlp.py 使用的参数
    parser.add_argument(
        "--pooling",
        type=str,
        default=default("pooling", "cls"),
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

    # attention.py 和 cait.py 使用的参数
    parser.add_argument(
        "--num_encoder_layers",
        type=int,
        default=default("num_encoder_layers", 2),
        help=(
            "Number of task-specific "
            "Transformer Encoder layers. "
            "Only used for attention and cait models."
        ),
    )
    parser.add_argument(
        "--num_attention_heads",
        type=int,
        default=default("num_attention_heads", 0),
        help=(
            "Number of attention heads. "
            "Set to 0 to let the model "
            "select automatically."
        ),
    )
    parser.add_argument(
        "--encoder_ffn_dim",
        type=int,
        default=default("encoder_ffn_dim", 0),
        help=(
            "Transformer FFN dimension. "
            "Set to 0 to let the model "
            "select automatically."
        ),
    )
    parser.add_argument(
        "--encoder_dropout",
        type=float,
        default=default("encoder_dropout", 0.2),
    )
    parser.add_argument(
        "--attention_dropout",
        type=float,
        default=default("attention_dropout", 0.0),
        help=(
            "Attention dropout. "
            "Only used for cait model."
        ),
    )
    parser.add_argument(
        "--layer_scale_init_value",
        type=float,
        default=default("layer_scale_init_value", 1e-4),
        help=(
            "Layer scale init value for cait model. "
            "Set to a negative value to disable layer scale."
        ),
    )
    parser.add_argument(
        "--dino_layer_index",
        type=int,
        default=default("dino_layer_index", -1),
        help=(
            "Single DINO block index used to extract tokens for cait. "
            "Set to -1 to use the final layer."
        ),
    )
    parser.add_argument(
        "--dino_layer_indices",
        type=int,
        nargs="*",
        default=default("dino_layer_indices", []),
        help=(
            "Optional DINO layer list for learned layer fusion. "
            "When two or more values are provided, cait learns a "
            "softmax-weighted sum of those layer patch tokens."
        ),
    )
    parser.add_argument(
        "--layer_fusion_init",
        type=str,
        default=default("layer_fusion_init", "last"),
        choices=[
            "last",
            "uniform",
        ],
        help=(
            "Initial layer fusion weights. Only used when "
            "--dino_layer_indices has at least two layers."
        ),
    )
    parser.add_argument(
        "--layer_fusion_temperature",
        type=float,
        default=default("layer_fusion_temperature", 1.0),
        help=(
            "Softmax temperature for learned layer fusion. Only used "
            "when --dino_layer_indices has at least two layers."
        ),
    )
    parser.add_argument(
        "--layer_fusion_lr",
        type=float,
        default=default("layer_fusion_lr", 0.0),
        help=(
            "Learning rate for learned layer fusion parameters. "
            "Set to 0 to use --lr."
        ),
    )

    parser.add_argument(
        "--unfreeze_backbone",
        action="store_true",
        default=default("unfreeze_backbone", False),
        help=(
            "Train the DINO backbone. "
            "By default the backbone is frozen."
        ),
    )

    parser.add_argument(
        "--device",
        type=str,
        default=default("device", "auto"),
        choices=[
            "auto",
            "cpu",
            "cuda",
        ],
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=default("seed", 42),
    )

    parser.add_argument(
        "--use_weighted_sampler",
        action="store_true",
        default=default("use_weighted_sampler", False),
    )
    parser.add_argument(
        "--disable_augmentation",
        action="store_true",
        default=default("disable_augmentation", False),
    )

    return parser.parse_args()


def build_optimizer(
    model: nn.Module,
    args: argparse.Namespace,
) -> torch.optim.Optimizer:
    fusion_params: List[nn.Parameter] = []

    if (
        args.model_type == "cait"
        and hasattr(model, "get_layer_fusion_parameters")
    ):
        fusion_params = list(
            model.get_layer_fusion_parameters()
        )

    if not fusion_params:
        return torch.optim.AdamW(
            model.get_trainable_parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    fusion_param_ids = {
        id(param)
        for param in fusion_params
    }
    base_params = [
        param
        for param in model.get_trainable_parameters()
        if id(param) not in fusion_param_ids
    ]
    fusion_lr = (
        args.layer_fusion_lr
        if args.layer_fusion_lr > 0
        else args.lr
    )

    return torch.optim.AdamW(
        [
            {
                "params": base_params,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
            },
            {
                "params": fusion_params,
                "lr": fusion_lr,
                "weight_decay": 0.0,
            },
        ]
    )


def get_layer_fusion_summary(
    model: nn.Module,
) -> Any:
    if hasattr(model, "get_layer_fusion_summary"):
        return model.get_layer_fusion_summary()

    return None


def plot_loss_curve(
    history: List[Dict[str, Any]],
    path: Path,
) -> None:
    if not history:
        return

    epochs = [
        item["epoch"]
        for item in history
    ]
    train_loss = [
        item["train"]["loss"]
        for item in history
    ]
    val_loss = [
        item["val"]["loss"]
        for item in history
    ]

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, ax = plt.subplots(
        figsize=(8, 5),
        dpi=150,
    )
    ax.plot(
        epochs,
        train_loss,
        marker="o",
        label="train_loss",
    )
    ax.plot(
        epochs,
        val_loss,
        marker="o",
        label="val_loss",
    )
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Training Loss")
    ax.grid(
        True,
        linestyle="--",
        alpha=0.35,
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_layer_fusion_weights(
    history: List[Dict[str, Any]],
    path: Path,
) -> None:
    fusion_history = [
        item.get("layer_fusion")
        for item in history
        if item.get("layer_fusion") is not None
    ]

    if not fusion_history:
        return

    layer_indices = fusion_history[0]["layer_indices"]
    epochs = [
        item["epoch"]
        for item in history
        if item.get("layer_fusion") is not None
    ]

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, ax = plt.subplots(
        figsize=(8, 5),
        dpi=150,
    )

    for weight_index, layer_index in enumerate(layer_indices):
        weights = [
            fusion["weights"][weight_index]
            for fusion in fusion_history
        ]
        ax.plot(
            epochs,
            weights,
            marker="o",
            label=f"layer {layer_index}",
        )

    ax.set_xlabel("epoch")
    ax.set_ylabel("softmax weight")
    ax.set_title("DINO Layer Fusion Weights")
    ax.set_ylim(0.0, 1.0)
    ax.grid(
        True,
        linestyle="--",
        alpha=0.35,
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_training_plots(
    history: List[Dict[str, Any]],
    model_dir: Path,
) -> None:
    plot_loss_curve(
        history,
        model_dir / "loss_curve.png",
    )
    plot_layer_fusion_weights(
        history,
        model_dir / "layer_fusion_weights.png",
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = get_device(
        args.device
    )

    # 分开保存 simple、attention 和 cait，
    # 防止同一个属性下的 checkpoint 相互覆盖。
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = Path(args.output_dir)/"models"/f"{args.category_name}"/f"{args.attribute_name}"/ f"{timestamp}"
    save_json(
        vars(args),
        model_dir / "model_config.json",
    )

    model_name = resolve_model_name(
        args.model_name
    )

    print(f"Using device: {device}")
    print(f"Category: {args.category_name}")
    print(f"Attribute: {args.attribute_name}")
    print(f"Model type: {args.model_type}")
    print(f"DINO model: {model_name}")
    print(f"Config: {args.config}")
    print(f"Output dir: {model_dir}")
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
    elif args.model_type == "attention":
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
    else:
        print(
            "CaiT model config: "
            f"num_encoder_layers="
            f"{args.num_encoder_layers}, "
            f"num_attention_heads="
            f"{args.num_attention_heads}, "
            f"encoder_ffn_dim="
            f"{args.encoder_ffn_dim}, "
            f"encoder_dropout="
            f"{args.encoder_dropout}, "
            f"attention_dropout="
            f"{args.attention_dropout}, "
            f"layer_scale_init_value="
            f"{args.layer_scale_init_value}, "
            f"dino_layer_index="
            f"{args.dino_layer_index}, "
            f"dino_layer_indices="
            f"{args.dino_layer_indices}, "
            f"layer_fusion_init="
            f"{args.layer_fusion_init}, "
            f"layer_fusion_temperature="
            f"{args.layer_fusion_temperature}, "
            f"layer_fusion_lr="
            f"{args.layer_fusion_lr}, "
            f"hidden_dim="
            f"{args.hidden_dim}"
        )
    
    if not args.use_weighted_sampler:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights
        )
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(
        model=model,
        args=args,
    )

    best_val_f1_macro = -float("inf")
    best_val_loss = float("inf")
    best_epoch = -1

    history = []

    best_model_path = (
        model_dir
        / f"{args.attribute_name}_best.pt"
    )
    latest_model_path = (
        model_dir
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
                "layer_fusion": get_layer_fusion_summary(model),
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
        print(
            f"epoch {epoch} eval_loss="
            f"{val_metrics['loss']:.4f} "
            f"eval_f1_macro="
            f"{val_metrics['f1_macro']:.4f}"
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

        val_f1_macro = val_metrics["f1_macro"]
        val_loss = val_metrics["loss"]
        improved = (val_f1_macro > best_val_f1_macro) or (val_f1_macro == best_val_f1_macro and val_loss < best_val_loss)

        if improved:
            best_val_f1_macro = val_f1_macro
            best_val_loss = val_loss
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
                f"{best_model_path} "
                f"(f1_macro={best_val_f1_macro:.4f})"
            )
        else:
            print(
                "No improvement. "
                f"Current val f1_macro="
                f"{val_f1_macro:.4f}, "
                f"best val f1_macro="
                f"{best_val_f1_macro:.4f}, "
                f"best epoch="
                f"{best_epoch}."
            )

        save_json(history,model_dir / "history.json")
        save_training_plots(
            history=history,
            model_dir=model_dir,
        )

    if not best_model_path.exists():
        raise RuntimeError(
            "Best checkpoint was not created: "
            f"{best_model_path}"
        )

    checkpoint = torch.load(
        best_model_path,
        map_location=device,
    )

    load_task_checkpoint(
        model,
        checkpoint,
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
    print(f"Best val f1_macro: {best_val_f1_macro:.4f}")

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
        "best_val_f1_macro": best_val_f1_macro,
        "label2id": label2id,
        "id2label": id2label,
        "class_weights": (
            class_weights
            .detach()
            .cpu()
            .tolist()
        ),
        "layer_fusion": get_layer_fusion_summary(model),
        "test_metrics": test_metrics,
        "confusion_matrix": cm,
        "args": vars(args),
    }

    metrics_path = (
        model_dir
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
        model_dir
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
