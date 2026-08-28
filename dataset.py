import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


CATEGORY_NAME = "pipe_elbow"

DATA_ROOT = Path("data")
DATA_DIR = DATA_ROOT / CATEGORY_NAME
IMAGE_DIR = DATA_DIR / "processed"
ANNOTATION_PATH = DATA_DIR / "annotations.json"

DEFAULT_MODEL_NAME = "facebook/dinov2-base"

ATTRIBUTE_LABELS = {
    "main_ic": [0, 1],
    "backplane_slots": [0, 1],
    "lcd_screen": [0, 1],
    "power_components": [0, 1],
    "io_channel_array": [0, 1],
    "relay_array": [0, 1],
    "communication_ports": [0, 1],
    "heat_sink": [0, 1],
    "bend_angle": ["45_degree", "90_degree"],
    "surface_color": [
        "black",
        "white",
        "brown",
        "gray",
        "other",
    ],
    "material_appearance": ["metal_like", "plastic_like"],
    "connection_type": ["inner", "outer", "inner_outer", "welded"],
    "appearance_type": ["electronic_display", "mechanical_lever"],
    "pole_configuration": ["1p_plus_n", "3p_plus_n"],
    "reinforcement_ribs_visible": [0, 1],
    "smart_module_visible": [0, 1],
    "face_shield_visible": [0, 1],
    "color": [
        "red",
        "yellow",
        "blue",
        "white",
        "black",
        "orange",
        "green",
    ],
    "helmet_form": ["standard", "cold_weather"],
}


def load_annotations(annotation_path: Path) -> List[Dict[str, Any]]:
    with annotation_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_processed_image_name(image_name: str) -> str:
    return Path(image_name).stem + ".jpg"


def build_label_maps(attribute_name: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    if attribute_name not in ATTRIBUTE_LABELS:
        raise ValueError(f"Unsupported attribute_name: {attribute_name}")

    labels = ATTRIBUTE_LABELS[attribute_name]
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}

    return label2id, id2label


def build_samples_dataframe(
    category_name: str,
    attribute_name: str,
    annotation_path: Optional[Path] = None,
    image_dir: Optional[Path] = None,
) -> pd.DataFrame:
    if annotation_path is None:
        annotation_path = DATA_ROOT / category_name / "annotations.json"

    if image_dir is None:
        image_dir = DATA_ROOT / category_name / "processed"

    annotations = load_annotations(annotation_path)
    rows = []

    for item in annotations:
        annotation = item.get("annotation")

        if annotation is None:
            continue

        if attribute_name not in annotation:
            continue

        original_image_name = item["image_name"]
        processed_image_name = get_processed_image_name(original_image_name)
        processed_image_path = image_dir / processed_image_name

        if not processed_image_path.exists():
            continue

        row = {
            "index": item["index"],
            "category_name": category_name,
            "image_name": original_image_name,
            "image_path": str(processed_image_path),
            "attribute_name": attribute_name,
            "label_name": annotation.get(attribute_name, "unclear"),
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    if len(df) == 0:
        raise ValueError(
            f"No valid samples found. category={category_name}, attribute={attribute_name}"
        )

    df = df.reset_index(drop=True)
    return df


def allocate_split_counts(
    n: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[int, int, int]:
    if n <= 0:
        return 0, 0, 0

    if n == 1:
        return 1, 0, 0

    if n == 2:
        return 1, 0, 1

    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    n_test = n - n_train - n_val

    if n_val == 0 and val_ratio > 0:
        n_val = 1

    if n_test == 0 and test_ratio > 0:
        n_test = 1

    n_train = n - n_val - n_test

    if n_train <= 0:
        n_train = 1
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1

    return n_train, n_val, n_test


def split_dataframe_by_label(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> pd.DataFrame:
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"train_ratio + val_ratio + test_ratio must equal 1. Got {total}"
        )

    rng = random.Random(seed)
    split_map = {}

    for _, group_df in df.groupby("label_name"):
        indices = group_df.index.tolist()
        rng.shuffle(indices)

        n = len(indices)
        n_train, n_val, n_test = allocate_split_counts(
            n=n,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:n_train + n_val + n_test]

        for idx in train_indices:
            split_map[idx] = "train"

        for idx in val_indices:
            split_map[idx] = "val"

        for idx in test_indices:
            split_map[idx] = "test"

    out_df = df.copy()
    out_df["split"] = out_df.index.map(split_map)

    if out_df["split"].isna().any():
        raise RuntimeError("Some samples were not assigned to a split.")

    return out_df.reset_index(drop=True)


class AttributeImageDataset(Dataset):
    def __init__(
        self,
        samples: pd.DataFrame,
        processor,
        label2id: Dict[str, int],
        split: str,
        enable_augmentation: bool = True,
        flip_p: float = 0.5,
        crop_p: float = 0.5,
        crop_scale: Tuple[float, float] = (0.9, 1.0),
    ) -> None:
        self.samples = samples.reset_index(drop=True)
        self.processor = processor
        self.label2id = label2id
        self.split = split
        self.enable_augmentation = enable_augmentation
        self.flip_p = flip_p
        self.crop_p = crop_p
        self.crop_scale = crop_scale

        if self.split not in ["train", "val", "test"]:
            raise ValueError("split must be one of ['train', 'val', 'test']")

    def __len__(self) -> int:
        return len(self.samples)

    def random_light_crop(self, image: Image.Image) -> Image.Image:
        width, height = image.size

        scale = random.uniform(self.crop_scale[0], self.crop_scale[1])
        crop_width = max(1, int(width * scale))
        crop_height = max(1, int(height * scale))

        if crop_width >= width and crop_height >= height:
            return image

        left = random.randint(0, width - crop_width)
        top = random.randint(0, height - crop_height)
        right = left + crop_width
        bottom = top + crop_height

        image = image.crop((left, top, right, bottom))
        image = image.resize((width, height), Image.Resampling.LANCZOS)

        return image

    def apply_train_augmentation(self, image: Image.Image) -> Image.Image:
        if random.random() < self.flip_p:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        if random.random() < self.crop_p:
            image = self.random_light_crop(image)

        return image

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.samples.iloc[idx]

        image_path = Path(row["image_path"])
        image = Image.open(image_path).convert("RGB")

        if self.split == "train" and self.enable_augmentation:
            image = self.apply_train_augmentation(image)

        encoded = self.processor(
            images=image,
            return_tensors="pt",
        )

        label_name = row["label_name"]
        label_id = self.label2id[label_name]

        return {
            "pixel_values": encoded["pixel_values"].squeeze(0),
            "labels": torch.tensor(label_id, dtype=torch.long),
        }


def build_class_weights(
    labels: List[int],
    num_classes: int,
    smoothing: float = 1.0,
) -> torch.Tensor:
    label_tensor = torch.tensor(labels, dtype=torch.long)
    counts = torch.bincount(label_tensor, minlength=num_classes).float()

    weights = counts.sum() / (num_classes * (counts + smoothing))
    weights = weights / weights.mean()

    return weights

def build_weighted_sampler(
    labels: List[int],
    num_classes: int,
    seed: int = 42,
) -> WeightedRandomSampler:
    label_tensor = torch.tensor(labels, dtype=torch.long,)
    counts = torch.bincount(label_tensor, minlength=num_classes).float()

    if torch.any(counts == 0):
        missing_classes = torch.where(counts == 0)[0].tolist()
        raise ValueError(
            "Some classes have no samples in the training set: "
            f"{missing_classes}"
        )

    class_weights = 1.0 / counts
    sample_weights = class_weights[label_tensor]
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
        generator=generator,
    )

def summarize_split(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for split, split_df in df.groupby("split"):
        for label_name, label_df in split_df.groupby("label_name"):
            rows.append(
                {
                    "split": split,
                    "label_name": label_name,
                    "num_samples": len(label_df),
                }
            )

    return pd.DataFrame(rows)


def build_datasets(
    category_name: str,
    attribute_name: str,
    processor,
    annotation_path: Optional[Path] = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
    enable_augmentation: bool = True,
    flip_p: float = 0.5,
    crop_p: float = 0.5,
    crop_scale: Tuple[float, float] = (0.9, 1.0),
) -> Tuple[AttributeImageDataset, AttributeImageDataset, AttributeImageDataset, Dict[str, Any]]:
    image_dir = DATA_ROOT / category_name / "processed"
    output_dir = DATA_ROOT / category_name / "splits"
    label2id, id2label = build_label_maps(attribute_name)
    df = build_samples_dataframe(
        category_name=category_name,
        attribute_name=attribute_name,
        annotation_path=annotation_path,
        image_dir=image_dir,
    )

    df = df[df["label_name"].isin(label2id.keys())].copy().reset_index(drop=True)

    if len(df) == 0:
        raise ValueError(
            f"No samples left after filtering valid labels. attribute={attribute_name}"
        )

    df = split_dataframe_by_label(
        df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    df["label_id"] = df["label_name"].map(label2id)
    
    output_split_path = output_dir / f"{attribute_name}_split.csv"
    output_summary_path = output_dir / f"{attribute_name}_split_summary.csv"

    if output_split_path is not None:
        output_split_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_split_path, index=False, encoding="utf-8-sig")

    summary_df = summarize_split(df)

    if output_summary_path is not None:
        output_summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(output_summary_path, index=False, encoding="utf-8-sig")

    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    val_df = df[df["split"] == "val"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    train_dataset = AttributeImageDataset(
        samples=train_df,
        processor=processor,
        label2id=label2id,
        split="train",
        enable_augmentation=enable_augmentation,
        flip_p=flip_p,
        crop_p=crop_p,
        crop_scale=crop_scale,
    )

    val_dataset = AttributeImageDataset(
        samples=val_df,
        processor=processor,
        label2id=label2id,
        split="val",
        enable_augmentation=False,
    )

    test_dataset = AttributeImageDataset(
        samples=test_df,
        processor=processor,
        label2id=label2id,
        split="test",
        enable_augmentation=False,
    )

    train_labels = train_df["label_id"].tolist()

    class_weights = build_class_weights(
        labels=train_labels,
        num_classes=len(label2id),
    )

    info = {
        "category_name": category_name,
        "attribute_name": attribute_name,
        "label2id": label2id,
        "id2label": id2label,
        "num_classes": len(label2id),
        "class_weights": class_weights,
        "all_samples": df,
        "split_summary": summary_df,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
    }

    return train_dataset, val_dataset, test_dataset, info


def build_dataloaders(
    category_name: str,
    attribute_name: str,
    processor,
    batch_size: int = 16,
    num_workers: int = 0,
    use_weighted_sampler: bool = False,
    annotation_path: Optional[Path] = None,
    seed: int = 42,
    enable_augmentation: bool = True,
    flip_p: float = 0.5,
    crop_p: float = 0.5,
    crop_scale: Tuple[float, float] = (0.9, 1.0),
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    train_dataset, val_dataset, test_dataset, info = build_datasets(
        category_name=category_name,
        attribute_name=attribute_name,
        processor=processor,
        annotation_path=annotation_path,
        seed=seed,
        enable_augmentation=enable_augmentation,
        flip_p=flip_p,
        crop_p=crop_p,
        crop_scale=crop_scale,
    )

    train_sampler = None
    train_shuffle = True

    if use_weighted_sampler:
        train_labels = info["train_df"]["label_id"].tolist()
        train_sampler = build_weighted_sampler(
            labels=train_labels,
            num_classes=info["num_classes"],
        )
        train_shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader, info


if __name__ == "__main__":
    from models.dino import build_image_processor

    processor = build_image_processor(DEFAULT_MODEL_NAME)

    train_loader, val_loader, test_loader, info = build_dataloaders(
        category_name=CATEGORY_NAME,
        attribute_name="bend_angle",
        processor=processor,
        batch_size=8,
        enable_augmentation=True,
        flip_p=0.5,
        crop_p=0.5,
        crop_scale=(0.9, 1.0),
    )

    print("category_name:", info["category_name"])
    print("attribute_name:", info["attribute_name"])
    print("label2id:", info["label2id"])
    print("num_classes:", info["num_classes"])
    print("class_weights:", info["class_weights"])
    print("train size:", len(train_loader.dataset))
    print("val size:", len(val_loader.dataset))
    print("test size:", len(test_loader.dataset))
    print(info["split_summary"])

    batch = next(iter(train_loader))
    print("pixel_values:", batch["pixel_values"].shape)
    print("labels:", batch["labels"].shape)
