# =============================================================================
# dataset.py — Data loading, transforms, breed DB, class-balanced sampling
# =============================================================================
#
# Handles everything data-related for BreedVision AI:
#   • BreedDataset       — reads breed sub-folders as (image, label) pairs
#   • get_transforms()   — strong augmentation for train, clean for val/test
#   • get_dataloaders()  — stratified 70/15/15 split + WeightedRandomSampler
#   • load_breed_db()    — reads breed metadata JSON into a lookup dict
#   • get_breed_info()   — looks up a breed folder name in the metadata
#
# DataLoader: pin_memory + persistent_workers + prefetch_factor tuned for
# RTX 2050 (4GB VRAM, Ampere) via config.
# =============================================================================

import json
import os
import random
import difflib
from collections import Counter, defaultdict
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import numpy as np

import config
from utils import normalise_breed_name


# ── Label Map ─────────────────────────────────────────────────────────────────

def build_label_map(data_dir: str) -> dict:
    """
    Scan the data directory and build a {breed_name: index} mapping.
    Each sub-folder is treated as one breed class, sorted alphabetically
    for deterministic indexing.

    Args:
        data_dir: Path to the directory containing breed sub-folders.

    Returns:
        Dict mapping breed folder name to integer index.
    """
    classes = sorted(
        entry.name
        for entry in os.scandir(data_dir)
        if entry.is_dir()
    )
    label_map = {cls: idx for idx, cls in enumerate(classes)}
    print(f"[Dataset] Found {len(label_map)} breeds in {data_dir}")
    return label_map


# ── Dataset Class ─────────────────────────────────────────────────────────────

class BreedDataset(Dataset):
    """
    Reads breed-organised directory layout where each sub-folder
    is a breed class containing JPEG/PNG buffalo images.

    Layout:
        data_dir/
            Chhattisgarhi/
            chilika/
            gojri/
            ...
    """

    def __init__(self, data_dir: str, label_map: dict,
                 transform: Optional[transforms.Compose] = None) -> None:
        self.data_dir = data_dir
        self.label_map = label_map
        self.transform = transform
        self.samples: list[tuple[str, int]] = []

        for class_name, label_idx in label_map.items():
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    self.samples.append(
                        (os.path.join(class_dir, fname), label_idx)
                    )

    def __len__(self) -> int:
        """Return total number of samples."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Load and transform one image, return (tensor, label)."""
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            # Return a blank image if the file is corrupt
            image = Image.new("RGB", (config.IMAGE_SIZE, config.IMAGE_SIZE))
        if self.transform:
            image = self.transform(image)
        return image, label


# ── Transforms ────────────────────────────────────────────────────────────────

def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """
    Build the augmentation pipelines for buffalo breed images.

    Returns:
        (train_transform, val_transform) — strong augmentation for
        training and clean resize/crop for validation and test.
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                               saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.15)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_transform, val_transform


# ── DataLoaders ───────────────────────────────────────────────────────────────

def get_dataloaders(data_dir: str,
                    label_map: Optional[dict] = None
                    ) -> tuple[DataLoader, DataLoader, DataLoader, dict]:
    """
    Create stratified train/val/test DataLoaders with class-balanced sampling.

    Splitting strategy:
        70% train / 15% val / 15% test — stratified by breed so every
        breed is fairly represented in each split.

    The train loader uses WeightedRandomSampler to counter class imbalance
    (e.g. Gojri ~177 vs Kalahandi ~67).

    DataLoader tuning (RTX 2050):
        • BATCH_SIZE=16 physically, paired with ACCUMULATION_STEPS=2 in train.py
        • pin_memory=True — faster CPU→GPU transfer
        • persistent_workers=True — avoids respawning workers each epoch
        • prefetch_factor=2 — pre-loads next batch while GPU computes

    Args:
        data_dir: Path to the directory containing breed sub-folders.
        label_map: Optional pre-built {breed_name: index} map.

    Returns:
        (train_loader, val_loader, test_loader, label_map)
    """
    if label_map is None:
        label_map = build_label_map(data_dir)

    train_tf, val_tf = get_transforms()

    # Build full dataset to discover all samples and their labels
    full_dataset = BreedDataset(data_dir, label_map, transform=None)
    n_total = len(full_dataset)

    if n_total == 0:
        raise RuntimeError(f"No images found in {data_dir}. "
                           "Check that breed sub-folders contain .jpg/.png files.")

    # ── Stratified split ──────────────────────────────────────────────────────
    all_labels = [s[1] for s in full_dataset.samples]
    label_to_indices = defaultdict(list)
    for idx, lbl in enumerate(all_labels):
        label_to_indices[lbl].append(idx)

    train_idx = []
    val_idx = []
    test_idx = []
    rng = random.Random(config.RANDOM_SEED)

    for lbl, indices in label_to_indices.items():
        indices_copy = list(indices)
        rng.shuffle(indices_copy)
        n = len(indices_copy)
        n_train = int(n * config.TRAIN_SPLIT)
        n_val = int(n * config.VAL_SPLIT)
        train_idx.extend(indices_copy[:n_train])  # type: ignore[index]
        val_idx.extend(indices_copy[n_train:n_train + n_val])  # type: ignore[index]
        test_idx.extend(indices_copy[n_train + n_val:])  # type: ignore[index]

    # Print per-breed sample counts
    class_names = {v: k for k, v in label_map.items()}
    train_label_counts = Counter([all_labels[i] for i in train_idx])  # type: ignore[call-overload]
    print(f"\n[Dataset] Per-breed train sample counts:")
    for lbl_idx in sorted(train_label_counts.keys()):
        print(f"  {class_names[lbl_idx]}: {train_label_counts[lbl_idx]}")

    # ── WeightedRandomSampler for class balance ───────────────────────────────
    train_labels = [all_labels[i] for i in train_idx]
    class_counts = Counter(train_labels)  # type: ignore[call-overload]
    total_train = len(train_labels)
    class_weights = {int(c): total_train / count for c, count in class_counts.items()}
    sample_weights = [class_weights[int(lbl)] for lbl in train_labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    # ── Build DataLoaders ─────────────────────────────────────────────────────
    train_dataset = BreedDataset(data_dir, label_map, transform=train_tf)
    val_dataset = BreedDataset(data_dir, label_map, transform=val_tf)
    test_dataset = BreedDataset(data_dir, label_map, transform=val_tf)

    use_cuda = torch.cuda.is_available()
    num_workers = config.NUM_WORKERS
    pin_memory = config.PIN_MEMORY and use_cuda

    # Common DataLoader kwargs for optimal GPU utilization
    common_kwargs = dict(
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    if num_workers > 0:
        common_kwargs["persistent_workers"] = True
        common_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        Subset(train_dataset, train_idx),
        batch_size=config.BATCH_SIZE,
        sampler=sampler,
        **common_kwargs,
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_idx),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        **common_kwargs,
    )
    test_loader = DataLoader(
        Subset(test_dataset, test_idx),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        **common_kwargs,
    )

    print(f"\n[Dataset] Breeds   : {len(label_map)}")
    print(f"[Dataset] Total    : {n_total}")
    print(f"[Dataset] Train    : {len(train_idx)}")
    print(f"[Dataset] Val      : {len(val_idx)}")
    print(f"[Dataset] Test     : {len(test_idx)}")
    print(f"[DataLoader] batch_size={config.BATCH_SIZE} | "
          f"workers={num_workers} | pin_memory={pin_memory}")

    return train_loader, val_loader, test_loader, label_map


# ── Breed Database from JSON Metadata ─────────────────────────────────────────

def load_breed_db(metadata_path: Optional[str] = None,
                  cache_path: Optional[str] = None) -> dict:
    """
    Read the breed metadata JSON and build a normalised lookup dictionary.
    Caches the result as a simplified JSON for fast reloading.

    The JSON must have a 'breeds' array with entries containing:
        folder_name, breed_name, description, physical_traits,
        milking_capacity, origin, classification, primary_use, etc.

    Args:
        metadata_path: Path to the metadata JSON. Defaults to config.BREED_METADATA_JSON.
        cache_path: Path to the JSON cache. Defaults to config.BREED_DB_JSON.

    Returns:
        Dict mapping folder_name → {
            breed_name, description, classification, origin,
            physical_traits, milking_capacity, primary_use, etc.
        }
    """
    if metadata_path is None:
        metadata_path = config.BREED_METADATA_JSON
    if cache_path is None:
        cache_path = config.BREED_DB_JSON

    # Try loading from cache if newer than source
    if os.path.isfile(cache_path):
        src_mtime = os.path.getmtime(metadata_path) if os.path.isfile(metadata_path) else 0
        cache_mtime = os.path.getmtime(cache_path)
        if cache_mtime > src_mtime:
            with open(cache_path, "r", encoding="utf-8") as f:
                db = json.load(f)
            print(f"[BreedDB] Loaded {len(db)} entries from cache")
            return db

    if not os.path.isfile(metadata_path):
        print(f"[WARNING] Breed metadata JSON not found: {metadata_path}")
        return {}

    # Parse the metadata JSON
    with open(metadata_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    breeds = raw.get("breeds", [])
    db: dict[str, dict] = {}

    for breed in breeds:
        folder = breed.get("folder_name", "").strip()
        if not folder:
            continue

        db[folder] = {
            "breed_name": breed.get("breed_name", folder),
            "aliases": breed.get("aliases", []),
            "classification": breed.get("classification", "unknown"),
            "description": breed.get("description", ""),
            "origin": breed.get("origin", {}),
            "physical_traits": breed.get("physical_traits", {}),
            "milking_capacity": breed.get("milking_capacity", {}),
            "temperament": breed.get("temperament", ""),
            "primary_use": breed.get("primary_use", ""),
            "secondary_use": breed.get("secondary_use", ""),
            "conservation_status": breed.get("conservation_status", ""),
        }

    # Write cache
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)
    print(f"[BreedDB] Built {len(db)} entries from metadata, cached to {cache_path}")
    return db


def get_breed_info(class_name: str, breed_db: dict) -> dict:
    """
    Look up a breed folder name in the breed database and return
    structured breed information.

    Matching strategy (in priority order):
        1. Exact match on folder name
        2. Case-insensitive match
        3. difflib.get_close_matches fallback (cutoff=0.5)
        4. Graceful fallback for unknown classes

    Args:
        class_name: The folder name (e.g. 'Chhattisgarhi', 'gojri').
        breed_db: Dict returned by load_breed_db().

    Returns:
        Dict with keys: breed_name, description, classification,
        origin, physical_traits, milking_capacity, etc.
    """
    # 1. Exact match
    if class_name in breed_db:
        return breed_db[class_name]

    # 2. Case-insensitive match
    normalised = normalise_breed_name(class_name)
    for key in breed_db:
        if normalise_breed_name(key) == normalised:
            return breed_db[key]

    # 3. difflib fuzzy match
    all_keys = list(breed_db.keys())
    all_normalised = [normalise_breed_name(k) for k in all_keys]
    matches = difflib.get_close_matches(normalised, all_normalised, n=1, cutoff=0.5)
    if matches:
        idx = all_normalised.index(matches[0])
        return breed_db[all_keys[idx]]

    # 4. Unknown breed fallback
    return {
        "breed_name": class_name.replace("_", " ").title(),
        "description": "No metadata available for this breed.",
        "classification": "unknown",
        "origin": {},
        "physical_traits": {},
        "milking_capacity": {},
        "temperament": "",
        "primary_use": "",
        "secondary_use": "",
        "conservation_status": "",
    }
