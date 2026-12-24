# =============================================================================
# inference.py — BreedLens Dual-Model Inference Engine
# =============================================================================
#
# Loads two models:
#   1. Cow/Bovine model  — ConvNeXt-Tiny, 41 breeds (cows + buffaloes)
#   2. Buffalo specialist — EfficientNetV2-S, 7 buffalo breeds
#
# Ensemble logic:
#   - Run image through both models
#   - If buffalo model confidence > 70%, prefer it for its 7 breeds
#   - Otherwise use cow model (broader coverage)
#   - Return unified metadata from merged JSON sources
# =============================================================================

from __future__ import annotations

import sys
import io
import json
import os
import time
import difflib
from typing import Optional

# Fix Windows console encoding for emoji/unicode
if sys.platform == "win32":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms, models

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

COW_MODEL_PATH     = os.path.join(BASE_DIR, "models", "Indian_bovine_finetuned_model.pth")
BUFFALO_MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
COW_CLASSES_PATH   = os.path.join(BASE_DIR, "models", "cow_classes.json")

BOVINE_META_PATH   = os.path.join(BASE_DIR, "metadata", "bovine_breeds_metadata.json")
BUFFALO_META_PATH  = os.path.join(BASE_DIR, "metadata", "breed_db.json")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Image transforms (ImageNet normalization, 224×224)
# ---------------------------------------------------------------------------
_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# =============================================================================
# Metadata loader
# =============================================================================

class BreedMetadataStore:
    """
    Merges breed metadata from both JSON sources into a single
    dict keyed by folder_name (case-insensitive).
    """

    def __init__(self) -> None:
        self.db: dict[str, dict] = {}
        self._load_bovine()
        self._load_buffalo()
        print(f"[Metadata] Loaded {len(self.db)} total breed entries")

    def _load_bovine(self) -> None:
        """Load bovine_breeds_metadata.json (41 breeds from cow model)."""
        if not os.path.isfile(BOVINE_META_PATH):
            print(f"[Metadata] WARNING: {BOVINE_META_PATH} not found")
            return
        with open(BOVINE_META_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for breed in raw.get("breeds", []):
            key = breed.get("folder_name", "").strip()
            if key:
                self.db[key.lower()] = breed
        print(f"[Metadata] Loaded {len(raw.get('breeds', []))} breeds from bovine metadata")

    def _load_buffalo(self) -> None:
        """Load breed_db.json (7 buffalo breeds). Adds new entries, doesn't overwrite."""
        if not os.path.isfile(BUFFALO_META_PATH):
            print(f"[Metadata] WARNING: {BUFFALO_META_PATH} not found")
            return
        with open(BUFFALO_META_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        added = 0
        for key, breed in raw.items():
            norm = key.lower()
            if norm not in self.db:
                breed["folder_name"] = key
                self.db[norm] = breed
                added += 1
        print(f"[Metadata] Added {added} new breeds from buffalo metadata")

    def lookup(self, class_name: str) -> dict:
        """
        Look up breed metadata by class/folder name.
        Falls back to fuzzy matching if exact match fails.
        """
        norm = class_name.strip().lower()

        # Exact
        if norm in self.db:
            return self.db[norm]

        # Fuzzy
        keys = list(self.db.keys())
        matches = difflib.get_close_matches(norm, keys, n=1, cutoff=0.5)
        if matches:
            return self.db[matches[0]]

        # Fallback — return minimal dict
        return {
            "breed_name": class_name.replace("_", " ").title(),
            "description": "No metadata available for this breed.",
            "folder_name": class_name,
        }

    def get_all(self) -> list[dict]:
        """Return all breed entries."""
        return list(self.db.values())


# =============================================================================
# Model loaders
# =============================================================================

def _load_cow_model() -> tuple[torch.nn.Module, list[str]]:
    """
    Load the cow/bovine ConvNeXt-Tiny model (41 classes).
    Trained with timm's ConvNeXt — uses stem/stages/head naming.
    The .pth bundle contains: model_state_dict, classes, config, etc.
    Returns (model, class_names).
    """
    import timm

    # Load the full bundle
    bundle = torch.load(COW_MODEL_PATH, map_location=DEVICE, weights_only=False)

    # Get class names from bundle (preferred) or fallback to classes.json
    classes = bundle.get("classes", [])
    if not classes and os.path.isfile(COW_CLASSES_PATH):
        with open(COW_CLASSES_PATH, "r", encoding="utf-8") as f:
            classes = json.load(f)

    # Get model architecture from bundle config
    config = bundle.get("config", {})
    model_name = config.get("model_name", "convnext_tiny")
    drop_path_rate = config.get("drop_path_rate", 0.2)

    # Build ConvNeXt-Tiny using timm (matches training environment)
    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=len(classes),
        drop_path_rate=drop_path_rate,
    )

    # Load state dict (stored under 'model_state_dict' key)
    state_dict = bundle.get("model_state_dict", bundle.get("state_dict", {}))
    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()

    best_acc = bundle.get("best_acc", "N/A")
    print(f"[Model] Cow model loaded: {model_name}, {len(classes)} classes, "
          f"best_acc={best_acc}, device={DEVICE}")
    return model, classes


def _load_buffalo_model() -> tuple[Optional[torch.nn.Module], Optional[list[str]]]:
    """
    Load the buffalo specialist EfficientNetV2-S model (7 classes).
    Returns (model, class_names) or (None, None) if not found.
    """
    if not os.path.isfile(BUFFALO_MODEL_PATH):
        print(f"[Model] Buffalo model not found at {BUFFALO_MODEL_PATH}")
        return None, None

    bundle = torch.load(BUFFALO_MODEL_PATH, map_location=DEVICE, weights_only=False)

    class_names = bundle.get("class_names", [])
    label_map = bundle.get("label_map", {})
    state_dict = bundle.get("state_dict", {})
    model_name = bundle.get("model_name", "efficientnet_v2_s")

    if not class_names and label_map:
        class_names = sorted(label_map, key=label_map.get)

    num_classes = len(class_names)

    # Rebuild the EXACT BreedEfficientNetV2 architecture from model.py:
    #   self.features  = backbone.features (torchvision EfficientNetV2-S)
    #   self.avgpool   = AdaptiveAvgPool2d(1,1)
    #   self.classifier = Sequential(
    #       0: Flatten,
    #       1: Dropout(p=dropout),
    #       2: Linear(1280, 512),
    #       3: GELU,
    #       4: Dropout(p=dropout/2),
    #       5: Linear(512, num_classes),
    #   )
    from torchvision.models import efficientnet_v2_s

    class _BuffaloModel(torch.nn.Module):
        """
        Mirrors BreedEfficientNetV2 from model.py for state_dict compatibility.
        """
        def __init__(self, n_classes: int, dropout: float = 0.25):
            super().__init__()
            backbone = efficientnet_v2_s(weights=None)
            self.features = backbone.features
            self.avgpool = torch.nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = torch.nn.Sequential(
                torch.nn.Flatten(),                           # 0
                torch.nn.Dropout(p=dropout),                  # 1
                torch.nn.Linear(1280, 512),                   # 2
                torch.nn.GELU(),                              # 3
                torch.nn.Dropout(p=dropout / 2),              # 4
                torch.nn.Linear(512, n_classes),              # 5
            )

        def forward(self, x):
            x = self.features(x)
            x = self.avgpool(x)
            x = self.classifier(x)
            return x

    model = _BuffaloModel(num_classes)
    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()

    print(f"[Model] Buffalo model loaded: {model_name}, {num_classes} classes, device={DEVICE}")
    return model, class_names


# =============================================================================
# Prediction engine
# =============================================================================

class BreedPredictor:
    """
    Dual-model breed predictor with ensemble logic and metadata lookup.
    """

    BUFFALO_CONFIDENCE_THRESHOLD = 0.70  # Use buffalo model when this confident

    def __init__(self) -> None:
        print("=" * 60)
        print("  🐄🐃 BreedLens — Loading models...")
        print("=" * 60)

        self.metadata = BreedMetadataStore()

        # Load cow model (required)
        if os.path.isfile(COW_MODEL_PATH):
            self.cow_model, self.cow_classes = _load_cow_model()
        else:
            self.cow_model, self.cow_classes = None, []
            print("[Model] WARNING: Cow model not found — will use buffalo model only")

        # Load buffalo model (optional but preferred for buffalo breeds)
        self.buffalo_model, self.buffalo_classes = _load_buffalo_model()

        if self.cow_model is None and self.buffalo_model is None:
            raise FileNotFoundError(
                "No model files found! Place .pth files in the models/ directory."
            )

        print(f"\n[BreedLens] Ready — "
              f"Cow: {'✅' if self.cow_model else '❌'} ({len(self.cow_classes)} breeds) | "
              f"Buffalo: {'✅' if self.buffalo_model else '❌'} ({len(self.buffalo_classes)} breeds)")
        print("=" * 60)

    # ----- helpers -----

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """Convert PIL image → normalized tensor [1, 3, 224, 224]."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        return _transform(image).unsqueeze(0).to(DEVICE)

    def _infer(self, model: torch.nn.Module, tensor: torch.Tensor,
               class_names: list[str], top_k: int = 5) -> list[dict]:
        """
        Run inference and return top-k predictions as list of dicts.
        Each dict: { class_name, confidence, index }
        """
        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=1)[0]

        k = min(top_k, len(class_names))
        top_probs, top_indices = probs.topk(k)

        results = []
        for prob, idx in zip(top_probs, top_indices):
            results.append({
                "class_name": class_names[idx.item()],
                "confidence": round(prob.item(), 4),
                "index": idx.item(),
            })
        return results

    # ----- buffalo breed detection -----

    def _is_buffalo_breed(self, class_name: str) -> bool:
        """Check if a class name is in the buffalo model's class list."""
        if not self.buffalo_classes:
            return False
        norm = class_name.strip().lower()
        return any(norm == bc.lower() for bc in self.buffalo_classes)

    # ----- main prediction -----

    def predict(self, image: Image.Image) -> dict:
        """
        Run ensemble prediction on an image.

        Returns a dict with:
          breed_name, animal_type, confidence, description,
          origin, physical_traits, milking_capacity, utility,
          top5_cow, top5_buffalo, inference_time_ms, model_used
        """
        t0 = time.time()
        tensor = self._preprocess(image)

        # Run cow model
        cow_preds = []
        if self.cow_model is not None:
            cow_preds = self._infer(self.cow_model, tensor, self.cow_classes, top_k=5)

        # Run buffalo model
        buffalo_preds = []
        if self.buffalo_model is not None:
            buffalo_preds = self._infer(self.buffalo_model, tensor, self.buffalo_classes, top_k=5)

        # Ensemble decision
        final_class = ""
        final_confidence = 0.0
        model_used = "none"

        # Check if buffalo model is very confident
        if (buffalo_preds and
            buffalo_preds[0]["confidence"] >= self.BUFFALO_CONFIDENCE_THRESHOLD):
            final_class = buffalo_preds[0]["class_name"]
            final_confidence = buffalo_preds[0]["confidence"]
            model_used = "buffalo_specialist"
        elif cow_preds:
            final_class = cow_preds[0]["class_name"]
            final_confidence = cow_preds[0]["confidence"]
            model_used = "bovine_general"

            # If cow model predicts a buffalo breed AND buffalo model also
            # predicts the same breed with decent confidence, boost it
            if (buffalo_preds and
                self._is_buffalo_breed(final_class) and
                buffalo_preds[0]["class_name"].lower() == final_class.lower()):
                final_confidence = max(final_confidence,
                                       buffalo_preds[0]["confidence"])
                model_used = "ensemble"
        elif buffalo_preds:
            final_class = buffalo_preds[0]["class_name"]
            final_confidence = buffalo_preds[0]["confidence"]
            model_used = "buffalo_specialist"

        elapsed_ms = (time.time() - t0) * 1000

        # Look up metadata
        meta = self.metadata.lookup(final_class)

        # Determine animal type
        species = meta.get("species", "")
        if "bubalus" in species.lower() or "buffalo" in species.lower():
            animal_type = "buffalo"
        elif any(kw in species.lower() for kw in ("bos", "cattle", "cow")):
            animal_type = "cow"
        else:
            # Fallback: check if breed is in buffalo classes
            animal_type = "buffalo" if self._is_buffalo_breed(final_class) else "cow"

        # Build origin string
        origin_dict = meta.get("origin", {})
        if isinstance(origin_dict, dict):
            origin_str = origin_dict.get("state", "")
            if origin_dict.get("region"):
                origin_str += f", {origin_dict['region']}"
        else:
            origin_str = str(origin_dict)

        # Physical traits
        traits = meta.get("physical_traits", {})
        milking = meta.get("milking_capacity", {})

        # Format milking for display
        milking_display = {}
        if milking:
            milking_display = {
                "daily_yield_liters": milking.get("avg_daily_yield_litres",
                                                   milking.get("daily_yield_liters", "N/A")),
                "lactation_period_days": milking.get("lactation_length_days",
                                                      milking.get("lactation_period_days", "N/A")),
                "fat_content_percent": milking.get("fat_percentage",
                                                    milking.get("fat_content_percent", "N/A")),
                "annual_yield_liters": milking.get("avg_milk_per_lactation_litres",
                                                    milking.get("annual_yield_liters", "N/A")),
            }

        return {
            "breed_name": meta.get("breed_name", final_class.replace("_", " ").title()),
            "animal_type": animal_type,
            "confidence": final_confidence,
            "confidence_pct": round(final_confidence * 100, 1),
            "description": meta.get("description", ""),
            "origin": origin_str,
            "classification": meta.get("classification", ""),
            "primary_use": meta.get("primary_use", ""),
            "secondary_use": meta.get("secondary_use", ""),
            "temperament": meta.get("temperament", ""),
            "conservation_status": meta.get("conservation_status", ""),
            "physical_traits": traits,
            "milking_capacity": milking_display,
            "top5_cow": cow_preds,
            "top5_buffalo": buffalo_preds,
            "inference_time_ms": round(elapsed_ms, 1),
            "model_used": model_used,
        }


# =============================================================================
# Quick self-test
# =============================================================================

def _self_test():
    """Quick smoke test — create a dummy image, run prediction."""
    print("\n" + "=" * 60)
    print("  Running self-test...")
    print("=" * 60)

    predictor = BreedPredictor()

    # Create a dummy test image
    dummy = Image.new("RGB", (224, 224), (80, 60, 40))
    result = predictor.predict(dummy)

    print(f"\n  Breed    : {result['breed_name']}")
    print(f"  Type     : {result['animal_type']}")
    print(f"  Confidence: {result['confidence_pct']}%")
    print(f"  Model    : {result['model_used']}")
    print(f"  Time     : {result['inference_time_ms']} ms")
    print(f"  Origin   : {result['origin']}")

    if result["top5_cow"]:
        print(f"\n  Top-5 (Cow model):")
        for p in result["top5_cow"]:
            print(f"    {p['class_name']:25s} {p['confidence']*100:5.1f}%")

    if result["top5_buffalo"]:
        print(f"\n  Top-5 (Buffalo model):")
        for p in result["top5_buffalo"]:
            print(f"    {p['class_name']:25s} {p['confidence']*100:5.1f}%")

    print(f"\n  ✅ Self-test PASSED")
    print("=" * 60)


if __name__ == "__main__":
    _self_test()
