# =============================================================================
# predict.py — Structured single & batch prediction with breed info
# =============================================================================

import os
import time
from typing import Optional

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

import config
from model import build_model
from dataset import load_breed_db, get_breed_info
from utils import load_model_bundle


# ── Preprocessing ─────────────────────────────────────────────────────────────

def _get_inference_transform(image_size: Optional[int] = None):
    """Build the inference preprocessing pipeline."""
    if image_size is None:
        image_size = config.IMAGE_SIZE
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def _load_model_and_maps(model_path: Optional[str] = None, device: Optional[str] = None):
    """
    Load a model bundle and return (model, label_map, class_names, metadata).
    """
    if model_path is None:
        model_path = os.path.join(config.MODEL_SAVE_DIR, "best_model.pth")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    state_dict, label_map, class_names, metadata = load_model_bundle(
        model_path, device)

    model_name = metadata.get("model_name", config.MODEL_NAME)
    num_classes = len(class_names)

    model = build_model(model_name, num_classes)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, label_map, class_names, metadata


# ── Single Prediction ────────────────────────────────────────────────────────

def predict_single(image_path: str,
                   label_map: Optional[dict] = None,
                   breed_db: Optional[dict] = None,
                   model_path: Optional[str] = None,
                   model: Optional[torch.nn.Module] = None,
                   class_names: Optional[list] = None,
                   device: Optional[str] = None) -> dict:
    """
    Predict breed for a single buffalo image.

    Returns a structured dict:
        {
            predicted_class_raw: str,
            breed_name: str,
            confidence_pct: float,
            classification: str,
            origin_state: str,
            primary_use: str,
            description: str,
            physical_traits: dict,
            milking_capacity: dict,
            top5: list[dict],
            inference_time_ms: float,
        }
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model if not provided
    if model is None or class_names is None or label_map is None:
        model, label_map, class_names, metadata = _load_model_and_maps(
            model_path, device)

    # Load breed DB if not provided
    if breed_db is None:
        breed_db = load_breed_db()

    # Load and preprocess image
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        return {
            "error": f"Could not open image: {e}",
            "predicted_class_raw": "",
            "breed_name": "",
            "confidence_pct": 0.0,
            "classification": "",
            "origin_state": "",
            "primary_use": "",
            "description": "",
            "physical_traits": {},
            "milking_capacity": {},
            "top5": [],
            "inference_time_ms": 0.0,
        }

    transform = _get_inference_transform()
    tensor = transform(image).unsqueeze(0).to(device)

    # Inference
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    # Top-5 (or top-N if fewer classes)
    k = min(5, len(class_names))
    top5_probs, top5_indices = probs.topk(k)
    idx_to_class = {v: k for k, v in label_map.items()}

    top5_results = []
    for prob, idx in zip(top5_probs.cpu(), top5_indices.cpu()):
        cls_name = idx_to_class.get(idx.item(), f"class_{idx.item()}")
        info = get_breed_info(cls_name, breed_db)
        top5_results.append({
            "class": cls_name,
            "breed_name": info.get("breed_name", cls_name),
            "confidence_pct": round(prob.item() * 100, 2),
        })

    # Top-1
    pred_idx = top5_indices[0].item()
    pred_class = idx_to_class.get(pred_idx, f"class_{pred_idx}")
    pred_conf = round(top5_probs[0].item() * 100, 2)

    # Breed info
    info = get_breed_info(pred_class, breed_db)
    origin = info.get("origin", {})

    return {
        "predicted_class_raw": pred_class,
        "breed_name": info.get("breed_name", pred_class),
        "confidence_pct": pred_conf,
        "classification": info.get("classification", "unknown"),
        "origin_state": origin.get("state", "Unknown") if isinstance(origin, dict) else "Unknown",
        "primary_use": info.get("primary_use", ""),
        "description": info.get("description", ""),
        "physical_traits": info.get("physical_traits", {}),
        "milking_capacity": info.get("milking_capacity", {}),
        "temperament": info.get("temperament", ""),
        "conservation_status": info.get("conservation_status", ""),
        "top5": top5_results,
        "inference_time_ms": round(elapsed_ms, 2),
    }


# ── Batch Prediction ─────────────────────────────────────────────────────────

def predict_batch(image_paths: list,
                  model_path: Optional[str] = None,
                  breed_db: Optional[dict] = None,
                  device: Optional[str] = None) -> list:
    """
    Predict breeds for multiple buffalo images.

    Args:
        image_paths: List of image file paths.
        model_path: Path to model bundle .pth file.
        breed_db: Pre-loaded breed database dict.
        device: 'cuda' or 'cpu'.

    Returns:
        List of prediction dicts (same schema as predict_single).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model, label_map, class_names, metadata = _load_model_and_maps(
        model_path, device)

    if breed_db is None:
        breed_db = load_breed_db()

    results = []
    for path in image_paths:
        result = predict_single(
            path,
            label_map=label_map,
            breed_db=breed_db,
            model=model,
            class_names=class_names,
            device=device,
        )
        results.append(result)

    return results


# ── CLI helper ────────────────────────────────────────────────────────────────

def print_prediction(result: dict) -> None:
    """Pretty-print a prediction result dict."""
    print("\n" + "=" * 60)
    print(f"  🐃  Breed      : {result['breed_name']}")
    print(f"  📊  Confidence : {result['confidence_pct']}%")
    print(f"  🏷️  Type       : {result['classification']}")
    print(f"  🌍  Origin     : {result['origin_state']}")
    print(f"  🔧  Primary Use: {result['primary_use']}")
    print(f"  ⏱️  Inference  : {result['inference_time_ms']:.1f} ms")
    print("-" * 60)

    if result.get("description"):
        print(f"\n  📋 Description:")
        desc = result["description"]
        # Word-wrap at 70 chars
        words = desc.split()
        line = "     "
        for w in words:
            if len(line) + len(w) + 1 > 75:
                print(line)
                line = "     " + w
            else:
                line += " " + w if line.strip() else "     " + w
        if line.strip():
            print(line)

    traits = result.get("physical_traits", {})
    if traits:
        print(f"\n  🐃 Physical Traits:")
        if traits.get("coat_color"):
            print(f"     Coat Color  : {traits['coat_color']}")
        if traits.get("body_size"):
            print(f"     Body Size   : {traits['body_size']}")
        if traits.get("horn_shape"):
            print(f"     Horn Shape  : {traits['horn_shape']}")
        if traits.get("distinctive_features"):
            print(f"     Features    : {', '.join(traits['distinctive_features'][:3])}")

    milk = result.get("milking_capacity", {})
    if milk:
        print(f"\n  🥛 Milking Capacity:")
        if milk.get("avg_daily_yield_litres"):
            print(f"     Daily Yield : {milk['avg_daily_yield_litres']} L/day")
        if milk.get("fat_percentage"):
            print(f"     Fat Content : {milk['fat_percentage']}%")
        if milk.get("range_litres"):
            print(f"     Lactation   : {milk['range_litres']} L/lactation")

    if result.get("top5"):
        print(f"\n  📊 Top Predictions:")
        for item in result["top5"]:
            print(f"     {item['confidence_pct']:6.2f}%  {item['breed_name']}")

    print("=" * 60)
