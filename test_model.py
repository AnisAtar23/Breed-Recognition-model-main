# =============================================================================
# test_model.py — BreedVision AI  |  Complete Post-Training Test Suite
# =============================================================================
# Verifies every aspect of the trained model:
#   1. Model file loading and bundle integrity
#   2. Inference pipeline correctness
#   3. Breed database coverage
#   4. Prediction output structure
#   5. Held-out test-set accuracy (Top-1, Top-5, per-class, F1)
#   6. Edge case and robustness
#   7. Training history validation
#
# Usage:
#   python test_model.py                  # full suite
#   python test_model.py --skip-accuracy  # skip slow test-set scan
#   python test_model.py --quick          # sections 1-4 + 6-7 only
# =============================================================================

from __future__ import annotations

import os
import sys
import json
import time
import traceback
from typing import Optional

# ── Colour helpers (works on Windows 10+ and all Unix terminals) ─────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH    = os.path.join(BASE_DIR, "outputs", "models", "best_model.pth")
METADATA_PATH = os.path.join(BASE_DIR, "data", "buffaloes",
                              "buffalo_breeds_metadata.json")
HISTORY_PATH  = os.path.join(BASE_DIR, "outputs", "training_history.json")
DATA_DIR_HINT = os.path.join(BASE_DIR, "data", "buffaloes")

NUM_BREEDS = 7  # Expected number of buffalo breeds

# ── Global counters ───────────────────────────────────────────────────────────
PASS_COUNT = 0
FAIL_COUNT = 0
SKIP_COUNT = 0
RESULTS: list[tuple[str, str, str]] = []   # (status, name, reason)


# =============================================================================
# Output helpers
# =============================================================================

def _pass(name: str) -> None:
    global PASS_COUNT
    PASS_COUNT += 1
    RESULTS.append(("PASS", name, ""))
    print(f"  {GREEN}[PASS]{RESET}  {name}")


def _fail(name: str, reason: str = "") -> None:
    global FAIL_COUNT
    FAIL_COUNT += 1
    RESULTS.append(("FAIL", name, reason))
    print(f"  {RED}[FAIL]{RESET}  {name}")
    if reason:
        print(f"         {RED}→ {reason}{RESET}")


def _skip(name: str, reason: str = "") -> None:
    global SKIP_COUNT
    SKIP_COUNT += 1
    RESULTS.append(("SKIP", name, reason))
    print(f"  {YELLOW}[SKIP]{RESET}  {name}  ({reason})")


def _section(number: int, title: str) -> None:
    print(f"\n{CYAN}{BOLD}{'─'*60}{RESET}")
    print(f"{CYAN}{BOLD}  {number}. {title}{RESET}")
    print(f"{CYAN}{'─'*60}{RESET}")


def _info(msg: str) -> None:
    print(f"  {YELLOW}ℹ  {msg}{RESET}")


# =============================================================================
# SECTION 1 — Model Loading Tests
# =============================================================================

def test_model_loading() -> tuple:
    """
    Verify best_model.pth exists, loads cleanly, and contains all
    required metadata keys. Returns (model, label_map, class_names, bundle).
    """
    _section(1, "Model Loading Tests")

    # 1.1 File exists
    if not os.path.isfile(MODEL_PATH):
        _fail("best_model.pth exists", f"Not found → {MODEL_PATH}")
        _fail("All remaining loading tests", "Cannot continue without model file")
        return None, None, None, None
    size_mb = os.path.getsize(MODEL_PATH) / (1024 ** 2)
    _pass(f"best_model.pth exists  ({size_mb:.1f} MB)")

    # 1.2 Bundle loads
    import torch
    try:
        bundle = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        _pass("Bundle loads without errors")
    except Exception as exc:
        _fail("Bundle loads without errors", str(exc))
        return None, None, None, None

    # 1.3 label_map — exactly NUM_BREEDS classes
    label_map: Optional[dict] = bundle.get("label_map")
    n_lm = len(label_map) if label_map else 0
    if label_map and n_lm == NUM_BREEDS:
        _pass(f"label_map present — {n_lm} breeds")
    elif label_map:
        _fail(f"label_map has {NUM_BREEDS} breeds", f"Found {n_lm}")
    else:
        _fail("label_map present in bundle", "Key 'label_map' missing")

    # 1.4 class_names — exactly NUM_BREEDS entries
    class_names: Optional[list] = bundle.get("class_names")
    n_cn = len(class_names) if class_names else 0
    if class_names and n_cn == NUM_BREEDS:
        _pass(f"class_names present — {n_cn} entries")
    elif class_names:
        _fail(f"class_names has {NUM_BREEDS} entries", f"Found {n_cn}")
    else:
        _fail("class_names present in bundle", "Key 'class_names' missing")

    # 1.5 Metadata: model_name + image_size
    model_name  = bundle.get("model_name")
    image_size  = bundle.get("image_size")
    if model_name and image_size:
        _pass(f"Metadata OK — model={model_name}, image_size={image_size}")
    else:
        _fail("Metadata (model_name + image_size)",
              f"model_name={model_name!r}, image_size={image_size!r}")

    # 1.6 state_dict present and non-empty
    state_dict = bundle.get("state_dict")
    n_sd = len(state_dict) if state_dict else 0
    if state_dict and n_sd > 0:
        _pass(f"state_dict present — {n_sd} parameter tensors")
    else:
        _fail("state_dict present and non-empty", f"n_tensors={n_sd}")

    # 1.7 val_accuracy recorded in bundle
    saved_val_acc = bundle.get("val_accuracy") or bundle.get("best_val_acc")
    if saved_val_acc is not None:
        _pass(f"Saved val_accuracy = {saved_val_acc * 100:.2f}%")
    else:
        _skip("Saved val_accuracy in bundle", "Key not stored — non-critical")

    # 1.8 Model rebuilds and loads state_dict
    try:
        from model import build_model
        n_classes = n_lm if n_lm else NUM_BREEDS
        name = model_name or "efficientnet_v2_s"
        model = build_model(name, n_classes)
        model.load_state_dict(state_dict)
        model.eval()
        _pass(f"Model rebuilt ({name}) and state_dict loaded")
    except Exception as exc:
        _fail("Model rebuilt and state_dict loaded", str(exc))
        return None, label_map, class_names, bundle

    return model, label_map, class_names, bundle


# =============================================================================
# SECTION 2 — Inference Pipeline Tests
# =============================================================================

def test_inference(model) -> None:
    """
    Verify forward pass shape, probability correctness, GPU OOM safety,
    and AMP consistency.
    """
    _section(2, "Inference Pipeline Tests")

    if model is None:
        _skip("All inference tests", "Model not loaded")
        return

    import torch
    from torch.amp import autocast

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _info(f"Running on: {device}" +
          (f"  ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    model = model.to(device).eval()

    # 2.1 Accepts 224×224 input
    dummy = torch.randn(1, 3, 224, 224, device=device)
    try:
        with torch.no_grad():
            out = model(dummy)
        _pass("Accepts 1×3×224×224 input tensor")
    except Exception as exc:
        _fail("Accepts 1×3×224×224 input", str(exc))
        model.to("cpu")
        return

    # 2.2 Output shape (1, NUM_BREEDS)
    if tuple(out.shape) == (1, NUM_BREEDS):
        _pass(f"Output shape = {tuple(out.shape)}")
    else:
        _fail(f"Output shape = (1, {NUM_BREEDS})", f"Got {tuple(out.shape)}")

    # 2.3 Softmax sums to 1.0 ± 1e-3
    probs      = torch.softmax(out, dim=1)
    prob_sum   = probs.sum().item()
    if abs(prob_sum - 1.0) < 1e-3:
        _pass(f"Softmax sum = {prob_sum:.6f}  (within 1e-3 of 1.0)")
    else:
        _fail("Softmax sums to 1.0", f"Got {prob_sum:.6f}")

    # 2.4 Top-1 confidence in [0, 100]
    top1_conf = probs.max().item() * 100
    if 0.0 <= top1_conf <= 100.0:
        _pass(f"Top-1 confidence = {top1_conf:.2f}%  (valid range)")
    else:
        _fail("Top-1 confidence in [0, 100]", f"Got {top1_conf:.2f}%")

    # 2.5 Top-5 are distinct classes (or top-N for fewer breeds)
    k = min(5, NUM_BREEDS)
    _, topk_idx = probs.topk(k, dim=1)
    topk_list = topk_idx[0].tolist()
    if len(set(topk_list)) == k:
        _pass(f"Top-{k} are {k} distinct class indices")
    else:
        _fail(f"Top-{k} are {k} distinct classes", f"Indices: {topk_list}")

    # 2.6 Batch inference — no OOM on 16 images
    try:
        batch = torch.randn(16, 3, 224, 224, device=device)
        with torch.no_grad():
            _ = model(batch)
        del batch
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _pass("Batch (16 images) runs without OOM")
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            _fail("Batch (16 images) no OOM",
                  "CUDA OOM — reduce BATCH_SIZE or enable AMP")
        else:
            _fail("Batch (16 images) no OOM", str(exc))

    # 2.7 AMP prediction matches FP32
    if device.type == "cuda":
        test_in = torch.randn(1, 3, 224, 224, device=device)
        with torch.no_grad():
            fp32_pred = model(test_in).argmax(dim=1).item()
        with torch.no_grad():
            with autocast(device_type="cuda", enabled=True):
                amp_pred = model(test_in).argmax(dim=1).item()
        if fp32_pred == amp_pred:
            _pass(f"AMP prediction matches FP32  (class {fp32_pred})")
        else:
            _fail("AMP matches FP32",
                  f"FP32 predicted class {fp32_pred}, AMP predicted {amp_pred}")
        del test_in
    else:
        _skip("AMP consistency test", "Running on CPU — AMP is CUDA-only")

    # 2.8 Inference speed benchmark (10 batches of 1)
    t0 = time.time()
    with torch.no_grad():
        for _ in range(10):
            _ = model(torch.randn(1, 3, 224, 224, device=device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.time() - t0) / 10 * 1000
    _pass(f"Average single-image inference = {elapsed_ms:.1f} ms")

    # 2.9 VRAM usage within budget for RTX 2050
    if device.type == "cuda":
        used_mb  = torch.cuda.memory_allocated(0) / (1024 ** 2)
        total_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
        pct = used_mb / total_mb * 100
        _info(f"VRAM after inference: {used_mb:.0f} MB / {total_mb:.0f} MB  ({pct:.1f}%)")
        if used_mb < total_mb * 0.85:
            _pass(f"VRAM usage {pct:.1f}% — within 85% budget")
        else:
            _fail("VRAM within 85% budget",
                  f"Using {pct:.1f}% — risk of OOM during batch training")

    model.to("cpu")
    del dummy, out, probs


# =============================================================================
# SECTION 3 — Breed Database Tests
# =============================================================================

def test_breed_db(class_names: Optional[list]) -> None:
    """
    Verify breed metadata JSON loads, all breed folders map to a
    metadata entry, and key fields are non-empty.
    """
    _section(3, "Breed Database Tests")

    # 3.1 Metadata JSON exists
    if not os.path.isfile(METADATA_PATH):
        _fail("Breed metadata JSON exists", f"Not found → {METADATA_PATH}")
        _skip("Remaining DB tests", "Metadata JSON missing")
        return
    _pass(f"Metadata JSON found: {os.path.basename(METADATA_PATH)}")

    # 3.2 Parse JSON
    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        breeds = raw.get("breeds", [])
        _pass(f"JSON has {len(breeds)} breed entries")
    except Exception as exc:
        _fail("JSON is readable", str(exc))
        return

    # 3.3 Has at least NUM_BREEDS entries
    if len(breeds) >= NUM_BREEDS:
        _pass(f"Metadata has {len(breeds)} breeds  (≥ {NUM_BREEDS} required)")
    else:
        _fail(f"Metadata has ≥ {NUM_BREEDS} breeds", f"Found {len(breeds)}")

    # 3.4 Each entry has required fields
    required_fields = {"folder_name", "breed_name", "description"}
    bad_entries = []
    for i, breed in enumerate(breeds):
        missing = required_fields - set(breed.keys())
        if missing:
            bad_entries.append(f"Entry {i}: missing {missing}")
    if not bad_entries:
        _pass(f"All entries have required fields: {sorted(required_fields)}")
    else:
        _fail("Required fields present", f"Issues: {bad_entries[:3]}")

    # 3.5 No empty breed_name
    empty_names = [b.get("folder_name", f"entry_{i}")
                   for i, b in enumerate(breeds)
                   if not b.get("breed_name", "").strip()]
    if not empty_names:
        _pass("No null/empty breed_name values")
    else:
        _fail("No empty breed_name", f"Empty for: {empty_names}")

    # 3.6 No empty descriptions
    empty_desc = [b.get("breed_name", f"entry_{i}")
                  for i, b in enumerate(breeds)
                  if not b.get("description", "").strip()]
    if not empty_desc:
        _pass(f"All {len(breeds)} breeds have descriptions")
    else:
        _fail("No empty descriptions", f"Empty for: {empty_desc[:3]}")

    if not class_names:
        _skip("Folder→metadata mapping tests", "class_names not available")
        return

    # 3.7 All class folder names resolve to a metadata entry
    folder_lookup = {b.get("folder_name", "").lower(): b for b in breeds}
    unmatched = []
    for cn in class_names:
        if cn.lower() in folder_lookup:
            continue
        unmatched.append(cn)

    if not unmatched:
        _pass(f"All {len(class_names)} folder names resolve to metadata")
    else:
        _fail("All classes resolve to metadata",
              f"Unmatched: {unmatched}")


# =============================================================================
# SECTION 4 — Prediction Output Structure Tests
# =============================================================================

def test_prediction_output(class_names: Optional[list]) -> None:
    """
    Verify predict_single returns the correct structured dict with all
    required fields in the correct types.
    """
    _section(4, "Prediction Output Structure Tests")

    # Find a real test image
    test_image: Optional[str] = None
    import config as cfg
    data_dir = getattr(cfg, "DATA_DIR", DATA_DIR_HINT)
    if os.path.isdir(data_dir):
        for cls_dir in sorted(os.listdir(data_dir)):
            full = os.path.join(data_dir, cls_dir)
            if not os.path.isdir(full):
                continue
            for fname in os.listdir(full):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    test_image = os.path.join(full, fname)
                    break
            if test_image:
                break
    else:
        _skip("Prediction output tests",
              f"Data directory not found: {data_dir}")
        return

    if not test_image:
        _skip("Prediction output tests", "No image found in data directory")
        return

    _info(f"Test image: {os.path.basename(os.path.dirname(test_image))}"
          f"/{os.path.basename(test_image)}")

    # Import predict_single
    try:
        from predict import predict_single
    except ImportError as exc:
        _skip("Prediction output tests", f"Cannot import predict: {exc}")
        return

    # Run inference
    try:
        result = predict_single(test_image)
    except Exception as exc:
        _fail("predict_single runs without error", str(exc))
        return

    # 4.1 Returns a dict
    if isinstance(result, dict):
        _pass("predict_single returns a dict  (not tuple or None)")
    else:
        _fail("Returns dict", f"Got {type(result).__name__}")
        return

    # 4.2 Required keys present
    required = {"breed_name", "confidence_pct"}
    missing  = required - result.keys()
    if not missing:
        _pass(f"Required keys present: {sorted(required)}")
    else:
        _fail("Required keys present", f"Missing: {missing}")

    # 4.3 confidence_pct is float [0, 100]
    conf = result.get("confidence_pct")
    if isinstance(conf, (int, float)) and 0.0 <= conf <= 100.0:
        _pass(f"confidence_pct = {conf:.2f}%  (valid range)")
    else:
        _fail("confidence_pct in [0, 100]", f"Got {conf!r} ({type(conf).__name__})")

    # 4.4 breed_name is non-empty string
    bn = result.get("breed_name", "")
    if isinstance(bn, str) and bn.strip():
        _pass(f"breed_name = '{bn}'")
    else:
        _fail("breed_name is non-empty string", f"Got {bn!r}")

    # 4.5 classification field present
    cls = result.get("classification", "")
    if isinstance(cls, str) and cls.strip():
        _pass(f"classification = '{cls}'")
    else:
        _skip("classification field", f"Value: {cls!r}")

    # 4.6 physical_traits is dict
    traits = result.get("physical_traits")
    if traits is not None:
        if isinstance(traits, dict):
            _pass(f"physical_traits is dict with {len(traits)} keys")
        else:
            _fail("physical_traits is dict", f"Type: {type(traits).__name__}")
    else:
        _skip("physical_traits field", "Key not in result")

    # 4.7 milking_capacity is dict
    milk = result.get("milking_capacity")
    if milk is not None:
        if isinstance(milk, dict):
            _pass(f"milking_capacity is dict with {len(milk)} keys")
        else:
            _fail("milking_capacity is dict", f"Type: {type(milk).__name__}")
    else:
        _skip("milking_capacity field", "Key not in result")

    # 4.8 top5 list present
    top5 = result.get("top5")
    k = min(5, NUM_BREEDS)
    if isinstance(top5, list) and len(top5) == k:
        _pass(f"top5 contains {k} entries")
    elif isinstance(top5, list):
        _skip(f"top5 has {k} entries", f"Has {len(top5)} entries")
    else:
        _skip("top5 field", "Key not in result")


# =============================================================================
# SECTION 5 — Held-Out Test Set Accuracy
# =============================================================================

def test_accuracy(model, label_map: Optional[dict]) -> None:
    """
    Run inference on the held-out test split and report
    Top-1, Top-5, per-breed accuracy, macro F1, weighted F1.
    """
    _section(5, "Held-Out Test Set Accuracy")

    if model is None:
        _skip("All accuracy tests", "Model not loaded")
        return

    import torch
    import config as cfg
    from dataset import get_dataloaders

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device).eval()

    # Build test loader using the same seed as training
    _info("Building test DataLoader with training seed ...")
    try:
        _, _, test_loader, lm = get_dataloaders(cfg.DATA_DIR)
    except Exception as exc:
        _fail("Test DataLoader creation", str(exc))
        return

    class_names = sorted(lm, key=lm.get)
    num_classes  = len(class_names)
    _info(f"Test set: {len(test_loader.dataset)} images  |  {num_classes} breeds")

    correct_top1  = 0
    correct_top5  = 0
    total         = 0
    per_cls_ok    = [0] * num_classes
    per_cls_total = [0] * num_classes
    all_preds: list[int] = []
    all_labels: list[int] = []

    print()
    t0 = time.time()
    try:
        from tqdm import tqdm
        loader = tqdm(test_loader, desc="  Inference", ncols=70, leave=False)
    except ImportError:
        loader = test_loader
        _info("tqdm not installed — no progress bar")

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            out    = model(images)

            # Top-1
            preds = out.argmax(dim=1)
            correct_top1 += (preds == labels).sum().item()

            # Top-5 (or all classes if fewer than 5)
            k = min(5, num_classes)
            _, top5_idx = out.topk(k, dim=1)
            for i in range(labels.size(0)):
                if labels[i].item() in top5_idx[i].tolist():
                    correct_top5 += 1

            # Per-class
            for i in range(labels.size(0)):
                lbl = labels[i].item()
                per_cls_total[lbl] += 1
                if preds[i].item() == lbl:
                    per_cls_ok[lbl] += 1

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            total += labels.size(0)

    elapsed = time.time() - t0
    top1 = correct_top1 / total if total else 0.0
    top5 = correct_top5 / total if total else 0.0

    _info(f"Inference complete: {total} images in {elapsed:.1f}s "
          f"({total/elapsed:.0f} img/s)")
    print()

    # 5.1 Top-1 ≥ 70% (adjusted for small dataset)
    if top1 >= 0.70:
        _pass(f"Top-1 accuracy = {top1*100:.2f}%  (≥ 70% required)")
    else:
        _fail(f"Top-1 ≥ 70%", f"Got {top1*100:.2f}%")

    # 5.2 Top-5 ≥ 90%
    if top5 >= 0.90:
        _pass(f"Top-5 accuracy = {top5*100:.2f}%  (≥ 90% required)")
    else:
        _fail(f"Top-5 ≥ 90%", f"Got {top5*100:.2f}%")

    # 5.3 No breed below 50%
    cls_accs = []
    for i in range(num_classes):
        if per_cls_total[i] > 0:
            cls_accs.append((class_names[i],
                             per_cls_ok[i] / per_cls_total[i],
                             per_cls_total[i]))
    cls_accs.sort(key=lambda x: x[1])
    below_50 = [(n, a) for n, a, _ in cls_accs if a < 0.50]
    if not below_50:
        worst_n, worst_a, _ = cls_accs[0]
        _pass(f"No breed below 50%  "
              f"(worst: '{worst_n}' at {worst_a*100:.1f}%)")
    else:
        details = ", ".join(f"{n}={a*100:.1f}%"
                            for n, a in below_50[:3])
        _fail("No breed below 50%", details)

    # 5.4 Weighted F1 ≥ 0.70
    try:
        from sklearn.metrics import f1_score
        w_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        m_f1 = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
        if w_f1 >= 0.70:
            _pass(f"Weighted F1 = {w_f1:.4f}  (≥ 0.70 required)")
        else:
            _fail("Weighted F1 ≥ 0.70", f"Got {w_f1:.4f}")
        _info(f"Macro F1    = {m_f1:.4f}")
    except ImportError:
        _skip("F1 score tests", "scikit-learn not installed")

    # 5.5 Per-breed accuracy table
    print(f"\n  {'─'*52}")
    print(f"  {'Per-breed accuracy — all breeds':^52}")
    print(f"  {'─'*52}")
    for name, acc, cnt in cls_accs:
        bar  = "█" * int(acc * 20)
        dname = name[:38]
        print(f"  {acc*100:5.1f}%  {bar:<20}  ({cnt:4d} imgs)  {dname}")
    print(f"  {'─'*52}")

    model.to("cpu")


# =============================================================================
# SECTION 6 — Edge Case and Robustness Tests
# =============================================================================

def test_edge_cases(model) -> None:
    """
    Verify model handles unusual inputs gracefully without crashing.
    """
    _section(6, "Edge Case and Robustness Tests")

    if model is None:
        _skip("All edge case tests", "Model not loaded")
        return

    import torch
    import numpy as np
    from PIL import Image
    from torchvision import transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    def _run(name: str, img: Image.Image) -> bool:
        try:
            t = tf(img).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(t)
            pred = out.argmax(dim=1).item()
            conf = torch.softmax(out, dim=1).max().item() * 100
            _pass(f"{name}  →  class {pred}  ({conf:.1f}% conf)")
            del t, out
            return True
        except Exception as exc:
            _fail(name, str(exc))
            return False

    # 6.1 All-black image
    _run("All-black image  (224×224)", Image.new("RGB", (224, 224), (0, 0, 0)))

    # 6.2 All-white image
    _run("All-white image  (224×224)", Image.new("RGB", (224, 224), (255, 255, 255)))

    # 6.3 Very small image (32×32) — resize should handle it
    _run("Tiny image  (32×32)  after resize", Image.new("RGB", (32, 32), (128, 200, 80)))

    # 6.4 Random noise (non-buffalo)
    noise = np.random.randint(0, 255, (150, 150, 3), dtype=np.uint8)
    _run("Random noise  (non-buffalo image)", Image.fromarray(noise))

    # 6.5 Portrait aspect ratio
    _run("Portrait image  (100×400)", Image.new("RGB", (100, 400), (60, 60, 60)))

    # 6.6 Landscape aspect ratio
    _run("Landscape image  (400×100)", Image.new("RGB", (400, 100), (80, 80, 80)))

    # 6.7 Grayscale converted to RGB
    grey = Image.new("L", (224, 224), 128).convert("RGB")
    _run("Grayscale→RGB converted image", grey)

    # 6.8 Simulated dark buffalo patch
    buffalo = np.full((224, 224, 3), [40, 35, 30], dtype=np.uint8)
    _run("Solid dark buffalo-colour patch", Image.fromarray(buffalo))

    model.to("cpu")


# =============================================================================
# SECTION 7 — Training History Validation
# =============================================================================

def test_training_history() -> None:
    """
    Validate training_history.json for correctness and sanity.
    """
    _section(7, "Training History Validation")

    # 7.1 File exists
    if not os.path.isfile(HISTORY_PATH):
        _fail("training_history.json exists", f"Not found → {HISTORY_PATH}")
        return
    _pass("training_history.json exists")

    # 7.2 Loads as valid JSON
    try:
        with open(HISTORY_PATH, "r") as fh:
            history = json.load(fh)
        _pass("training_history.json is valid JSON")
    except json.JSONDecodeError as exc:
        _fail("Valid JSON", str(exc))
        return

    # 7.3 Required keys present
    required = {"train_loss", "val_loss", "train_acc", "val_acc"}
    if required.issubset(history.keys()):
        _pass(f"All 4 required keys present")
    else:
        _fail("Required keys present",
              f"Missing: {required - set(history.keys())}")
        return

    # 7.4 More than 1 epoch logged
    n_epochs = len(history["train_loss"])
    if n_epochs > 1:
        _pass(f"History has {n_epochs} epochs logged")
    else:
        _fail("More than 1 epoch", f"Only {n_epochs} entries")

    # 7.5 Final val accuracy > 50%
    final_val = history["val_acc"][-1] if history["val_acc"] else 0
    if final_val > 0.50:
        _pass(f"Final val accuracy = {final_val*100:.2f}%  (> 50%)")
    else:
        _fail("Final val accuracy > 50%", f"Got {final_val*100:.2f}%")

    # 7.6 Training loss decreased
    tl = history["train_loss"]
    if len(tl) >= 2 and tl[-1] < tl[0]:
        _pass(f"Training loss decreased ({tl[0]:.4f} → {tl[-1]:.4f})")
    else:
        _fail("Training loss decreased",
              f"Start={tl[0]:.4f}, End={tl[-1]:.4f}" if len(tl) >= 2 else "Not enough data")


# =============================================================================
# MAIN — Run All Sections
# =============================================================================

def main() -> None:
    """Run all test sections."""
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}  🐃  BreedVision AI — Post-Training Test Suite{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    skip_accuracy = "--skip-accuracy" in sys.argv
    quick_mode    = "--quick" in sys.argv

    t0 = time.time()

    # Section 1: Model Loading
    model, label_map, class_names, bundle = test_model_loading()

    # Section 2: Inference Pipeline
    test_inference(model)

    # Section 3: Breed Database
    test_breed_db(class_names)

    # Section 4: Prediction Output Structure
    test_prediction_output(class_names)

    # Section 5: Test Accuracy (skip if quick mode)
    if quick_mode or skip_accuracy:
        _section(5, "Held-Out Test Set Accuracy")
        _skip("Accuracy tests", "Skipped via --quick / --skip-accuracy flag")
    else:
        test_accuracy(model, label_map)

    # Section 6: Edge Cases
    test_edge_cases(model)

    # Section 7: Training History
    test_training_history()

    elapsed = time.time() - t0

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}  TEST SUMMARY{RESET}")
    print(f"{'='*60}")
    print(f"  {GREEN}PASSED : {PASS_COUNT}{RESET}")
    print(f"  {RED}FAILED : {FAIL_COUNT}{RESET}")
    print(f"  {YELLOW}SKIPPED: {SKIP_COUNT}{RESET}")
    print(f"  Time   : {elapsed:.1f}s")
    print(f"{'='*60}")

    if FAIL_COUNT > 0:
        print(f"\n{RED}{BOLD}  ❌ {FAIL_COUNT} test(s) FAILED — see details above.{RESET}")
        sys.exit(1)
    else:
        print(f"\n{GREEN}{BOLD}  ✅ All tests PASSED!{RESET}")
        sys.exit(0)


if __name__ == "__main__":
    main()