---
title: BreedLens
emoji: 🐄🐃
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
tags:
  - image-classification
  - computer-vision
  - pytorch
  - fastapi
  - indian-breeds
  - cattle
  - buffalo
---

# 🐄🐃 BreedLens — Indian Bovine Breed Identifier API

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi)
![Breeds](https://img.shields.io/badge/Breeds-48-green)

**AI-powered Indian bovine breed classification API** — upload a photo of any cow or buffalo and get instant identification with detailed breed metadata including origin, physical traits, milking capacity, and conservation status.

> **48 breeds** · **Dual-model ensemble** · **FastAPI + Docker**

---

## 🧠 Architecture

BreedLens uses a **dual-model ensemble** for maximum accuracy:

| Model | Architecture | Breeds | Size | Purpose |
|-------|-------------|--------|------|---------|
| **General** | ConvNeXt-Tiny | 41 | 334 MB | Broad coverage — cows + buffaloes |
| **Specialist** | EfficientNetV2-S | 7 | 84 MB | Rare buffalo breeds |

### Ensemble Logic

```
Image → [Both models run in parallel]
         ├── Buffalo specialist ≥ 70% confident → Use specialist
         ├── Both agree on buffalo breed → Ensemble boost
         └── Otherwise → General model (41-breed coverage)
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Upload image → breed prediction + metadata |
| `GET` | `/breeds` | List all 48 supported breeds |
| `GET` | `/breeds/{name}` | Get metadata for a specific breed |
| `GET` | `/health` | Health check (model status) |
| `GET` | `/docs` | Swagger UI |

### Example — Predict

```bash
curl -X POST https://YOUR_SPACE.hf.space/predict \
  -F "file=@buffalo.jpg"
```

**Response:**
```json
{
  "success": true,
  "prediction": {
    "breed_name": "Murrah",
    "animal_type": "buffalo",
    "confidence": 0.92,
    "confidence_pct": 92.0,
    "description": "Murrah is the most popular dairy buffalo breed...",
    "origin": "Haryana, Rohtak-Hisar belt",
    "classification": "dairy",
    "primary_use": "Dairy",
    "temperament": "Docile",
    "physical_traits": {
      "coat_color": "Jet black",
      "horn_shape": "Tightly curled",
      "body_size": "Large"
    },
    "milking_capacity": {
      "daily_yield_liters": 10,
      "lactation_period_days": 310,
      "fat_content_percent": 7.0,
      "annual_yield_liters": 2500
    },
    "top5_cow": [...],
    "top5_buffalo": [...],
    "inference_time_ms": 450.2,
    "model_used": "buffalo_specialist"
  }
}
```

---

## 🐄 Supported Breeds

### Cows (31 breeds)
Alambadi · Amritmahal · Ayrshire · Bargur · Brown Swiss · Dangi · Deoni · Gir · Guernsey · Hallikar · Hariana · Holstein Friesian · Jersey · Kangayam · Kankrej · Kasargod · Kenkatha · Kherigarh · Khillari · Krishna Valley · Malnad Gidda · Nagori · Nimari · Ongole · Pulikulam · Rathi · Red Dane · Red Sindhi · Sahiwal · Tharparkar · Umblachery · Vechur

### Buffaloes (17 breeds)
Banni · Bhadawari · Chhattisgarhi · Chilika · Gojri · Jaffrabadi · Kalahandi · Luit · Marathwadi · Mehsana · Murrah · Nagpuri · Nili Ravi · Pandharpuri · Surti · Toda

---

## 📁 Project Structure

```
BreedLens/
├── app.py                ← FastAPI app (HF Space entry)
├── inference.py          ← Dual-model inference engine
├── Dockerfile            ← Docker build for HF Space
├── requirements.txt
├── models/
│   ├── Indian_bovine_finetuned_model.pth  (ConvNeXt-Tiny, 334 MB, LFS)
│   ├── best_model.pth                     (EfficientNetV2-S, 84 MB, LFS)
│   └── cow_classes.json                   (41 class labels)
├── metadata/
│   ├── bovine_breeds_metadata.json        (41 breed metadata)
│   └── breed_db.json                      (7 buffalo breed metadata)
├── .gitattributes        ← Git LFS tracking
├── .gitignore
│
│   ── Local training pipeline ──
├── config.py, dataset.py, model.py, train.py
├── evaluate.py, predict.py, main.py
├── data/                 ← Training images (gitignored)
└── outputs/              ← Training outputs (gitignored)
```

---

## 🏠 Run Locally

### 1. Clone

```bash
git clone https://github.com/YOUR_USERNAME/BreedLens.git
cd BreedLens
```

### 2. Install dependencies

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# GPU (local training)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 3. Run API server

```bash
python app.py
# API at http://localhost:7860
# Swagger docs at http://localhost:7860/docs
```

### 4. Docker

```bash
docker build -t breedlens .
docker run -p 7860:7860 breedlens
```

---

## 🚀 Deploy to Hugging Face Space

```bash
# Install Git LFS
git lfs install

# Add HF Space remote
git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/BreedLens

# Push (models uploaded via LFS)
git push hf main
```

---

## 📊 Metadata per Breed

Each prediction includes rich metadata:

| Field | Example |
|-------|---------|
| **Origin** | Gujarat, Gir forest |
| **Classification** | Dairy / Draught / Dual-purpose |
| **Physical Traits** | Coat color, body size, horn shape |
| **Milking Capacity** | Daily yield, fat %, lactation period |
| **Temperament** | Docile, energetic, semi-wild |
| **Conservation** | Registered breed, rare, commercial |

---

## 📜 Credits

- **General Model:** [ujjwal75/indian-bovine-breeds-model](https://huggingface.co/ujjwal75/indian-bovine-breeds-model)
- **Buffalo Specialist:** Custom-trained on curated dataset
- **Framework:** PyTorch + FastAPI