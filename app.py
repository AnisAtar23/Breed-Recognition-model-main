# =============================================================================
# app.py — BreedLens FastAPI Backend for Hugging Face Space
# =============================================================================
#
# Dual-model Indian bovine breed classifier API.
# Models:
#   1. Cow/Bovine — ConvNeXt-Tiny (41 breeds)
#   2. Buffalo    — EfficientNetV2-S (7 specialist breeds)
#
# Endpoints:
#   POST /predict        — Upload image, get breed prediction + metadata
#   GET  /breeds         — List all supported breeds
#   GET  /breeds/{name}  — Get metadata for a specific breed
#   GET  /health         — Health check
# =============================================================================

from __future__ import annotations

import io
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from inference import BreedPredictor

# ---------------------------------------------------------------------------
# Lifespan — load models once at startup
# ---------------------------------------------------------------------------
predictor: BreedPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both models on startup, release on shutdown."""
    global predictor
    predictor = BreedPredictor()
    yield
    # Cleanup (optional — Python GC handles this)
    predictor = None


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="BreedLens API",
    description=(
        "AI-powered Indian bovine breed identification API. "
        "Upload a photo of any cow or buffalo and get instant breed "
        "identification with detailed metadata."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow BreedLens React frontend and any other origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# POST /predict — Main prediction endpoint
# ---------------------------------------------------------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Upload an image and get breed prediction with full metadata.

    Returns:
        JSON with breed_name, animal_type, confidence, description,
        origin, physical_traits, milking_capacity, top5 predictions
        from both models, inference time, and model used.
    """
    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Upload an image file.",
        )

    # Read and convert to PIL Image
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {e}")

    # Run prediction
    result = predictor.predict(image)

    return JSONResponse(content={
        "success": True,
        "prediction": result,
    })


# ---------------------------------------------------------------------------
# GET /breeds — List all breeds
# ---------------------------------------------------------------------------
@app.get("/breeds")
async def list_breeds():
    """List all supported breeds with summary info."""
    all_breeds = predictor.metadata.get_all()

    breeds_list = []
    for b in all_breeds:
        species = b.get("species", "")
        if "bubalus" in species.lower() or "buffalo" in species.lower():
            animal_type = "buffalo"
        elif any(kw in species.lower() for kw in ("bos", "cattle", "cow")):
            animal_type = "cow"
        else:
            # Check if it's a buffalo from the buffalo model
            fname = b.get("folder_name", "").lower()
            is_buffalo = any(
                fname == bc.lower()
                for bc in (predictor.buffalo_classes or [])
            )
            animal_type = "buffalo" if is_buffalo else "cow"

        breeds_list.append({
            "breed_name": b.get("breed_name", "Unknown"),
            "folder_name": b.get("folder_name", ""),
            "animal_type": animal_type,
            "classification": b.get("classification", ""),
            "primary_use": b.get("primary_use", ""),
            "origin": b.get("origin", {}),
        })

    return {
        "total": len(breeds_list),
        "cow_count": sum(1 for b in breeds_list if b["animal_type"] == "cow"),
        "buffalo_count": sum(1 for b in breeds_list if b["animal_type"] == "buffalo"),
        "breeds": sorted(breeds_list, key=lambda x: x["breed_name"]),
    }


# ---------------------------------------------------------------------------
# GET /breeds/{name} — Get breed metadata
# ---------------------------------------------------------------------------
@app.get("/breeds/{name}")
async def get_breed(name: str):
    """Get detailed metadata for a specific breed."""
    meta = predictor.metadata.lookup(name)
    if meta.get("description") == "No metadata available for this breed.":
        raise HTTPException(status_code=404, detail=f"Breed '{name}' not found.")
    return {"breed": meta}


# ---------------------------------------------------------------------------
# GET /health — Health check
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    """Health check — confirms models are loaded."""
    return {
        "status": "healthy",
        "models": {
            "cow": {
                "loaded": predictor.cow_model is not None,
                "breeds": len(predictor.cow_classes),
                "architecture": "ConvNeXt-Tiny",
            },
            "buffalo": {
                "loaded": predictor.buffalo_model is not None,
                "breeds": len(predictor.buffalo_classes) if predictor.buffalo_classes else 0,
                "architecture": "EfficientNetV2-S",
            },
        },
        "metadata_entries": len(predictor.metadata.db),
    }


# ---------------------------------------------------------------------------
# GET / — Root
# ---------------------------------------------------------------------------
@app.get("/")
async def root():
    """Root endpoint — API info."""
    return {
        "name": "BreedLens API",
        "version": "1.0.0",
        "description": "Indian bovine breed identification API",
        "endpoints": {
            "POST /predict": "Upload image → breed prediction + metadata",
            "GET /breeds": "List all supported breeds",
            "GET /breeds/{name}": "Get metadata for a specific breed",
            "GET /health": "Health check",
            "GET /docs": "Swagger UI documentation",
        },
    }


# ---------------------------------------------------------------------------
# Run with uvicorn
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)
