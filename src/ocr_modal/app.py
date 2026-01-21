"""Modal App definition, volumes, and images."""

import modal

# App definition
app = modal.App("lightonocr")

# Volumes
hf_cache = modal.Volume.from_name("lightonocr-hf-cache", create_if_missing=True)
ocr_storage = modal.Volume.from_name("lightonocr-storage", create_if_missing=True)

CACHE_DIR = "/cache"
STORAGE_DIR = "/storage"

MODEL_ID = "lightonai/LightOnOCR-2-1B"


def download_model():
    """Download model weights to the cache volume during image build."""
    from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

    LightOnOcrForConditionalGeneration.from_pretrained(MODEL_ID)
    LightOnOcrProcessor.from_pretrained(MODEL_ID)


# Image with dependencies for OCR processing
# LightOnOCR-2 requires transformers from source
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch",
        "pillow",
        "pypdfium2",
        "safetensors",
        "accelerate",
        "git+https://github.com/huggingface/transformers",
    )
    .env({"HF_HUB_CACHE": CACHE_DIR})
    .run_function(download_model, volumes={CACHE_DIR: hf_cache})
)

# FastAPI image (lighter, no GPU deps needed)
web_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "fastapi[standard]",
    "pypdfium2",
)
