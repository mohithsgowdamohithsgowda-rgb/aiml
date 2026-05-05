"""
classifier.py
-------------
Uses a pretrained EfficientNet-B4 (torchvision) fine-tuned on ImageNet-1k.
Maps the 1000 ImageNet labels → our custom super-categories via keyword matching.

No training required: we leverage transfer learning / zero-shot mapping.
"""

import json, os, re, urllib.request
from pathlib import Path

import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "dataset"
LABEL_MAP  = DATA_DIR / "label_map.json"

# ImageNet class names (1000 labels) – downloaded on first use
IMAGENET_LABELS_URL = (
    "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
)
IMAGENET_LABELS_PATH = DATA_DIR / "imagenet_classes.txt"

# ── Transforms ───────────────────────────────────────────────────────────────
TRANSFORM = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
])


def _load_imagenet_labels():
    if not IMAGENET_LABELS_PATH.exists():
        IMAGENET_LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(IMAGENET_LABELS_URL, IMAGENET_LABELS_PATH)
    with open(IMAGENET_LABELS_PATH) as f:
        return [line.strip() for line in f.readlines()]


def _load_label_map():
    if not LABEL_MAP.exists():
        # auto-generate if missing
        import subprocess, sys
        subprocess.run([sys.executable, str(BASE_DIR / "create_dataset.py")], check=True)
    with open(LABEL_MAP) as f:
        data = json.load(f)
    return data["label_map"], data["categories"]


def _map_to_super(imagenet_label: str, label_map: dict) -> str:
    """Map an ImageNet label string to our super-category."""
    label_lower = imagenet_label.lower()
    # direct substring match (longest keyword wins)
    best_kw, best_cat = "", "Object – Misc"
    for kw, cat in label_map.items():
        if kw in label_lower and len(kw) > len(best_kw):
            best_kw, best_cat = kw, cat
    return best_cat


# ── Singleton model ───────────────────────────────────────────────────────────
_model        = None
_imagenet_cls = None
_label_map    = None
_categories   = None


def _get_model():
    global _model, _imagenet_cls, _label_map, _categories
    if _model is None:
        print("⏳ Loading EfficientNet-B4 (pretrained on ImageNet)…")
        weights = models.EfficientNet_B4_Weights.IMAGENET1K_V1
        _model  = models.efficientnet_b4(weights=weights)
        _model.eval()
        print("✅ Model ready.")
        _imagenet_cls          = _load_imagenet_labels()
        _label_map, _categories = _load_label_map()
    return _model, _imagenet_cls, _label_map, _categories


def predict(image_path: str, top_k: int = 5):
    """
    Classify an image file.

    Returns:
        dict with keys:
            top_label   str   – best super-category
            confidence  float – top-1 confidence (0-1)
            imagenet_label str – raw ImageNet class
            top_imagenet list  – [(class_name, prob), …] top_k ImageNet hits
            top_super    list  – [(super_cat, prob), …]  aggregated super-cats
    """
    model, imagenet_cls, label_map, categories = _get_model()

    img = Image.open(image_path).convert("RGB")
    tensor = TRANSFORM(img).unsqueeze(0)   # (1, 3, 224, 224)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]   # (1000,)

    # ── Top-K ImageNet predictions ────────────────────────────────────────
    topk_probs, topk_idx = torch.topk(probs, k=min(top_k * 5, 100))
    topk_probs = topk_probs.tolist()
    topk_idx   = topk_idx.tolist()

    top_imagenet = [
        (imagenet_cls[i], round(p, 4))
        for i, p in zip(topk_idx, topk_probs)
    ][:top_k]

    # ── Aggregate into super-categories ──────────────────────────────────
    super_scores: dict[str, float] = {c: 0.0 for c in categories}
    for i, p in zip(topk_idx, topk_probs):
        sc = _map_to_super(imagenet_cls[i], label_map)
        super_scores[sc] = super_scores.get(sc, 0.0) + p

    # Sort and keep non-zero
    top_super = sorted(
        [(k, round(v, 4)) for k, v in super_scores.items() if v > 0],
        key=lambda x: -x[1]
    )[:top_k]

    best_super = top_super[0][0]  if top_super else "Object – Misc"
    confidence = top_super[0][1] if top_super else 0.0

    return {
        "top_label":      best_super,
        "confidence":     confidence,
        "imagenet_label": top_imagenet[0][0] if top_imagenet else "unknown",
        "top_imagenet":   top_imagenet,
        "top_super":      top_super,
    }
