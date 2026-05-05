# VisionIQ – Image Classifier 🔍

A **production-ready image classification web app** powered by:

- 🧠 **EfficientNet-B4** (pretrained on ImageNet-1k) via `torchvision`
- 🏷️ **19 custom super-categories** mapped from 1 000 ImageNet classes
- 🌐 **Flask** REST API + polished dark-mode UI
- 📦 Zero model training required (transfer learning / zero-shot label mapping)

---

## Supported Categories

| Category | Category |
|---|---|
| 🧑 Human / Person | 🏔️ Nature / Landscape |
| 🐾 Animal – Mammal | 🏛️ Building / Structure |
| 🐦 Animal – Bird | 🚗 Vehicle – Land |
| 🦎 Animal – Reptile / Amphibian | ✈️ Vehicle – Air |
| 🐠 Animal – Aquatic | ⛵ Vehicle – Water |
| 🦋 Animal – Insect / Arachnid | 🍎 Food |
| 🌿 Tree / Plant | 👗 Clothing / Fashion |
| 💻 Electronics / Technology | ⚽ Sports / Recreation |
| 🪑 Furniture / Indoor | 🔧 Weapon / Tool |
| 📦 Object – Misc | |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note**: `torch` and `torchvision` install sizes are ~1 GB.  
> CPU-only version (smaller): replace `torch==2.2.0 torchvision==0.17.0` with  
> `torch==2.2.0+cpu torchvision==0.17.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu`

### 2. Generate the label map (one-time)

```bash
python create_dataset.py
```

This creates `dataset/label_map.json` with keyword → super-category mappings.

### 3. Run the app

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

> On first run, `torchvision` downloads the EfficientNet-B4 weights (~74 MB).

---

## Project Structure

```
image_classifier/
├── app.py               ← Flask app (routes, file handling)
├── classifier.py        ← EfficientNet-B4 model + prediction logic
├── create_dataset.py    ← Builds the super-category label map
├── requirements.txt
├── dataset/
│   ├── label_map.json   ← Auto-generated category mappings
│   └── imagenet_classes.txt  ← Auto-downloaded on first run
├── static/
│   └── uploads/         ← Uploaded images (auto-cleaned)
└── templates/
    └── index.html       ← Dark-mode drag-and-drop UI
```

---

## API

### `POST /classify`

| Field | Type | Description |
|---|---|---|
| `file` | multipart/form-data | Image file (PNG/JPG/WEBP/GIF/BMP, max 16 MB) |

**Response JSON:**

```json
{
  "top_label":      "Animal – Mammal",
  "confidence":     0.8231,
  "imagenet_label": "golden retriever",
  "top_imagenet":   [["golden retriever", 0.72], ...],
  "top_super":      [["Animal – Mammal", 0.82], ...],
  "image_url":      "/static/uploads/<uuid>.jpg"
}
```

---

## Customisation

- **Add new categories**: edit `SUPER_CATEGORIES` in `create_dataset.py`, then re-run it.
- **Swap the model**: replace `efficientnet_b4` in `classifier.py` with any `torchvision` model (e.g., `ResNet50`, `ViT-B/16`).
- **Fine-tune on your own data**: use `classifier.py` as a backbone and add a custom classifier head.

---

## License

MIT
