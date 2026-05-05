"""
app.py  –  Flask web application for the Image Classifier
"""

import os, uuid, json
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).parent
UPLOAD_FOLDER  = BASE_DIR / "static" / "uploads"
ALLOWED_EXT    = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}
MAX_FILE_MB    = 16

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_MB * 1024 * 1024


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/classify", methods=["POST"])
def classify():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "File type not allowed"}), 400

    # Save with a unique name to avoid collisions
    ext      = file.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = UPLOAD_FOLDER / filename
    file.save(str(filepath))

    try:
        from classifier import predict
        result = predict(str(filepath))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    result["image_url"] = f"/static/uploads/{filename}"
    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    # Auto-generate dataset label map if missing
    if not (BASE_DIR / "dataset" / "label_map.json").exists():
        import subprocess, sys
        subprocess.run([sys.executable, str(BASE_DIR / "create_dataset.py")], check=True)

    print("\n🚀  Image Classifier running at  http://127.0.0.1:5000\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
