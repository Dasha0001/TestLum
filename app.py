import os
import logging
from datetime import datetime

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import joblib
import cv2

# ==================== НАСТРОЙКИ ====================
app = Flask(__name__)

ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS",
    "https://lumidairy.ru,https://www.lumidairy.ru,http://localhost:3000,http://127.0.0.1:5500"
).split(",")

CORS(app, origins=ALLOWED_ORIGINS)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

IMG_SIZE = 224
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES  = ["Margarin", "Maslo", "MasloAndMargarin"]

UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", "uploads")
MODEL_FOLDER  = os.environ.get("MODEL_FOLDER",  "models")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER,  exist_ok=True)

# ==================== МОДЕЛЬ CNN ====================
class CNNModel(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

# ==================== ЗАГРУЗКА МОДЕЛЕЙ ====================
logger.info("Загрузка моделей...")

def _load(path, loader):
    try:
        result = loader(path)
        logger.info(f"checkmark {path}")
        return result
    except Exception as e:
        logger.warning(f"cross {path}: {e}")
        return None

cnn_model = CNNModel().to(DEVICE)
_cnn_path = os.path.join(MODEL_FOLDER, "cnn_model.pth")
if os.path.exists(_cnn_path):
    cnn_model.load_state_dict(torch.load(_cnn_path, map_location=DEVICE))
    cnn_model.eval()
    cnn_loaded = True
    logger.info("CNN loaded")
else:
    cnn_loaded = False
    logger.warning("CNN not found")

svm_model = _load(os.path.join(MODEL_FOLDER, "svm_model.pkl"), joblib.load)
rf_model  = _load(os.path.join(MODEL_FOLDER, "rf_model.pkl"),  joblib.load)
knn_model = _load(os.path.join(MODEL_FOLDER, "knn_model.pkl"), joblib.load)
lr_model  = _load(os.path.join(MODEL_FOLDER, "lr_model.pkl"),  joblib.load)
scaler    = _load(os.path.join(MODEL_FOLDER, "scaler.pkl"),     joblib.load)

_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ==================== УТИЛИТЫ ====================
def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return np.zeros(32 * 3 + 4)
    img     = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    features = []
    for i in range(3):
        hist = cv2.calcHist([img_rgb], [i], None, [32], [0, 256])
        features.extend(cv2.normalize(hist, hist).flatten())
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    features.append(np.mean(gray))
    features.append(np.std(gray))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag, _ = cv2.cartToPolar(gx, gy)
    features.append(np.mean(mag))
    features.append(np.std(mag))
    return np.array(features)

def predict_cnn(image_path):
    if not cnn_loaded:
        return None, 0
    image  = Image.open(image_path).convert("RGB")
    tensor = _transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.nn.functional.softmax(cnn_model(tensor), dim=1)
        conf, pred = torch.max(probs, 1)
    return CLASSES[pred.item()], round(conf.item() * 100, 1)

def _classic_predict(model, img_path):
    if model is None or scaler is None:
        return None, 0
    features = scaler.transform([extract_features(img_path)])
    pred     = model.predict(features)[0]
    proba    = model.predict_proba(features).max() * 100
    return CLASSES[pred], round(proba, 1)

# ==================== ЭНДПОИНТЫ ====================
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "device": str(DEVICE),
        "models": {
            "cnn": cnn_loaded,
            "svm": svm_model is not None,
            "rf":  rf_model  is not None,
            "knn": knn_model is not None,
            "lr":  lr_model  is not None,
        },
        "classes": CLASSES,
    })

@app.route("/api/methods", methods=["GET"])
def get_methods():
    return jsonify([
        {"id": 1, "name": "Сверточная нейросеть (CNN)", "icon": "brain",   "available": cnn_loaded},
        {"id": 2, "name": "Метод опорных векторов (SVM)","icon": "chart",   "available": svm_model is not None},
        {"id": 3, "name": "Random Forest",               "icon": "tree",    "available": rf_model  is not None},
        {"id": 4, "name": "K-ближайших соседей (KNN)",   "icon": "people",  "available": knn_model is not None},
        {"id": 5, "name": "Логистическая регрессия",     "icon": "graph",   "available": lr_model  is not None},
    ])

@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Файл не передан"}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"success": False, "error": "Пустое имя файла"}), 400

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{ts}_{file.filename}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    logger.info(f"Saved: {filepath}")

    predictors = {
        "cnn":                 predict_cnn(filepath),
        "svm":                 _classic_predict(svm_model, filepath),
        "random_forest":       _classic_predict(rf_model,  filepath),
        "knn":                 _classic_predict(knn_model, filepath),
        "logistic_regression": _classic_predict(lr_model,  filepath),
    }

    results = {}
    votes   = {c: 0 for c in CLASSES}

    for method, (cls, conf) in predictors.items():
        if cls is not None:
            results[method] = {"class": cls, "confidence": conf}
            votes[cls] += 1

    if not results:
        return jsonify({"success": False, "error": "Ни одна модель не загружена"}), 500

    final_class = max(votes, key=votes.get)
    agreement   = round(votes[final_class] / len(results) * 100, 1)

    return jsonify({
        "success":  True,
        "filename": filename,
        "results":  results,
        "voting":   {"final_class": final_class, "agreement": agreement, "votes": votes},
    })

@app.route("/api/analyze/method/<int:method_id>", methods=["POST"])
def analyze_by_method(method_id):
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Файл не передан"}), 400

    file     = request.files["image"]
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filepath = os.path.join(UPLOAD_FOLDER, f"{ts}_{file.filename}")
    file.save(filepath)

    METHOD_MAP = {
        1: (predict_cnn,                               "Сверточная нейросеть (CNN)"),
        2: (lambda p: _classic_predict(svm_model, p),  "SVM"),
        3: (lambda p: _classic_predict(rf_model,  p),  "Random Forest"),
        4: (lambda p: _classic_predict(knn_model, p),  "KNN"),
        5: (lambda p: _classic_predict(lr_model,  p),  "Логистическая регрессия"),
    }

    if method_id not in METHOD_MAP:
        return jsonify({"success": False, "error": "Неверный номер метода (1-5)"}), 400

    fn, name  = METHOD_MAP[method_id]
    cls, conf = fn(filepath)

    if cls is None:
        return jsonify({"success": False, "error": f"Метод {method_id} не загружен"}), 500

    return jsonify({
        "success":     True,
        "method_id":   method_id,
        "method_name": name,
        "class":       cls,
        "confidence":  conf,
    })

if __name__ == "__main__":
    port  = int(os.environ.get("PORT", 5001))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    logger.info(f"Server: http://0.0.0.0:{port}  debug={debug}")
    app.run(host="0.0.0.0", port=port, debug=debug)
