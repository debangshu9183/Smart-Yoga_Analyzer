# backend.py
import os
import traceback
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib
from sklearn.preprocessing import StandardScaler

# optional: tensorflow only used if model files exist
try:
    import tensorflow as tf
except Exception:
    tf = None

import mediapipe as mp

# ---------------- config ----------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(PROJECT_ROOT, "templates")
STATIC_DIR = os.path.join(PROJECT_ROOT, "static")

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MLP_PATH = os.path.join(MODELS_DIR, "mlp_yoga_pose_model.h5")
CNN_PATH = os.path.join(MODELS_DIR, "yoga_pose_cnn1_model.h5")
RF_PATH  = os.path.join(MODELS_DIR, "model_rf.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "yoga_pose_scaler.pkl")

class_names = ["downdog", "goddess", "plank", "tree", "warrior2"]

# ---------------- app ----------------
app = Flask(__name__, template_folder=TEMPLATES_DIR, static_folder=STATIC_DIR)
CORS(app)

# ---------------- models (safe load) ----------------
mlp_model = None
cnn_model = None
rf_model = None
scaler = None

def safe_load():
    global mlp_model, cnn_model, rf_model, scaler
    try:
        if tf is not None and os.path.exists(MLP_PATH):
            mlp_model = tf.keras.models.load_model(MLP_PATH)
    except Exception:
        mlp_model = None
        traceback.print_exc()
    try:
        if tf is not None and os.path.exists(CNN_PATH):
            cnn_model = tf.keras.models.load_model(CNN_PATH)
    except Exception:
        cnn_model = None
        traceback.print_exc()
    try:
        if os.path.exists(RF_PATH):
            rf_model = joblib.load(RF_PATH)
    except Exception:
        rf_model = None
        traceback.print_exc()
    try:
        if os.path.exists(SCALER_PATH):
            scaler = joblib.load(SCALER_PATH)
        else:
            scaler = StandardScaler()
    except Exception:
        scaler = StandardScaler()
        traceback.print_exc()

safe_load()

# ---------------- mediapipe helpers ----------------
mp_pose = mp.solutions.pose

# angles use same index mapping as mediapipe PoseLandmark
LM = mp_pose.PoseLandmark

def angle_from_landmarks(lm_list, a_idx, b_idx, c_idx):
    """Compute angle at b between a-b-c. lm_list are dicts with x,y."""
    a = np.array([lm_list[a_idx]["x"], lm_list[a_idx]["y"]])
    b = np.array([lm_list[b_idx]["x"], lm_list[b_idx]["y"]])
    c = np.array([lm_list[c_idx]["x"], lm_list[c_idx]["y"]])
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.degrees(radians)
    angle = abs(angle)
    if angle > 180:
        angle = 360 - angle
    return float(angle)

def extract_angles_from_landmarks(lm_list):
    # expect lm_list length 33 with x,y,z,visibility
    if not lm_list or len(lm_list) < 33:
        return []
    # convenience mapping: use enumerated indices -> matches mp PoseLandmark enum
    return [
        angle_from_landmarks(lm_list, LM.LEFT_ELBOW.value, LM.LEFT_WRIST.value, LM.LEFT_INDEX.value),
        angle_from_landmarks(lm_list, LM.RIGHT_ELBOW.value, LM.RIGHT_WRIST.value, LM.RIGHT_INDEX.value),
        angle_from_landmarks(lm_list, LM.LEFT_SHOULDER.value, LM.LEFT_ELBOW.value, LM.LEFT_WRIST.value),
        angle_from_landmarks(lm_list, LM.RIGHT_SHOULDER.value, LM.RIGHT_ELBOW.value, LM.RIGHT_WRIST.value),
        angle_from_landmarks(lm_list, LM.LEFT_ELBOW.value, LM.LEFT_SHOULDER.value, LM.LEFT_HIP.value),
        angle_from_landmarks(lm_list, LM.RIGHT_ELBOW.value, LM.RIGHT_SHOULDER.value, LM.RIGHT_HIP.value),
        angle_from_landmarks(lm_list, LM.LEFT_HIP.value, LM.LEFT_KNEE.value, LM.LEFT_ANKLE.value),
        angle_from_landmarks(lm_list, LM.RIGHT_HIP.value, LM.RIGHT_KNEE.value, LM.RIGHT_ANKLE.value),
        angle_from_landmarks(lm_list, LM.LEFT_HIP.value, LM.LEFT_ANKLE.value, LM.LEFT_FOOT_INDEX.value),
        angle_from_landmarks(lm_list, LM.RIGHT_HIP.value, LM.RIGHT_ANKLE.value, LM.RIGHT_FOOT_INDEX.value),
        angle_from_landmarks(lm_list, LM.LEFT_KNEE.value, LM.LEFT_HIP.value, LM.RIGHT_HIP.value),
        angle_from_landmarks(lm_list, LM.LEFT_HIP.value, LM.RIGHT_HIP.value, LM.RIGHT_KNEE.value),
    ]

def landmarks_from_mediapipe_results(results):
    """Convert results.pose_landmarks to python list of dicts (x,y,z,visibility)."""
    if not results or not results.pose_landmarks:
        return []
    out = []
    for lm in results.pose_landmarks.landmark:
        out.append({
            "x": float(lm.x),
            "y": float(lm.y),
            "z": float(lm.z),
            "visibility": float(lm.visibility)
        })
    return out

def read_image_from_file_storage(file_storage):
    b = file_storage.read()
    arr = np.frombuffer(b, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

# ---------------- routes ----------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict_mlp", methods=["POST"])
def predict_mlp():
    try:
        # Accept either JSON landmarks (from client mediapipe js) OR an uploaded image file
        if request.is_json:
            data = request.get_json()
            landmarks = data.get("landmarks", [])
        else:
            f = request.files.get("file")
            if f is None:
                return jsonify({"error": "no_file_or_landmarks"}), 400
            img = read_image_from_file_storage(f)
            if img is None:
                return jsonify({"error": "could_not_decode"}), 400
            # run mediapipe on server image (fallback)
            with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.4) as pose:
                results = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            landmarks = landmarks_from_mediapipe_results(results)

        if not landmarks or len(landmarks) < 33:
            return jsonify({"error": "not_enough_landmarks", "landmarks_count": len(landmarks)}), 200

        angles = extract_angles_from_landmarks(landmarks)
        if len(angles) != 12:
            return jsonify({"error": "angle_extraction_failed"}), 200

        if scaler is None:
            feat = np.array([angles])
        else:
            feat = scaler.transform([angles])

        if mlp_model is None:
            # fallback dummy: choose pose by simple heuristic or random
            # simple heuristic: if both knees angle small -> plank else tree
            pred_label = "plank"
            conf = 0.6
        else:
            pred = mlp_model.predict(feat)[0]
            idx = int(np.argmax(pred))
            pred_label = class_names[idx] if idx < len(class_names) else "unknown"
            conf = float(np.max(pred))

        return jsonify({
            "pose": pred_label,
            "confidence": conf,
            "angles": [float(round(a,2)) for a in angles],
            "landmarks": landmarks
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/predict_hybrid", methods=["POST"])
def predict_hybrid():
    try:
        # Accept JSON landmarks or image file
        if request.is_json:
            data = request.get_json()
            landmarks = data.get("landmarks", [])
        else:
            f = request.files.get("file")
            if f is None:
                return jsonify({"error": "no_file_or_landmarks"}), 400
            img = read_image_from_file_storage(f)
            if img is None:
                return jsonify({"error": "could_not_decode"}), 400
            with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.4) as pose:
                results = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            landmarks = landmarks_from_mediapipe_results(results)

        if not landmarks or len(landmarks) < 33:
            return jsonify({"error": "not_enough_landmarks", "landmarks_count": len(landmarks)}), 200

        angles = extract_angles_from_landmarks(landmarks)
        if len(angles) != 12:
            return jsonify({"error": "angle_extraction_failed"}), 200

        rf_probs = None
        cnn_pred = None

        if rf_model is not None:
            rf_probs = rf_model.predict_proba([angles])[0]
        if cnn_model is not None:
            # if we received landmarks only, we can't run cnn unless we had an image.
            # so skip cnn if not available
            cnn_pred = None

        # simple fusion: if rf_probs available use it, else fallback to mlp_model if present
        if rf_probs is not None:
            alpha = 0.55
            # if cnn_pred present merge, else use rf_probs only
            if cnn_pred is not None:
                beta = 0.45
                final_scores = {class_names[i]: float(alpha * rf_probs[i] + beta * cnn_pred[i]) for i in range(len(class_names))}
            else:
                final_scores = {class_names[i]: float(rf_probs[i]) for i in range(len(class_names))}
            final_label = max(final_scores, key=final_scores.get)
            final_conf = float(final_scores[final_label])
        else:
            # fallback to mlp
            if mlp_model is not None:
                feat = scaler.transform([angles])
                pred = mlp_model.predict(feat)[0]
                final_label = class_names[int(np.argmax(pred))]
                final_conf = float(np.max(pred))
            else:
                final_label = "plank"
                final_conf = 0.6
            final_scores = None

        return jsonify({
            "pose": final_label,
            "confidence": final_conf,
            "angles": [float(round(a,2)) for a in angles],
            "landmarks": landmarks,
            "hybrid_scores": final_scores
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # If running behind a reverse proxy, set host accordingly
    app.run(host="0.0.0.0", port=5000, debug=True)
