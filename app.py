import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import joblib
import time

# ----------------------------------------------------------
# LOAD MODEL + SCALER
# ----------------------------------------------------------
mlp_model = tf.keras.models.load_model(
    r"C:\Users\HP\Downloads\yoga_pose_detection\models\mlp_yoga_pose_model.h5"
)
scaler = joblib.load(
    r"C:\Users\HP\Downloads\yoga_pose_detection\models\yoga_pose_scaler.pkl"
)
class_names = ["downdog", "goddess", "plank", "tree", "warrior2"]

# ----------------------------------------------------------
# STREAMLIT PAGE
# ----------------------------------------------------------
st.set_page_config(page_title="Yoga Pose Detection", layout="wide")
st.title(" Real-Time Yoga Pose Detection (MLP + Mediapipe)")
st.markdown("Press **Start Camera** to begin.")

start_btn = st.button("Start Camera")

# ----------------------------------------------------------
# MEDIAPIPE SETUP
# ----------------------------------------------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.55)
mp_draw = mp.solutions.drawing_utils

# ----------------------------------------------------------
# ANGLE CALCULATION
# ----------------------------------------------------------
def calculate_angle(a, b, c):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = abs(np.degrees(radians))
    if angle > 180:
        angle = 360 - angle
    return angle

def extract_pose_angles(results):
    if not results.pose_landmarks:
        return []

    lm = results.pose_landmarks.landmark
    p = mp_pose.PoseLandmark

    angles = [
        calculate_angle(lm[p.LEFT_ELBOW.value], lm[p.LEFT_WRIST.value], lm[p.LEFT_INDEX.value]),
        calculate_angle(lm[p.RIGHT_ELBOW.value], lm[p.RIGHT_WRIST.value], lm[p.RIGHT_INDEX.value]),

        calculate_angle(lm[p.LEFT_SHOULDER.value], lm[p.LEFT_ELBOW.value], lm[p.LEFT_WRIST.value]),
        calculate_angle(lm[p.RIGHT_SHOULDER.value], lm[p.RIGHT_ELBOW.value], lm[p.RIGHT_WRIST.value]),

        calculate_angle(lm[p.LEFT_ELBOW.value], lm[p.LEFT_SHOULDER.value], lm[p.LEFT_HIP.value]),
        calculate_angle(lm[p.RIGHT_HIP.value], lm[p.RIGHT_SHOULDER.value], lm[p.RIGHT_ELBOW.value]),

        calculate_angle(lm[p.LEFT_HIP.value], lm[p.LEFT_KNEE.value], lm[p.LEFT_ANKLE.value]),
        calculate_angle(lm[p.RIGHT_HIP.value], lm[p.RIGHT_KNEE.value], lm[p.RIGHT_ANKLE.value]),

        calculate_angle(lm[p.LEFT_HIP.value], lm[p.LEFT_ANKLE.value], lm[p.LEFT_FOOT_INDEX.value]),
        calculate_angle(lm[p.RIGHT_HIP.value], lm[p.RIGHT_ANKLE.value], lm[p.RIGHT_FOOT_INDEX.value]),

        calculate_angle(lm[p.LEFT_KNEE.value], lm[p.LEFT_HIP.value], lm[p.RIGHT_HIP.value]),
        calculate_angle(lm[p.LEFT_HIP.value], lm[p.RIGHT_HIP.value], lm[p.RIGHT_KNEE.value]),
    ]
    return angles

# ----------------------------------------------------------
# CAMERA STREAM
# ----------------------------------------------------------
if start_btn:
    FRAME_WINDOW = st.image([])

    cap = cv2.VideoCapture(0)

    prediction_history = []
    SMOOTH_WINDOW = 7
    current_pose = None
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            st.write("Camera not detected.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        # ============= FULL BODY NOT VISIBLE =============
        if not results.pose_landmarks:
            cv2.putText(frame, "Show FULL BODY!", (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
            prediction_history = []
            start_time = time.time()
            FRAME_WINDOW.image(frame)
            continue

        # ============= ANGLES =============
        angles = extract_pose_angles(results)
        if len(angles) != 12:
            cv2.putText(frame, "Body Not Clear!", (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
            FRAME_WINDOW.image(frame)
            continue

        # ============= MODEL PREDICTION =============
        X_scaled = scaler.transform([angles])

        preds = mlp_model.predict(X_scaled, verbose=0)[0]
        conf = float(np.max(preds))
        label = class_names[np.argmax(preds)]

        prediction_history.append(label)
        if len(prediction_history) > SMOOTH_WINDOW:
            prediction_history.pop(0)

        final_label = max(set(prediction_history), key=prediction_history.count)

        # TIMER
        if final_label != current_pose:
            current_pose = final_label
            start_time = time.time()

        hold_time = time.time() - start_time

        # PROGRESS BAR
        bar_w = int(300 * conf)
        color = (0, 255, 0) if conf > 0.8 else (0, 255, 255) if conf > 0.5 else (0, 0, 255)

        cv2.rectangle(frame, (50, 50), (350, 75), (255, 255, 255), 2)
        cv2.rectangle(frame, (50, 50), (50 + bar_w, 75), color, -1)

        cv2.putText(frame, f"{final_label} ({conf*100:.1f}%)",
                    (50, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # HOLD TIME
        cv2.putText(frame, f"Hold Time: {hold_time:.1f}s",
                    (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        # DRAW LANDMARKS
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        FRAME_WINDOW.image(frame)
    cap.release()
