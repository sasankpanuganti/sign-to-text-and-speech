# python -m venv venv
# venv\Scripts\activate  (Windows)
# pip install -r requirements.txt

import os
import warnings
import logging
import platform
import cv2
import pickle
import mediapipe as mp
import numpy as np

from flask import Flask, render_template, Response, request
from flask_socketio import SocketIO, emit

# -----------------------------
#  SUPPRESS WARNINGS
# -----------------------------
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['GLOG_minloglevel'] = '2'

logging.getLogger('absl').setLevel(logging.ERROR)

warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*deprecated.*")
warnings.filterwarnings("ignore", message=".*InconsistentVersionWarning.*")

# -----------------------------
#   FLASK + SOCKET
# -----------------------------
app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app, cors_allowed_origins="*")

# -----------------------------
#   LOAD MODEL
# -----------------------------
try:
    model_dict = pickle.load(open('./model.p', 'rb'))
    model = model_dict['model']
except Exception as e:
    print("Error loading the model:", e)
    model = None


@app.route('/')
def index():
    return render_template('index.html')


@socketio.on('connect')
def handle_connect():
    print("Client connected")


# ----------------------------------------------------
#   FIXED CAMERA OPENING (WINDOWS → CAP_DSHOW)
# ----------------------------------------------------
def open_camera():
    is_windows = platform.system().lower() == "windows"

    backend = cv2.CAP_DSHOW if is_windows else cv2.CAP_ANY

    print("Trying to open camera at index 0 using backend:", backend)

    cap = cv2.VideoCapture(0, backend)

    if cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None:
            print("✔ Camera opened successfully at index 0")
            return cap
        else:
            print("⚠ Camera opened but no frames received.")
            cap.release()

    print("❌ ERROR: Could not access camera at index 0")
    return None


# ----------------------------------------------------
#   MAIN FRAME GENERATOR
# ----------------------------------------------------
def generate_frames():

    cap = open_camera()

    # If camera not found → show placeholder forever
    if cap is None:
        print("Showing error placeholder frame...")

        error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(error_frame, "Camera Not Available", (50, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)

        ret, buffer = cv2.imencode('.jpg', error_frame)
        error_bytes = buffer.tobytes()

        while True:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' +
                   error_bytes + b'\r\n')

    # --------------------------
    #  MEDIAPIPE INIT
    # --------------------------
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # LABELS
    labels_dict = {
        0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J',
        10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S',
        19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y', 25: 'Z', 26: 'Hello',
        27: 'Done', 28: 'Thank You', 29: 'I Love you', 30: 'Sorry', 31: 'Please',
        32: 'You are welcome.'
    }

    frame_count = 0

    # ----------------------------------------------------
    #   FRAME LOOP
    # ----------------------------------------------------
    while True:
        try:
            data_aux, x_, y_ = [], [], []

            ret, frame = cap.read()

            if not ret or frame is None:
                print("⚠ Warning: Could not read frame.")
                continue

            frame = cv2.flip(frame, 1)
            H, W, _ = frame.shape

            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:

                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )

                    # extract landmark positions
                    for lm in hand_landmarks.landmark:
                        x_.append(lm.x)
                        y_.append(lm.y)

                    for lm in hand_landmarks.landmark:
                        data_aux.append(lm.x - min(x_))
                        data_aux.append(lm.y - min(y_))

                    x1 = int(min(x_) * W) - 10
                    y1 = int(min(y_) * H) - 10
                    x2 = int(max(x_) * W) + 10
                    y2 = int(max(y_) * H) + 10

                    # -------------------------------------
                    #  PREDICTION
                    # -------------------------------------
                    if model is not None:
                        prediction = model.predict([np.asarray(data_aux)])
                        prediction_proba = model.predict_proba([np.asarray(data_aux)])
                        confidence = max(prediction_proba[0])
                        predicted_character = labels_dict[int(prediction[0])]

                        socketio.emit(
                            'prediction',
                            {'text': predicted_character, 'confidence': float(confidence)}
                        )

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        cv2.putText(
                            frame,
                            f"{predicted_character} ({confidence*100:.1f}%)",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.1,
                            (0, 255, 0),
                            3
                        )

            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' +
                   frame_bytes + b'\r\n')

            frame_count += 1
            if frame_count % 100 == 0:
                print(f"Processed {frame_count} frames")

        except Exception as e:
            print("Error in generate_frames:", e)
            break

    cap.release()
    hands.close()


@app.route('/video_feed')
def video_feed():
    print("Video feed accessed from", request.remote_addr)
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


if __name__ == '__main__':
    socketio.run(app, debug=True)
