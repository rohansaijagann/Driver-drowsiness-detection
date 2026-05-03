"""
Drowsiness Detection System — MediaPipe 0.10+ compatible
pip install opencv-python mediapipe numpy
Run: python drowsiness_detector_v2.py   |   Press Q to quit
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
import time, sys, threading, platform, os, urllib.request

# ── CONFIG ────────────────────────────────────────────────────────────────────
EAR_THRESHOLD     = 0.22   # below this → eye is closing
EAR_CONSEC_FRAMES = 20     # consecutive frames before alarm triggers
CAMERA_INDEX      = 0

MODEL_PATH = "face_landmarker.task"
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "face_landmarker/face_landmarker/float16/1/face_landmarker.task")

# Eye landmark indices 
LEFT_EYE  = [33,  160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("[INFO] Downloading face_landmarker.task (~29 MB) ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Download complete.")

# ── ALARM (background thread, cross-platform) ─────────────────────────────────
_alarm_on = False

def _beep_loop():
    os_name = platform.system()
    while _alarm_on:
        try:
            if os_name == "Windows":
                import winsound
                winsound.Beep(1000, 500)
            elif os_name == "Darwin":
                import subprocess
                subprocess.run(["afplay", "/System/Library/Sounds/Ping.aiff"],
                               capture_output=True)
            else:
                import subprocess
                r = subprocess.run(["beep", "-f", "1000", "-l", "500"],
                                   capture_output=True)
                if r.returncode != 0:
                    print('\a', end='', flush=True)
                    time.sleep(0.6)
        except Exception:
            print('\a', end='', flush=True)
            time.sleep(0.6)

def start_alarm():
    global _alarm_on
    if not _alarm_on:
        _alarm_on = True
        threading.Thread(target=_beep_loop, daemon=True).start()

def stop_alarm():
    global _alarm_on
    _alarm_on = False

# ── EAR CALCULATION ───────────────────────────────────────────────────────────
def ear(lm, indices, W, H):
    """Eye Aspect Ratio — falls toward 0 when eye closes."""
    p = np.array([(lm[i].x * W, lm[i].y * H) for i in indices], dtype=np.float64)
    A = np.linalg.norm(p[1] - p[5])
    B = np.linalg.norm(p[2] - p[4])
    C = np.linalg.norm(p[0] - p[3])
    return (A + B) / (2.0 * C + 1e-6)

def eye_pts(lm, indices, W, H):
    return [(int(lm[i].x * W), int(lm[i].y * H)) for i in indices]

# ── DRAWING ───────────────────────────────────────────────────────────────────
def draw_eye(frame, pts, color):
    for i in range(len(pts)):
        cv2.line(frame, pts[i], pts[(i + 1) % len(pts)], color, 1, cv2.LINE_AA)

def draw_hud(frame, ear_val, status, counter, H, W):
    ov = frame.copy()
    cv2.rectangle(ov, (0, H - 70), (W, H), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, f"EAR: {ear_val:.3f}",         (12, H-42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Threshold: {EAR_THRESHOLD}",  (12, H-16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150,150,150), 1, cv2.LINE_AA)

    bw = int((min(counter, EAR_CONSEC_FRAMES) / EAR_CONSEC_FRAMES) * (W//2 - 20))
    cv2.rectangle(frame, (W//2, H-55), (W-10, H-35), (50,50,50), -1)
    bc = (0, 200, 255) if counter < EAR_CONSEC_FRAMES else (0, 0, 255)
    cv2.rectangle(frame, (W//2, H-55), (W//2+bw, H-35), bc, -1)
    cv2.putText(frame, "Eye-close timer", (W//2, H-60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1, cv2.LINE_AA)

    sc = (0, 230, 0) if status == "AWAKE" else (0, 0, 255)
    cv2.putText(frame, status, (W//2+5, H-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, sc, 2, cv2.LINE_AA)

def draw_banner(frame, H, W, visible):
    if not visible:
        return
    ov = frame.copy()
    cv2.rectangle(ov, (0, H//2-70), (W, H//2+70), (0, 0, 180), -1)
    cv2.addWeighted(ov, 0.45, frame, 0.55, 0, frame)
    txt = "DROWSY!  WAKE UP!"
    fs, th = 1.4, 3
    (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, fs, th)
    tx, ty = (W-tw)//2, H//2 + tht//2
    cv2.putText(frame, txt, (tx+3, ty+3), cv2.FONT_HERSHEY_DUPLEX, fs, (0,0,0),   th+2, cv2.LINE_AA)
    cv2.putText(frame, txt, (tx,   ty  ), cv2.FONT_HERSHEY_DUPLEX, fs, (0,60,255), th,   cv2.LINE_AA)

# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    ensure_model()

    # New MediaPipe Tasks API (works with mediapipe >= 0.10)
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {CAMERA_INDEX}.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("[INFO] Started. Press Q to quit.")

    counter       = 0
    drowsy        = False
    status        = "AWAKE"
    blink         = True
    last_blink    = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Camera read failed.")
            break

        frame       = cv2.flip(frame, 1)
        H, W        = frame.shape[:2]
        mp_img      = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result      = detector.detect(mp_img)
        ear_val     = 0.0

        if result.face_landmarks:
            lm        = result.face_landmarks[0]
            ear_val   = (ear(lm, LEFT_EYE, W, H) + ear(lm, RIGHT_EYE, W, H)) / 2.0
            ec        = (0, 255, 180) if ear_val >= EAR_THRESHOLD else (0, 140, 255)
            draw_eye(frame, eye_pts(lm, LEFT_EYE,  W, H), ec)
            draw_eye(frame, eye_pts(lm, RIGHT_EYE, W, H), ec)

            if ear_val < EAR_THRESHOLD:
                counter += 1
            else:
                counter = 0
                if drowsy:
                    drowsy = False; status = "AWAKE"; stop_alarm()

            if counter >= EAR_CONSEC_FRAMES and not drowsy:
                drowsy = True; status = "DROWSY"; start_alarm()
        else:
            counter = 0
            if drowsy:
                drowsy = False; status = "AWAKE"; stop_alarm()

        # Blink banner every 0.4 s
        if time.time() - last_blink > 0.4:
            blink = not blink; last_blink = time.time()

        if drowsy:
            draw_banner(frame, H, W, blink)
        draw_hud(frame, ear_val, status, counter, H, W)

        cv2.imshow("Drowsiness Detector  [Q = quit]", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    stop_alarm()
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("[INFO] Done.")

if __name__ == "__main__":
    main()