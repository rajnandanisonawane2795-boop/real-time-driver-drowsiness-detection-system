import cv2
import dlib
import numpy as np
import pandas as pd
from scipy.spatial import distance
import threading
import time

# ── NEW: Alarm ───────────────────────────────────────────────────────────────
try:
    import winsound
    def play_alarm():
        while alarm_active:
            winsound.Beep(880, 400)
            time.sleep(0.2)
except ImportError:
    def play_alarm():
        while alarm_active:
            print("\a", end="", flush=True)
            time.sleep(0.5)

alarm_active = False
alarm_thread = None

def start_alarm():
    global alarm_active, alarm_thread
    if not alarm_active:
        alarm_active = True
        alarm_thread = threading.Thread(target=play_alarm, daemon=True)
        alarm_thread.start()

def stop_alarm():
    global alarm_active
    alarm_active = False

# ── ORIGINAL: Eye Aspect Ratio ───────────────────────────────────────────────
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def draw_rectangle(frame, shape, color=(0, 255, 0)):
    leftEye = shape[36:42]
    rightEye = shape[42:48]
    leftEyeHull = cv2.convexHull(leftEye)
    rightEyeHull = cv2.convexHull(rightEye)
    cv2.drawContours(frame, [leftEyeHull], -1, color, 1)
    cv2.drawContours(frame, [rightEyeHull], -1, color, 1)

# ── ORIGINAL: Initialize Dlib ────────────────────────────────────────────────
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# ── ORIGINAL: Start webcam ───────────────────────────────────────────────────
cap = cv2.VideoCapture(0)

# ── ORIGINAL: Blink detection parameters ────────────────────────────────────
EYE_AR_THRESH = 0.3
EYE_AR_CONSEC_FRAMES = 3

# ── NEW: Drowsiness thresholds ───────────────────────────────────────────────
WARN_SECONDS  = 2.0   # show warning after eyes closed this long
ALARM_SECONDS = 3.0   # trigger alarm after eyes closed this long

# ── ORIGINAL: Counters ───────────────────────────────────────────────────────
blink_counter = 0
frame_counter = 0

# ── NEW: Drowsiness counters ─────────────────────────────────────────────────
alert_counter     = 0
eyes_closed_start = None

# ── ORIGINAL: Data recording ─────────────────────────────────────────────────
blink_data = []

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 0)

        for face in faces:
            shape = predictor(gray, face)
            shape = np.array([[p.x, p.y] for p in shape.parts()])

            leftEye  = shape[42:48]
            rightEye = shape[36:42]

            leftEAR  = eye_aspect_ratio(leftEye)
            rightEAR = eye_aspect_ratio(rightEye)
            ear = (leftEAR + rightEAR) / 2.0
            print(f"EAR: {ear:.3f}")

            if ear < EYE_AR_THRESH:
                frame_counter += 1

                # ── NEW: Track how long eyes have been closed ────────────────
                if eyes_closed_start is None:
                    eyes_closed_start = time.time()
                closed_sec = time.time() - eyes_closed_start

                # ── NEW: Change eye outline to red when closed ───────────────
                draw_rectangle(frame, shape, color=(0, 0, 255))

                # ── NEW: Warning text ────────────────────────────────────────
                if closed_sec >= WARN_SECONDS:
                    cv2.putText(frame, "⚠ DROWSINESS DETECTED!", (10, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2)

                # ── NEW: Alarm ───────────────────────────────────────────────
                if closed_sec >= ALARM_SECONDS:
                    cv2.putText(frame, "WAKE UP! EYES CLOSED!", (10, 130),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 3)
                    start_alarm()
                    alert_counter += 1
                    blink_data.append({'Type': 'ALARM', 'Closed_sec': round(closed_sec, 2)})

                # ── NEW: Show closed time on screen ─────────────────────────
                cv2.putText(frame, f"Eyes closed: {closed_sec:.1f}s", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

            else:
                # ── ORIGINAL: Blink counter ──────────────────────────────────
                if frame_counter >= EYE_AR_CONSEC_FRAMES:
                    blink_counter += 1
                    blink_data.append({'Type': 'blink', 'Closed_sec': 0})
                frame_counter = 0

                # ── NEW: Reset drowsiness tracking ───────────────────────────
                eyes_closed_start = None
                stop_alarm()

                # ── ORIGINAL: Green eye outline when open ────────────────────
                draw_rectangle(frame, shape, color=(0, 255, 0))

        # ── ORIGINAL: HUD ────────────────────────────────────────────────────
        cv2.putText(frame, f"Blink Count: {blink_counter}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # ── NEW: Show alert count ────────────────────────────────────────────
        cv2.putText(frame, f"Alerts: {alert_counter}", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)

        cv2.imshow("Frame", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    stop_alarm()
    # ── ORIGINAL: Save data ──────────────────────────────────────────────────
    blink_data.append({'Type': 'SUMMARY', 'Total_Blinks': blink_counter, 'Total_Alarms': alert_counter})
    pd.DataFrame(blink_data).to_csv('data.csv', index=False)
    cap.release()
    cv2.destroyAllWindows()
