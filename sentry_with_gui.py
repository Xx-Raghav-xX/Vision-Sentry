import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from plyer import notification
import time
import sys
import tkinter as tk
from tkinter import ttk
import threading
import wmi  # for brightness control
import ctypes  # for LockWorkStation

# ────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────

COOLDOWN_SECONDS = 6
MIN_DETECTION_CONFIDENCE = 0.55
MIN_SUPPRESSION_THRESHOLD = 0.3
MODEL_PATH = 'blaze_face_short_range.tflite'  # must exist in same folder

# ────────────────────────────────────────────────
# GLOBAL FLAGS (controlled by GUI)
# ────────────────────────────────────────────────

dim_screen_enabled = False
lock_screen_enabled = False

def update_settings():
    global dim_screen_enabled, lock_screen_enabled
    dim_screen_enabled = var_dim.get()
    lock_screen_enabled = var_lock.get()

# ────────────────────────────────────────────────
# GUI SETUP (runs in main thread)
# ────────────────────────────────────────────────

root = tk.Tk()
root.title("Vision Sentry Controls")
root.geometry("320x180")
root.attributes('-topmost', True)  # keep on top (optional: remove if annoying)

frame = ttk.Frame(root, padding=15)
frame.pack(fill=tk.BOTH, expand=True)

ttk.Label(frame, text="Action when surfer detected:", font=("Arial", 11, "bold")).pack(pady=(0,10))

var_dim = tk.BooleanVar(value=False)
var_lock = tk.BooleanVar(value=False)
var_notify = tk.BooleanVar(value=True)  # always on, just for info

ttk.Checkbutton(frame, text="Dim screen to 0% brightness", variable=var_dim,
                command=update_settings).pack(anchor="w", pady=4)
ttk.Checkbutton(frame, text="Lock Windows screen", variable=var_lock,
                command=update_settings).pack(anchor="w", pady=4)
ttk.Checkbutton(frame, text="Just show notification (always active)", variable=var_notify,
                state="disabled").pack(anchor="w", pady=4)

ttk.Label(frame, text="Camera detection running in background...", font=("Arial", 9)).pack(pady=15)

# Update settings once at start
update_settings()

# ────────────────────────────────────────────────
# MEDIAPIPE SETUP
# ────────────────────────────────────────────────

BaseOptions = python.BaseOptions
FaceDetector = vision.FaceDetector
FaceDetectorOptions = vision.FaceDetectorOptions

options = FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    min_suppression_threshold=MIN_SUPPRESSION_THRESHOLD
)

try:
    detector = FaceDetector.create_from_options(options)
    print("Face Detector loaded [OK]")
except Exception as e:
    print("Model load error:", e)
    sys.exit(1)

# ────────────────────────────────────────────────
# HELPER FUNCTIONS FOR ACTIONS
# ────────────────────────────────────────────────

def set_brightness(level):  # 0-100
    try:
        c = wmi.WMI(namespace='wmi')
        methods = c.WmiMonitorBrightnessMethods()[0]
        methods.WmiSetBrightness(level, 0)  # 0 = immediate change
    except Exception as e:
        print("Brightness control failed (may not work on external monitor):", e)

def lock_screen():
    try:
        ctypes.windll.user32.LockWorkStation()
    except Exception as e:
        print("Lock screen failed:", e)

# ────────────────────────────────────────────────
# CAMERA DETECTION LOOP (in separate thread)
# ────────────────────────────────────────────────

def detection_loop():
    cap = cv2.VideoCapture(1)  # 1 = DroidCam (0 = built-in)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    print("Camera running. Close GUI to exit.")
    last_alert = 0
    frame_timestamp = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        frame_timestamp += 33

        detection_result = detector.detect_for_video(mp_image, frame_timestamp)
        detected_faces = detection_result.detections

        current_time = time.time()

        surfer_detected = len(detected_faces) >= 2

        if surfer_detected:
            # Sort by size (largest = user)
            sorted_faces = sorted(
                detected_faces,
                key=lambda d: (d.bounding_box.width * d.bounding_box.height),
                reverse=True
            )

            # Draw user GREEN
            bbox = sorted_faces[0].bounding_box
            cv2.rectangle(frame, (bbox.origin_x, bbox.origin_y),
                          (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height),
                          (0, 255, 0), 2)

            # Draw surfers RED
            for face in sorted_faces[1:]:
                bbox = face.bounding_box
                cv2.rectangle(frame, (bbox.origin_x, bbox.origin_y),
                              (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height),
                              (0, 0, 255), 2)

            # Actions
            if current_time - last_alert > COOLDOWN_SECONDS:
                # Always notify
                try:
                    notification.notify(
                        title='Vision Sentry ALERT!',
                        message='Potential shoulder surfer detected!',
                        timeout=8
                    )
                except:
                    pass

                # Optional actions
                if dim_screen_enabled:
                    set_brightness(0)

                if lock_screen_enabled:
                    lock_screen()

                last_alert = current_time

        # Optional: show count
        cv2.putText(frame, f"Faces: {len(detected_faces)}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        cv2.imshow('Vision Sentry Camera', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("Detection stopped.")

# Start detection in background thread
threading.Thread(target=detection_loop, daemon=True).start()

# Start GUI (blocks until closed)
root.mainloop()

print("Program ended.")