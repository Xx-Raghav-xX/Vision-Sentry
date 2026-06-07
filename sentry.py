import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from plyer import notification
import time
import sys

# ────────────────────────────────────────────────
# CONFIGURATION
# ────────────────────────────────────────────────

COOLDOWN_SECONDS = 6
MIN_DETECTION_CONFIDENCE = 0.55     # 0.5–0.7 range; higher = fewer false positives
MIN_SUPPRESSION_THRESHOLD = 0.3     # NMS threshold; higher = stricter overlapping suppression
MIN_FACE_SIZE_PX = 60               # Approximate minimum face size in pixels (filter noise)

# Path to the downloaded model file (must be in the same folder or use full path)
MODEL_PATH = 'blaze_face_short_range.tflite'
# If the file is somewhere else, use absolute path like this:
# MODEL_PATH = r'C:\Users\Raghav Chhabra\Downloads\blaze_face_short_range.tflite'

# ────────────────────────────────────────────────
# MEDIAPIPE TASKS SETUP – Face Detector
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
    print(f"Face Detector loaded successfully from: {MODEL_PATH} ✓")
except Exception as e:
    print("ERROR: Failed to create Face Detector")
    print("Possible causes:")
    print("1. File does not exist at the specified path")
    print("2. File is corrupted or not a valid .tflite model")
    print("3. Wrong file name or path")
    print(f"Error message: {e}")
    sys.exit(1)

# ────────────────────────────────────────────────
# WEBCAM SETUP
# ────────────────────────────────────────────────

cap = cv2.VideoCapture(1)  # 1 = DroidCam (0 = built-in)
if not cap.isOpened():
    print("ERROR: Cannot open webcam. Check permissions or if another app is using it.")
    sys.exit(1)

print("Camera started. Press 'q' to quit.")

last_alert_time = 0
frame_timestamp = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame. Exiting.")
        break

    # Convert BGR to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Increment timestamp (approximate 30 fps)
    frame_timestamp += 33

    # Perform face detection
    detection_result = detector.detect_for_video(mp_image, frame_timestamp)

    detected_faces = detection_result.detections

    current_time = time.time()

    if len(detected_faces) >= 2:
        # Sort by bounding box area (largest = closest / primary user)
        sorted_faces = sorted(
            detected_faces,
            key=lambda d: (d.bounding_box.width * d.bounding_box.height),
            reverse=True
        )

        # Draw primary (user) face in GREEN
        user_face = sorted_faces[0]
        bbox = user_face.bounding_box
        cv2.rectangle(
            frame,
            (bbox.origin_x, bbox.origin_y),
            (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height),
            (0, 255, 0),  # Green
            2
        )

        # Draw additional (potential surfer) faces in RED
        for face in sorted_faces[1:]:
            bbox = face.bounding_box
            cv2.rectangle(
                frame,
                (bbox.origin_x, bbox.origin_y),
                (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height),
                (0, 0, 255),  # Red
                2
            )

        # Trigger notification if cooldown passed
        if current_time - last_alert_time > COOLDOWN_SECONDS:
            try:
                notification.notify(
                    title='Vision Sentry ALERT!',
                    message='Potential shoulder surfer detected!\n(Extra face visible in camera)',
                    app_name='Vision Sentry',
                    timeout=10
                )
                last_alert_time = current_time
                print("→ Shoulder surfer alert sent")
            except Exception as e:
                print("Notification failed:", e)

    # Show number of detected faces on screen
    cv2.putText(
        frame,
        f"Faces: {len(detected_faces)}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    # Display the frame
    cv2.imshow('Vision Sentry - Shoulder Surfing Prevention', frame)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Quitting Vision Sentry...")
        break

# ────────────────────────────────────────────────
# CLEANUP
# ────────────────────────────────────────────────

cap.release()
cv2.destroyAllWindows()
detector.close()
print("Vision Sentry closed cleanly.")