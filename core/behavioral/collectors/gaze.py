import cv2
import mediapipe as mp
import math
import time
import threading
import logging

logger = logging.getLogger(__name__)

class BlinkMonitor:
    def __init__(self):
        # The true 3D Face Mesh is back online
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.enabled = True
        self.running = False
        self.cap = None
        self.thread = None
        
        self.blink_count = 0
        self.blink_durations = []
        self.is_blinking = False
        self.blink_start = 0
        self.face_detected = False
        self._face_lost_time = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()
        logger.info("BlinkMonitor thread started (Startup-Grade 3D Face Mesh Active).")

    def stop(self):
        self.running = False
        self.enabled = False
        if self.cap and self.cap.isOpened():
            self.cap.release()

    def toggle_privacy(self) -> bool:
        self.enabled = not self.enabled
        if not self.enabled and self.cap:
            self.cap.release()
            self.cap = None
            logger.info("Camera privacy ON (Hardware released).")
        else:
            logger.info("Camera privacy OFF (Hardware active).")
        return self.enabled

    def _euclidean(self, p1, p2):
        return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

    def _calculate_ear(self, landmarks, eye_indices):
        v1 = self._euclidean(landmarks[eye_indices[1]], landmarks[eye_indices[5]])
        v2 = self._euclidean(landmarks[eye_indices[2]], landmarks[eye_indices[4]])
        h = self._euclidean(landmarks[eye_indices[0]], landmarks[eye_indices[3]])
        if h == 0: return 0
        return (v1 + v2) / (2.0 * h)

    def _monitor_loop(self):
        LEFT_EYE = [33, 160, 158, 133, 153, 144]
        RIGHT_EYE = [362, 385, 387, 263, 373, 380]
        EAR_THRESHOLD = 0.22 

        while self.running:
            if not self.enabled:
                time.sleep(1)
                continue

            if self.cap is None or not self.cap.isOpened():
                self.cap = cv2.VideoCapture(0)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

            success, image = self.cap.read()
            if not success:
                time.sleep(0.1)
                continue

            image.flags.writeable = False
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(image)

            if results.multi_face_landmarks:
                self.face_detected = True
                self._face_lost_time = None
                landmarks = results.multi_face_landmarks[0].landmark
                left_ear = self._calculate_ear(landmarks, LEFT_EYE)
                right_ear = self._calculate_ear(landmarks, RIGHT_EYE)
                avg_ear = (left_ear + right_ear) / 2.0

                if avg_ear < EAR_THRESHOLD:
                    if not self.is_blinking:
                        self.is_blinking = True
                        self.blink_start = time.time()
                else:
                    if self.is_blinking:
                        self.is_blinking = False
                        duration = (time.time() - self.blink_start) * 1000 
                        if 50 < duration < 500: 
                            self.blink_count += 1
                            self.blink_durations.append(duration)
                            if len(self.blink_durations) > 20:
                                self.blink_durations.pop(0)
            else:
                self.face_detected = False
                if self._face_lost_time is None:
                    self._face_lost_time = time.time()

            time.sleep(0.03) 

    def get_current_metrics(self) -> dict:
        if not self.enabled or self.blink_count == 0:
            return None
        
        avg_dur = sum(self.blink_durations) / len(self.blink_durations) if self.blink_durations else 150
        bpm = self.blink_count * 2 
        self.blink_count = 0 
        
        return {
            "blinks_per_min": bpm,
            "avg_blink_duration": avg_dur,
            "face_detected": self.face_detected,
        }