# main.py

import sys
from pathlib import Path
# Ensure package root is on sys.path so `from core.*` / `from utils.*` resolve
# regardless of the working directory the user launches from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import time
import argparse
import logging
from core.detector import FaceDetector
from core.emotion_engine import EmotionEngine
from core.tracker import SimpleFaceTracker
from core.preprocessor import FramePreprocessor
from utils.metrics import PerformanceMetrics
from utils.logger import get_logger
from utils.config import config

logger = get_logger("Main")

def draw_overlay(
    frame, box, face_id, emotion_result, metrics
):
    x, y, w, h = box
    emotion = emotion_result.get("dominant_emotion", "?")
    conf = emotion_result.get("confidence", 0.0)
    emoji = emotion_result.get("emoji", "")
    inf_ms = emotion_result.get("inference_ms", 0)

    # Bounding box
    cv2.rectangle(frame, (x, y), (x+w, y+h), config.BOX_COLOR, config.THICKNESS)

    # Emotion label
    label = f"#{face_id} {emoji} {emotion.upper()} ({conf:.0%})"
    cv2.putText(
        frame, label, (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE,
        config.TEXT_COLOR, config.THICKNESS
    )

    # FPS & inference overlay (top-left)
    fps_text = f"FPS: {metrics.fps}  |  Inference: {inf_ms}ms"
    cv2.putText(
        frame, fps_text, (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2
    )

def run():
    parser = argparse.ArgumentParser(description="Emotion AI CLI Modernized Runner")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="Camera device index")
    parser.add_argument("--fps", type=int, default=config.TARGET_FPS, help="Target frames per second limit")
    parser.add_argument("--headless", action="store_true", help="Run without opening window (headless mode)")
    parser.add_argument("--confidence", type=float, default=config.FACE_DETECTION_CONFIDENCE, help="Min face detection confidence")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug logs")
    parser.add_argument("--inference-interval", type=int, default=config.INFERENCE_INTERVAL, help="DeepFace inference frame interval")
    
    args = parser.parse_args()

    # Apply arguments to global config
    config.CAMERA_INDEX = args.camera
    config.TARGET_FPS = args.fps
    config.HEADLESS = args.headless
    config.FACE_DETECTION_CONFIDENCE = args.confidence
    config.INFERENCE_INTERVAL = args.inference_interval
    if args.debug:
        config.LOG_VERBOSE = True
        logging.getLogger().setLevel(logging.DEBUG)
        for log_name in logging.root.manager.loggerDict:
            logging.getLogger(log_name).setLevel(logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    logger.info(f"Starting Emotion AI System (Headless={config.HEADLESS}, Camera={config.CAMERA_INDEX}, Confidence={config.FACE_DETECTION_CONFIDENCE})...")

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    detector = FaceDetector()
    engine = EmotionEngine()
    tracker = SimpleFaceTracker()
    preprocessor = FramePreprocessor()
    metrics = PerformanceMetrics()

    # Emotion cache per face ID
    emotion_cache = {}
    frame_count = 0

    if not config.HEADLESS:
        logger.info("Press 'Q' to quit CLI webcam view.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("Camera read failed.")
                break

            metrics.tick()
            frame_count += 1

            # Step 1: Detect faces on raw frame
            boxes = detector.detect(frame)

            # Step 2: Track faces
            tracked = tracker.update(boxes)  # {id: box}

            # Step 3: Emotion inference (every N frames)
            current_emotions = []
            for face_id, box in tracked.items():
                if frame_count % config.INFERENCE_INTERVAL == 0:
                    roi = detector.extract_face_roi(frame, box)
                    if roi.size > 0:
                        t0 = time.time()
                        result = engine.predict(roi)
                        metrics.log_inference(time.time() - t0)
                        if result:
                            emotion_cache[face_id] = result

                if face_id in emotion_cache:
                    emotion = emotion_cache[face_id]["dominant_emotion"]
                    conf = emotion_cache[face_id]["confidence"]
                    current_emotions.append(f"Face #{face_id}: {emotion} ({conf:.0%})")

            # Logging metrics in headless mode, or debug outputs
            if config.HEADLESS:
                if current_emotions:
                    logger.info(f"[Frame {frame_count}] FPS: {metrics.fps} | " + " | ".join(current_emotions))
                elif frame_count % 30 == 0:
                    logger.debug(f"[Frame {frame_count}] Tracking active. No faces detected.")
                # Pacing sleep to match target FPS in headless mode
                time.sleep(max(0.001, 1.0 / config.TARGET_FPS))
            else:
                display_frame = preprocessor.preprocess_frame(frame)
                for face_id, box in tracked.items():
                    if face_id in emotion_cache:
                        draw_overlay(display_frame, box, face_id, emotion_cache[face_id], metrics)
                
                cv2.imshow("Emotion AI - Real Time", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logger.info("Quit signal received.")
                    break
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received. Shutting down.")

    cap.release()
    if not config.HEADLESS:
        cv2.destroyAllWindows()
    logger.info(f"Session ended. Final stats: {metrics.summary()}")

if __name__ == "__main__":
    run()