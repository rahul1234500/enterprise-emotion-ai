# ui/dashboard.py

"""
Emotion AI — Streamlit Dashboard
Real-time facial emotion analysis with image upload and webcam support.

Run with:  streamlit run ui/dashboard.py
"""

import sys
from pathlib import Path

# Ensure package root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import numpy as np
import cv2
import time
from PIL import Image
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

from core.detector import FaceDetector
from core.emotion_engine import EmotionEngine
from core.preprocessor import FramePreprocessor
from core.inference_manager import ModelManager
from core.tracker import SimpleFaceTracker
from utils.metrics import PerformanceMetrics
from utils.config import config
from utils.logger import get_logger

logger = get_logger("Dashboard")

# ──────────────────────────────────────────────────────────
# WebRTC Video Processor
# ──────────────────────────────────────────────────────────

class EmotionVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.model_manager = ModelManager()
        self.detector = self.model_manager.get_detector()
        self.engine = self.model_manager.get_engine()
        self.tracker = SimpleFaceTracker()
        self.metrics = PerformanceMetrics()
        self.emotion_cache = {}
        self.frame_count = 0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        self.frame_count += 1
        self.metrics.tick()

        # Step 1: Detect faces
        boxes = self.detector.detect(img)

        # Step 2: Track faces
        tracked = self.tracker.update(boxes)

        # Step 3: Emotion prediction
        for face_id, box in tracked.items():
            if self.frame_count % config.INFERENCE_INTERVAL == 0 or face_id not in self.emotion_cache:
                roi = self.detector.extract_face_roi(img, box)
                if roi.size > 0:
                    t0 = time.time()
                    result = self.engine.predict(roi)
                    self.metrics.log_inference(time.time() - t0)
                    if result:
                        self.emotion_cache[face_id] = result

            if face_id in self.emotion_cache:
                x, y, w, h = box
                emotion_result = self.emotion_cache[face_id]
                emotion = emotion_result.get("dominant_emotion", "neutral")
                conf = emotion_result.get("confidence", 0.0)
                emoji = emotion_result.get("emoji", "")

                # Bounding box
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Label
                label = f"#{face_id} {emoji} {emotion.upper()} ({conf:.0%})"
                cv2.putText(
                    img, label, (x, y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
                )

        # FPS overlay
        fps_text = f"FPS: {self.metrics.fps}  |  Inference: {self.metrics.avg_inference_ms:.1f}ms"
        cv2.putText(
            img, fps_text, (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2
        )

        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ──────────────────────────────────────────────────────────
# Page Config & Theme
# ──────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Emotion AI Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for premium look
def get_theme_css(is_dark: bool) -> str:
    """Generate CSS based on current theme."""
    if is_dark:
        return """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

            .stApp {
                font-family: 'Inter', sans-serif;
                background-color: #0a0a0f !important;
                color: #e2e8f0 !important;
            }
            .stApp > header { background-color: #0a0a0f !important; }
            section[data-testid="stMain"] { background-color: #3B3B3F !important; }
            .block-container { color: #e2e8f0 !important; }
            .stMarkdown, .stMarkdown p, .stMarkdown li { color: #cbd5e1 !important; }
            h1, h2, h3, h4, h5, h6 { color: #f1f5f9 !important; }
            .stRadio label, .stCheckbox label, .stSlider label { color: #e2e8f0 !important; }

            .main-header {
                background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #9333ea 100%);
                padding: 2rem 2.5rem; border-radius: 16px; margin-bottom: 2rem;
                color: white; box-shadow: 0 8px 40px rgba(79, 70, 229, 0.4);
                border: 1px solid rgba(139, 92, 246, 0.3);
            }
            .main-header h1 { margin: 0; font-size: 2.2rem; font-weight: 700; letter-spacing: -0.5px; color: #fff !important; }
            .main-header p { margin: 0.5rem 0 0 0; opacity: 0.9; font-size: 1.05rem; color: #e0e7ff !important; }

            .metric-card {
                background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
                padding: 1.5rem; border-radius: 12px; text-align: center;
                border: 1px solid rgba(139, 92, 246, 0.2);
                box-shadow: 0 4px 24px rgba(0,0,0,0.5), 0 0 15px rgba(139, 92, 246, 0.1);
            }
            .metric-card h3 { color: #a5b4fc !important; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.5rem; }
            .metric-card .value { color: #ffffff !important; font-size: 2rem; font-weight: 700; }

            .result-card {
                background: rgba(15, 23, 42, 0.8); border: 1px solid rgba(139, 92, 246, 0.15);
                border-radius: 12px; padding: 1.25rem; margin-bottom: 1rem;
                backdrop-filter: blur(10px); box-shadow: 0 2px 16px rgba(0,0,0,0.3);
            }

            div[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #020617 0%, #0f0a2e 40%, #1a1145 100%) !important;
                border-right: 1px solid rgba(139, 92, 246, 0.2);
            }
            div[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

            .theme-btn {
                display: inline-flex; align-items: center; gap: 0.5rem;
                padding: 0.5rem 1.25rem; border-radius: 25px; font-weight: 600;
                background: linear-gradient(135deg, #fbbf24, #f59e0b); color: #0a0a0f;
                border: none; font-size: 0.9rem;
            }

            .emotion-badge { display: inline-block; padding: 0.4rem 1rem; border-radius: 20px; font-weight: 600; font-size: 0.95rem; margin: 0.25rem; }
            .emotion-happy    { background: linear-gradient(135deg, #fbbf24, #f59e0b); color: #0a0a0f; }
            .emotion-sad      { background: linear-gradient(135deg, #60a5fa, #3b82f6); color: white; }
            .emotion-angry    { background: linear-gradient(135deg, #f87171, #ef4444); color: white; }
            .emotion-neutral  { background: linear-gradient(135deg, #9ca3af, #6b7280); color: white; }
            .emotion-fear     { background: linear-gradient(135deg, #a78bfa, #8b5cf6); color: white; }
            .emotion-surprise { background: linear-gradient(135deg, #34d399, #10b981); color: #0a0a0f; }
            .emotion-disgust  { background: linear-gradient(135deg, #a3e635, #84cc16); color: #0a0a0f; }
        </style>
        """
    else:
        return """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
            .stApp { font-family: 'Inter', sans-serif; background-color: #f0f2f6 !important; }

            .main-header {
                background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a855f7 100%);
                padding: 2rem 2.5rem; border-radius: 16px; margin-bottom: 2rem;
                color: white; box-shadow: 0 8px 32px rgba(99, 102, 241, 0.25);
            }
            .main-header h1 { margin: 0; font-size: 2.2rem; font-weight: 700; letter-spacing: -0.5px; }
            .main-header p { margin: 0.5rem 0 0 0; opacity: 0.9; font-size: 1.05rem; }

            .metric-card {
                background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
                padding: 1.5rem; border-radius: 12px; text-align: center;
                border: 1px solid #e2e8f0;
                box-shadow: 0 4px 12px rgba(0,0,0,0.06);
            }
            .metric-card h3 { color: #6366f1; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.5rem; }
            .metric-card .value { color: #1e293b; font-size: 2rem; font-weight: 700; }

            .result-card {
                background: #ffffff; border: 1px solid #e2e8f0;
                border-radius: 12px; padding: 1.25rem; margin-bottom: 1rem;
                box-shadow: 0 2px 8px rgba(0,0,0,0.04);
            }

            div[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 50%, #e0e7ff 100%);
            }
            div[data-testid="stSidebar"] * { color: #1e293b !important; }

            .theme-btn {
                display: inline-flex; align-items: center; gap: 0.5rem;
                padding: 0.5rem 1.25rem; border-radius: 25px; font-weight: 600;
                background: linear-gradient(135deg, #312e81, #4338ca); color: #ffffff;
                border: none; font-size: 0.9rem;
            }

            .emotion-badge { display: inline-block; padding: 0.4rem 1rem; border-radius: 20px; font-weight: 600; font-size: 0.95rem; margin: 0.25rem; }
            .emotion-happy    { background: linear-gradient(135deg, #fbbf24, #f59e0b); color: #1a1a2e; }
            .emotion-sad      { background: linear-gradient(135deg, #60a5fa, #3b82f6); color: white; }
            .emotion-angry    { background: linear-gradient(135deg, #f87171, #ef4444); color: white; }
            .emotion-neutral  { background: linear-gradient(135deg, #9ca3af, #6b7280); color: white; }
            .emotion-fear     { background: linear-gradient(135deg, #a78bfa, #8b5cf6); color: white; }
            .emotion-surprise { background: linear-gradient(135deg, #34d399, #10b981); color: #1a1a2e; }
            .emotion-disgust  { background: linear-gradient(135deg, #a3e635, #84cc16); color: #1a1a2e; }
        </style>
        """



# ──────────────────────────────────────────────────────────
# Cached Model Loading
# ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading AI models...")
def load_models():
    """Load and cache models across reruns."""
    detector = FaceDetector()
    engine = EmotionEngine()
    preprocessor = FramePreprocessor()
    return detector, engine, preprocessor


# ──────────────────────────────────────────────────────────
# Session State
# ──────────────────────────────────────────────────────────

if "history" not in st.session_state:
    st.session_state.history = []
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True


# ──────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────

# Apply theme CSS
st.markdown(get_theme_css(st.session_state.dark_mode), unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>🧠 Emotion AI Dashboard</h1>
    <p>Real-time facial emotion detection powered by MediaPipe + DeepFace CNN</p>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Controls")

    # Theme toggle
    theme_label = "☀️ Light Mode" if st.session_state.dark_mode else "🌙 Dark Mode"
    if st.button(theme_label, use_container_width=True, key="theme_toggle"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

    current_theme = "🌙 Dark" if st.session_state.dark_mode else "☀️ Light"
    st.caption(f"Current theme: {current_theme}")

    st.markdown("---")
    mode = st.radio(
        "Input Mode",
        ["📷 Upload Image", "🎥 Live WebRTC Stream"],
        index=0,
    )

    st.markdown("---")
    st.markdown("### 🎚️ Detection Settings")

    confidence_threshold = st.slider(
        "Min Face Confidence",
        min_value=0.1, max_value=1.0, value=0.50, step=0.05,
    )

    show_all_scores = st.checkbox("Show all emotion scores", value=False)

    st.markdown("---")
    st.markdown("### 📊 Session Stats")

    total_analyzed = len(st.session_state.history)
    st.metric("Images Analyzed", total_analyzed)

    if st.session_state.history:
        emotions = [h["dominant_emotion"] for h in st.session_state.history]
        most_common = max(set(emotions), key=emotions.count)
        st.metric("Most Frequent Emotion", most_common.capitalize())

    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []
        st.rerun()


# ──────────────────────────────────────────────────────────
# Analysis Function
# ──────────────────────────────────────────────────────────

def analyze_frame(frame_bgr, detector, engine, preprocessor):
    """Run the full detection + emotion pipeline on a BGR frame."""
    # IMPORTANT: Detect faces on the RAW image — preprocessing (CLAHE, resize)
    # distorts features and kills detection accuracy.
    boxes = detector.detect(frame_bgr)

    results = []
    annotated = frame_bgr.copy()

    for i, box in enumerate(boxes):
        x, y, w, h = box
        roi = detector.extract_face_roi(frame_bgr, box)
        prediction = engine.predict(roi)

        if prediction:
            emotion = prediction["dominant_emotion"]
            conf = prediction["confidence"]
            emoji = prediction["emoji"]

            # Draw on annotated frame
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f"{emoji} {emotion.upper()} ({conf:.0%})"
            cv2.putText(
                annotated, label, (x, y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )

            results.append({
                "face_id": i,
                "box": box,
                **prediction,
            })

            # Store in history
            st.session_state.history.append(prediction)

    return annotated, results


# ──────────────────────────────────────────────────────────
# Main Content
# ──────────────────────────────────────────────────────────

detector, engine, preprocessor = load_models()

if mode == "📷 Upload Image":
    uploaded = st.file_uploader(
        "Upload a face image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Supported: JPG, PNG, BMP, WebP",
    )

    if uploaded is not None:
        # Decode image
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if frame is None:
            st.error("❌ Could not decode the image. Please try a different file.")
        else:
            with st.spinner("🔍 Analyzing emotions..."):
                t0 = time.time()
                annotated, results = analyze_frame(frame, detector, engine, preprocessor)
                elapsed = time.time() - t0

            # Display results
            col_img, col_data = st.columns([1.2, 1])

            with col_img:
                st.markdown("### 🖼️ Annotated Result")
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                st.image(annotated_rgb, use_container_width=True)

            with col_data:
                st.markdown("### 📋 Detection Results")

                # Metrics row
                m1, m2, m3 = st.columns(3)
                m1.markdown(f"""
                <div class="metric-card">
                    <h3>Faces Found</h3>
                    <div class="value">{len(results)}</div>
                </div>
                """, unsafe_allow_html=True)
                m2.markdown(f"""
                <div class="metric-card">
                    <h3>Processing</h3>
                    <div class="value">{elapsed*1000:.0f}ms</div>
                </div>
                """, unsafe_allow_html=True)

                top_emotion = results[0]["dominant_emotion"] if results else "N/A"
                top_emoji = results[0]["emoji"] if results else "—"
                m3.markdown(f"""
                <div class="metric-card">
                    <h3>Top Emotion</h3>
                    <div class="value">{top_emoji}</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("---")

                # Per-face results
                for r in results:
                    emotion = r["dominant_emotion"]
                    css_class = f"emotion-{emotion}" if emotion != "confused" else "emotion-neutral"

                    st.markdown(f"""
                    <div class="result-card">
                        <span class="emotion-badge {css_class}">
                            {r['emoji']} {emotion.upper()}
                        </span>
                        &nbsp; Confidence: <strong>{r['confidence']:.1%}</strong>
                        &nbsp;|&nbsp; Face #{r['face_id']}
                    </div>
                    """, unsafe_allow_html=True)

                    if show_all_scores and "all_scores" in r:
                        scores = r["all_scores"]
                        import pandas as pd
                        df = pd.DataFrame({
                            "Emotion": [e.capitalize() for e in scores.keys()],
                            "Score": list(scores.values()),
                        }).sort_values("Score", ascending=False)
                        st.bar_chart(df.set_index("Emotion"), height=200)

            if not results:
                st.warning("⚠️ No faces detected in this image. Try a different photo with a clear, front-facing face.")

elif mode == "🎥 Live WebRTC Stream":
    st.markdown("### 🎥 Live WebRTC Webcam Streaming")
    st.info("Ensure browser permissions are granted for camera access. Click **Start** below.")

    # Webrtc component
    webrtc_streamer(
        key="emotion-webrtc",
        video_processor_factory=EmotionVideoProcessor,
        rtc_configuration=RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        ),
        media_stream_constraints={"video": True, "audio": False},
    )


# ──────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<p style='text-align:center; opacity:0.5; font-size:0.85rem;'>"
    "Emotion AI v2.0 • MediaPipe + DeepFace CNN • Built with Streamlit"
    "</p>",
    unsafe_allow_html=True,
)
