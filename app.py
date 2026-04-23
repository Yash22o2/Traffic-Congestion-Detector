import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile
import os
import time

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Traffic Congestion Detector",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

:root {
    --red:    #FF3B30;
    --yellow: #FFD60A;
    --green:  #34C759;
    --bg:     #0A0A0A;
    --panel:  #141414;
    --border: #2A2A2A;
    --text:   #F0F0F0;
    --muted:  #888;
}

html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif;
}

/* Header */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.hero h1 {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    letter-spacing: -1px;
    margin: 0;
    color: var(--text);
}
.hero p {
    color: var(--muted);
    font-size: 1rem;
    margin-top: 0.4rem;
}
.tag {
    display: inline-block;
    background: var(--border);
    color: var(--muted);
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    padding: 2px 10px;
    border-radius: 20px;
    margin: 0 4px;
}

/* Upload area */
.upload-box {
    border: 2px dashed var(--border);
    border-radius: 12px;
    padding: 2rem;
    text-align: center;
    background: var(--panel);
    transition: border-color 0.2s;
}

/* Traffic level badge */
.badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 1.1rem;
    font-weight: 700;
    padding: 0.5rem 1.4rem;
    border-radius: 8px;
    letter-spacing: 1px;
}
.badge-low    { background: rgba(52,199,89,0.15);  color: #34C759; border: 1px solid #34C759; }
.badge-medium { background: rgba(255,214,10,0.15); color: #FFD60A; border: 1px solid #FFD60A; }
.badge-high   { background: rgba(255,59,48,0.15);  color: #FF3B30; border: 1px solid #FF3B30; }

/* Metric card */
.metric-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-card .val {
    font-family: 'Space Mono', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--text);
}
.metric-card .lbl {
    font-size: 0.75rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 2px;
}

/* Vehicle pill */
.pill {
    display: inline-block;
    background: var(--border);
    color: var(--text);
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    padding: 4px 12px;
    border-radius: 20px;
    margin: 3px;
}

/* Streamlit overrides */
div[data-testid="stFileUploader"] {
    background: var(--panel) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}
div[data-testid="stFileUploader"] label { color: var(--muted) !important; }
.stButton > button {
    background: var(--text) !important;
    color: var(--bg) !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 2rem !important;
    font-size: 0.9rem !important;
    letter-spacing: 1px !important;
    width: 100%;
}
.stButton > button:hover { opacity: 0.85 !important; }
div[data-testid="stImage"] img { border-radius: 10px; }
footer { display: none !important; }
#MainMenu { display: none !important; }
header  { display: none !important; }
</style>
""", unsafe_allow_html=True)


# ── Model loader ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    return YOLO("best_v2_yolov8m.pt")


# ── PCU classifier ────────────────────────────────────────────
PCU_WEIGHTS = {
    'car': 1.0,
    'truck': 2.5,
    'bus': 2.0,
    'motor-bike': 0.5,
    'auto-rickshaw': 0.8
}

def classify_traffic(results):
    pcu = 0
    counts = {}
    for result in results:
        for box in result.boxes:
            cls  = result.names[int(box.cls[0])]
            counts[cls] = counts.get(cls, 0) + 1
            pcu += PCU_WEIGHTS.get(cls, 1.0)
    if pcu < 10:
        level, css = "LOW",    "badge-low"
    elif pcu <= 25:
        level, css = "MEDIUM", "badge-medium"
    else:
        level, css = "HIGH",   "badge-high"
    return round(pcu, 2), level, css, counts


# ── Header ────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🚦 Traffic Congestion Detector</h1>
  <p>Upload an image or video — get instant detection & congestion analysis</p>
  <span class="tag">YOLOv8m</span>
  <span class="tag">5 classes</span>
  <span class="tag">PCU scoring</span>
</div>
""", unsafe_allow_html=True)


# ── Sidebar: confidence ───────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    conf = st.slider("Confidence threshold", 0.10, 0.90, 0.25, 0.05)
    st.markdown("---")
    st.markdown("""
**PCU Weights**
| Vehicle | Weight |
|---------|--------|
| Car | 1.0 |
| Truck | 2.5 |
| Bus | 2.0 |
| Motor-bike | 0.5 |
| Auto-rickshaw | 0.8 |

**Traffic Levels**
- 🟢 LOW → PCU < 10
- 🟡 MEDIUM → 10–25
- 🔴 HIGH → PCU > 25
""")


# ── Load model ────────────────────────────────────────────────
with st.spinner("Loading model..."):
    model = load_model()

tab1, tab2 = st.tabs(["🖼️  Image", "🎥  Video"])

# ═══════════════════════════════════════════════
# TAB 1 — IMAGE
# ═══════════════════════════════════════════════
with tab1:
    uploaded = st.file_uploader(
        "Drop a traffic image here",
        type=["jpg", "jpeg", "png", "webp"],
        key="img_upload"
    )

    if uploaded:
        col_orig, col_pred = st.columns(2, gap="medium")

        with col_orig:
            st.markdown("**Original**")
            image = Image.open(uploaded).convert("RGB")
            st.image(image, use_container_width=True)

        with col_pred:
            st.markdown("**Detected**")
            with st.spinner("Running detection..."):
                img_arr = np.array(image)
                results  = model.predict(img_arr, conf=conf, verbose=False)

                # Draw boxes
                annotated = results[0].plot()
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                st.image(annotated_rgb, use_container_width=True)

        # ── Results ──────────────────────────────────
        pcu, level, css, counts = classify_traffic(results)
        total = sum(counts.values())

        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3, gap="medium")

        with m1:
            st.markdown(f"""
            <div class="metric-card">
              <div class="val">{total}</div>
              <div class="lbl">Vehicles Detected</div>
            </div>""", unsafe_allow_html=True)

        with m2:
            st.markdown(f"""
            <div class="metric-card">
              <div class="val">{pcu}</div>
              <div class="lbl">PCU Score</div>
            </div>""", unsafe_allow_html=True)

        with m3:
            st.markdown(f"""
            <div class="metric-card">
              <div class="val"><span class="badge {css}">{level}</span></div>
              <div class="lbl">Traffic Level</div>
            </div>""", unsafe_allow_html=True)

        if counts:
            st.markdown("<br>**Vehicle breakdown:**", unsafe_allow_html=True)
            pills = "".join(
                f'<span class="pill">{v} × {k}</span>'
                for k, v in sorted(counts.items(), key=lambda x: -x[1])
            )
            st.markdown(pills, unsafe_allow_html=True)

        # ── Download annotated image ──────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        result_pil = Image.fromarray(annotated_rgb)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            result_pil.save(tmp.name, quality=95)
            with open(tmp.name, "rb") as f:
                st.download_button(
                    "⬇  Download annotated image",
                    data=f,
                    file_name=f"traffic_detected_{uploaded.name}",
                    mime="image/jpeg"
                )


# ═══════════════════════════════════════════════
# TAB 2 — VIDEO
# ═══════════════════════════════════════════════
with tab2:
    vid_file = st.file_uploader(
        "Drop a traffic video here",
        type=["mp4", "avi", "mov", "mkv"],
        key="vid_upload"
    )

    if vid_file:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_vid:
            tmp_vid.write(vid_file.read())
            tmp_vid_path = tmp_vid.name

        st.video(tmp_vid_path)

        if st.button("▶  Run Detection on Video", key="run_vid"):
            cap = cv2.VideoCapture(tmp_vid_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps          = cap.get(cv2.CAP_PROP_FPS) or 25
            w            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            out_path = tmp_vid_path.replace(".mp4", "_detected.mp4")
            fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
            writer   = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

            progress  = st.progress(0, text="Processing video...")
            frame_placeholder = st.empty()

            all_pcu    = []
            frame_num  = 0
            skip       = max(1, int(fps // 5))   # process 5 frames/sec max

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_num % skip == 0:
                    results   = model.predict(frame, conf=conf, verbose=False)
                    annotated = results[0].plot()
                    pcu, level, _, counts = classify_traffic(results)
                    all_pcu.append(pcu)

                    # overlay PCU on frame
                    color = (52,199,89) if level=="LOW" else ((255,214,10) if level=="MEDIUM" else (255,59,48))
                    cv2.putText(annotated, f"PCU:{pcu}  {level}", (15, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
                    writer.write(annotated)

                    if frame_num % (skip * 10) == 0:
                        frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        frame_placeholder.image(frame_rgb, use_container_width=True)
                else:
                    writer.write(frame)

                frame_num += 1
                pct = min(int(frame_num / max(total_frames, 1) * 100), 100)
                progress.progress(pct, text=f"Processing… frame {frame_num}/{total_frames}")

            cap.release()
            writer.release()
            progress.empty()
            frame_placeholder.empty()

            # ── Video summary ─────────────────────────
            avg_pcu = round(sum(all_pcu) / max(len(all_pcu), 1), 2)
            max_pcu = round(max(all_pcu, default=0), 2)

            if avg_pcu < 10:   avg_level, avg_css = "LOW",    "badge-low"
            elif avg_pcu <= 25: avg_level, avg_css = "MEDIUM", "badge-medium"
            else:               avg_level, avg_css = "HIGH",   "badge-high"

            st.success("✅ Video processing complete!")

            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                st.markdown(f'<div class="metric-card"><div class="val">{avg_pcu}</div><div class="lbl">Avg PCU Score</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card"><div class="val">{max_pcu}</div><div class="lbl">Peak PCU Score</div></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-card"><div class="val"><span class="badge {avg_css}">{avg_level}</span></div><div class="lbl">Avg Traffic Level</div></div>', unsafe_allow_html=True)

            with open(out_path, "rb") as f:
                st.download_button(
                    "⬇  Download annotated video",
                    data=f,
                    file_name=f"traffic_detected_{vid_file.name}",
                    mime="video/mp4"
                )

        os.unlink(tmp_vid_path)