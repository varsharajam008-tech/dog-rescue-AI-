import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from PIL import Image
import datetime
import os
import base64
from io import BytesIO
import random

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dog Rescue AI",
    page_icon="🐕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=DM+Sans:wght@300;400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0f1117;
    color: #e8e8e8;
  }

  h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

  .hero-banner {
    background: linear-gradient(135deg, #1a1f2e 0%, #16213e 50%, #0f3460 100%);
    border: 1px solid #e94560;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
  }
  .hero-banner::before {
    content: "🐾";
    position: absolute;
    right: 2rem;
    top: 50%;
    transform: translateY(-50%);
    font-size: 6rem;
    opacity: 0.08;
  }
  .hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    color: #ffffff;
    margin: 0 0 0.3rem 0;
    letter-spacing: -1px;
  }
  .hero-sub {
    color: #8899aa;
    font-size: 1rem;
    margin: 0;
  }
  .red-accent { color: #e94560; }

  .condition-card {
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin: 0.6rem 0;
    border-left: 5px solid;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    font-size: 1.1rem;
  }
  .cond-healthy  { background: #0a2e1a; border-color: #2ecc71; color: #2ecc71; }
  .cond-injured  { background: #2e0a0a; border-color: #e74c3c; color: #e74c3c; }
  .cond-hungry   { background: #2e220a; border-color: #f39c12; color: #f39c12; }

  .alert-box {
    border-radius: 10px;
    padding: 1rem 1.3rem;
    margin-top: 0.8rem;
    font-weight: 500;
    font-size: 0.95rem;
  }
  .alert-urgent  { background: #3d0000; border: 1px solid #e74c3c; }
  .alert-monitor { background: #2e1a00; border: 1px solid #f39c12; }
  .alert-safe    { background: #002e14; border: 1px solid #2ecc71; }

  .metric-pill {
    display: inline-block;
    background: #1e2336;
    border: 1px solid #2a3050;
    border-radius: 50px;
    padding: 0.3rem 0.9rem;
    font-size: 0.82rem;
    margin: 0.2rem;
    color: #aabbcc;
  }

  .log-row {
    background: #151821;
    border: 1px solid #1e2336;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    font-size: 0.88rem;
  }

  div[data-testid="stFileUploader"] {
    background: #151821;
    border: 2px dashed #2a3050;
    border-radius: 12px;
    padding: 1rem;
  }
  div[data-testid="stFileUploader"]:hover {
    border-color: #e94560;
  }

  .stButton > button {
    background: linear-gradient(135deg, #e94560, #c0392b);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.8rem;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    font-size: 0.95rem;
    transition: all 0.2s ease;
    width: 100%;
  }
  .stButton > button:hover { opacity: 0.85; transform: translateY(-1px); }

  .stNumberInput input, .stTextInput input {
    background: #151821 !important;
    border: 1px solid #2a3050 !important;
    color: #e8e8e8 !important;
    border-radius: 8px !important;
  }

  .stSlider > div > div { background: #e94560 !important; }

  [data-testid="stSidebar"] {
    background: #0d1017;
    border-right: 1px solid #1e2336;
  }
  [data-testid="stSidebar"] .stMarkdown { color: #8899aa; }

  .divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #2a3050, transparent);
    margin: 1.5rem 0;
  }
</style>
""", unsafe_allow_html=True)

# ─── Constants ───────────────────────────────────────────────────────────────
CSV_PATH = "rescue_log.csv"
CONDITIONS = ["Healthy 🟢", "Injured 🔴", "Hungry 🟡"]
CONDITION_COLORS = {"Healthy 🟢": "green", "Injured 🔴": "red", "Hungry 🟡": "orange"}
ALERT_MSGS = {
    "Healthy 🟢": ("🟢 Safe — No immediate action needed. Continue monitoring.", "alert-safe"),
    "Injured 🔴": ("🚨 URGENT — Dog needs immediate rescue! Alert nearest team now.", "alert-urgent"),
    "Hungry 🟡": ("⚠️ Monitor Condition — Provide food & water. Schedule check-up.", "alert-monitor"),
}

# ─── Helpers ─────────────────────────────────────────────────────────────────
def load_log():
    if os.path.exists(CSV_PATH):
        return pd.read_csv(CSV_PATH)
    return pd.DataFrame(columns=["timestamp", "condition", "confidence", "lat", "lon", "notes"])

def save_log(df):
    df.to_csv(CSV_PATH, index=False)

def predict_condition(image: Image.Image):
    """
    Demo prediction — replace this block with your real ML model.
    E.g., load MobileNet weights and run inference.
    """
    img_array = np.array(image.convert("RGB").resize((224, 224))) / 255.0
    brightness = img_array.mean()

    # Simulate rule-based confidence for demo
    scores = np.random.dirichlet(np.ones(3) * 3)
    idx = np.argmax(scores)
    condition = CONDITIONS[idx]
    confidence = float(scores[idx])
    return condition, round(confidence * 100, 1)

def img_to_b64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def build_map(df, center_lat=20.5937, center_lon=78.9629, zoom=4):
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        tiles="CartoDB dark_matter"
    )
    for _, row in df.iterrows():
        color = CONDITION_COLORS.get(row["condition"], "blue")
        label = row["condition"].split(" ")[0]
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=10,
            color=color,
            fill=True,
            fill_opacity=0.8,
            popup=folium.Popup(
                f"<b>{row['condition']}</b><br>"
                f"Confidence: {row['confidence']}%<br>"
                f"Time: {row['timestamp']}<br>"
                f"Notes: {row.get('notes','—')}",
                max_width=200
            ),
            tooltip=f"{label} dog detected"
        ).add_to(m)
    return m

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🐾 Dog Rescue AI")
    st.markdown("---")
    st.markdown("**How to use:**")
    st.markdown("1. Upload a dog photo\n2. AI detects condition\n3. Enter location\n4. Submit rescue report")
    st.markdown("---")
    df_log = load_log()
    total = len(df_log)
    injured = len(df_log[df_log["condition"] == "Injured 🔴"]) if total > 0 else 0
    healthy = len(df_log[df_log["condition"] == "Healthy 🟢"]) if total > 0 else 0
    st.markdown(f"📊 **Reports:** {total}")
    st.markdown(f"🔴 **Urgent:** {injured}")
    st.markdown(f"🟢 **Safe:** {healthy}")
    st.markdown("---")
    page = st.radio("Navigate", ["🏠 Report & Map", "🗂️ Rescue Log"])

# ─── Hero Banner ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <p class="hero-title">Dog Rescue <span class="red-accent">AI</span></p>
  <p class="hero-sub">Upload · Detect · Locate · Rescue — Powered by Machine Learning & Interactive Maps</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1 — Report & Map
# ═══════════════════════════════════════════════════════════════════════════
if "🏠" in page:

    col_left, col_right = st.columns([1, 1.3], gap="large")

    # ── LEFT: Upload + Prediction ──────────────────────────────────────────
    with col_left:
        st.markdown("#### 📸 Upload Dog Image")
        uploaded = st.file_uploader("Drag & drop or browse", type=["jpg", "jpeg", "png"])

        condition, confidence = None, None
        if uploaded:
            img = Image.open(uploaded)
            st.image(img, use_container_width=True, caption="Uploaded image")

            with st.spinner("Running AI analysis..."):
                condition, confidence = predict_condition(img)

            # Condition card
            cond_key = condition.split(" ")[0].lower()
            card_class = f"cond-{cond_key}"
            st.markdown(f"""
            <div class="condition-card {card_class}">
              Detected Condition: {condition}
            </div>
            """, unsafe_allow_html=True)

            # Confidence bar
            st.markdown(f"<span class='metric-pill'>Confidence: {confidence}%</span>", unsafe_allow_html=True)
            st.progress(int(confidence))

            # Alert message
            alert_text, alert_class = ALERT_MSGS[condition]
            st.markdown(f"""
            <div class="alert-box {alert_class}">{alert_text}</div>
            """, unsafe_allow_html=True)

    # ── RIGHT: Location + Map ──────────────────────────────────────────────
    with col_right:
        st.markdown("#### 📍 Enter Location")
        c1, c2 = st.columns(2)
        with c1:
            lat = st.number_input("Latitude", value=17.3850, format="%.4f", step=0.0001)
        with c2:
            lon = st.number_input("Longitude", value=78.4867, format="%.4f", step=0.0001)

        notes = st.text_input("📝 Notes (optional)", placeholder="e.g. Near main gate, highway crossing...")

        if st.button("🚨 Submit Rescue Report", disabled=(condition is None)):
            df_log = load_log()
            new_row = {
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                "condition": condition,
                "confidence": confidence,
                "lat": lat,
                "lon": lon,
                "notes": notes
            }
            df_log = pd.concat([df_log, pd.DataFrame([new_row])], ignore_index=True)
            save_log(df_log)
            st.success(f"✅ Report saved! Condition: **{condition}** at ({lat:.4f}, {lon:.4f})")
            st.rerun()

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown("#### 🗺️ Live Rescue Map")

        df_log = load_log()
        # Add current point preview even before submitting
        preview_df = df_log.copy()
        if condition:
            preview_df = pd.concat([preview_df, pd.DataFrame([{
                "condition": condition, "confidence": confidence,
                "lat": lat, "lon": lon, "notes": "(preview)", "timestamp": "now"
            }])], ignore_index=True)

        if len(preview_df) > 0:
            m = build_map(preview_df, center_lat=lat, center_lon=lon, zoom=10)
        else:
            m = build_map(preview_df)

        st_folium(m, width=None, height=370)

        # Legend
        st.markdown("""
        <div style="display:flex; gap:1rem; margin-top:0.5rem; font-size:0.82rem; color:#8899aa;">
          <span>🔴 Injured</span><span>🟡 Hungry</span><span>🟢 Healthy</span>
        </div>
        """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2 — Rescue Log
# ═══════════════════════════════════════════════════════════════════════════
else:
    st.markdown("#### 🗂️ All Rescue Reports")
    df_log = load_log()

    if df_log.empty:
        st.info("No reports yet. Go to '🏠 Report & Map' to submit your first rescue report.")
    else:
        # Filter
        filter_col, _ = st.columns([1, 2])
        with filter_col:
            cond_filter = st.selectbox("Filter by condition", ["All"] + CONDITIONS)

        df_show = df_log if cond_filter == "All" else df_log[df_log["condition"] == cond_filter]
        df_show = df_show.sort_values("timestamp", ascending=False).reset_index(drop=True)

        st.markdown(f"**{len(df_show)} reports found**")
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        for _, row in df_show.iterrows():
            color = CONDITION_COLORS.get(row["condition"], "gray")
            st.markdown(f"""
            <div class="log-row">
              <span style="width:12px;height:12px;border-radius:50%;background:{color};display:inline-block;flex-shrink:0;"></span>
              <span style="font-weight:600;min-width:120px;">{row['condition']}</span>
              <span style="color:#8899aa;">📅 {row['timestamp']}</span>
              <span style="color:#8899aa;">📍 {row['lat']:.4f}, {row['lon']:.4f}</span>
              <span style="color:#8899aa;">🎯 {row['confidence']}%</span>
              <span style="color:#8899aa;">{row.get('notes','') or '—'}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # Full map of all reports
        st.markdown("#### 🗺️ All Rescue Locations")
        m_all = build_map(df_log)
        st_folium(m_all, width=None, height=420)

        # Download button
        csv_bytes = df_log.to_csv(index=False).encode()
        st.download_button("⬇️ Download CSV", csv_bytes, "rescue_log.csv", "text/csv")
