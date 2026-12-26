import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf

BASE = Path(__file__).parent
FILES = ["vehicle_insurance_model.keras", "preprocessor.joblib", "app_config.json"]

st.set_page_config(
    page_title="APEX 3D · Vehicle Insurance Claim Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Syne:wght@700;800&display=swap');

:root {
  --bg-0: #050811;
  --bg-1: #0c1326;
  --surface: rgba(15, 23, 46, 0.72);
  --surface-strong: rgba(20, 31, 61, 0.92);
  --line: rgba(125, 211, 252, 0.22);
  --cyan: #38bdf8;
  --violet: #a855f7;
  --text: #f1f5f9;
  --muted: #94a3b8;
  --scroll-y: 0px;
}

html, body, .stApp {
  background:
    radial-gradient(900px 500px at 12% -5%, rgba(56, 189, 248, 0.16), transparent 60%),
    radial-gradient(850px 520px at 92% 8%, rgba(168, 85, 247, 0.18), transparent 62%),
    linear-gradient(180deg, var(--bg-0) 0%, var(--bg-1) 55%, var(--bg-0) 100%) !important;
  color: var(--text);
  font-family: 'Space Grotesk', sans-serif;
  scroll-behavior: smooth;
}

h1, h2, h3, .brand-font {
  font-family: 'Syne', sans-serif;
  letter-spacing: -0.02em;
}

/* 3D Stage & Parallax Hero */
.stage-3d {
  perspective: 1400px;
  margin-bottom: 1.35rem;
}
.hero-3d {
  position: relative;
  overflow: hidden;
  min-height: 236px;
  border-radius: 28px;
  border: 1px solid rgba(125, 211, 252, 0.28);
  background:
    radial-gradient(circle at 78% 18%, rgba(168, 85, 247, 0.42), transparent 46%),
    radial-gradient(circle at 22% 28%, rgba(56, 189, 248, 0.35), transparent 50%),
    linear-gradient(135deg, #070b18 0%, #101d3f 55%, #1d123b 100%);
  box-shadow:
    0 30px 70px rgba(0, 0, 0, 0.6),
    inset 0 1px 0 rgba(255, 255, 255, 0.24);
  transform-style: preserve-3d;
  transform:
    rotateX(var(--tilt-x, 0deg))
    rotateY(var(--tilt-y, 0deg))
    translateY(calc(var(--scroll-y) * -0.06));
  transition: transform 0.16s ease-out, box-shadow 0.3s ease;
}
.hero-3d:hover {
  box-shadow:
    0 36px 85px rgba(56, 189, 248, 0.22),
    inset 0 1px 0 rgba(255, 255, 255, 0.35);
}

.aurora-orb {
  position: absolute;
  border-radius: 50%;
  filter: blur(42px);
  pointer-events: none;
  animation: floatOrb 9s ease-in-out infinite alternate;
}
.orb-a { width: 240px; height: 240px; right: 6%; top: -50px; background: rgba(168, 85, 247, 0.35); }
.orb-b { width: 220px; height: 220px; left: 32%; top: -70px; background: rgba(56, 189, 248, 0.28); animation-delay: -3s; }

.stars-layer {
  position: absolute; inset: 0;
  background-image:
    radial-gradient(2px 2px at 12% 20%, #fff, transparent),
    radial-gradient(1.5px 1.5px at 34% 14%, #bae6fd, transparent),
    radial-gradient(2px 2px at 58% 26%, #e9d5ff, transparent),
    radial-gradient(1.5px 1.5px at 81% 16%, #fff, transparent),
    radial-gradient(1.5px 1.5px at 93% 38%, #7dd3fc, transparent);
  animation: twinkle 3.6s ease-in-out infinite alternate;
}

.skyline-back {
  position: absolute; left: 0; right: 0; bottom: 66px; height: 92px; opacity: 0.22;
  background: repeating-linear-gradient(90deg, #38bdf8 0 26px, transparent 26px 46px, #a855f7 46px 76px, transparent 76px 104px);
  clip-path: polygon(0 100%, 0 55%, 9% 55%, 9% 22%, 18% 22%, 18% 60%, 30% 60%, 30% 12%, 41% 12%, 41% 48%, 54% 48%, 54% 28%, 66% 28%, 66% 64%, 79% 64%, 79% 18%, 90% 18%, 90% 52%, 100% 52%, 100% 100%);
  animation: cityScroll 28s linear infinite;
}

.hero-copy {
  position: relative; z-index: 4; padding: 30px 36px 84px;
}
.pill-3d {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 6px 14px; border-radius: 999px;
  font-size: 0.76rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
  color: #e0f2fe; background: rgba(56, 189, 248, 0.16);
  border: 1px solid rgba(125, 211, 252, 0.4); backdrop-filter: blur(10px);
}
.hero-title {
  margin: 12px 0 6px; font-size: clamp(2rem, 3.8vw, 3.1rem); line-height: 1.05;
  font-weight: 800;
  background: linear-gradient(90deg, #ffffff 0%, #bae6fd 52%, #e9d5ff 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { color: #cbd5e1; font-size: 1.02rem; max-width: 620px; }

.highway-3d {
  position: absolute; left: -8%; right: -8%; bottom: 0; height: 68px;
  background: linear-gradient(180deg, #111827 0%, #060913 100%);
  border-top: 2px solid rgba(56, 189, 248, 0.35);
}
.dashes {
  position: absolute; left: 0; right: 0; top: 31px; height: 4px;
  background: repeating-linear-gradient(90deg, #facc15 0 46px, transparent 46px 96px);
  animation: roadMove 0.48s linear infinite;
}
.vehicle-3d {
  position: absolute; bottom: 18px; z-index: 5; font-size: 2.9rem;
  animation: vehicleRun 9s linear infinite;
  filter: drop-shadow(0 12px 16px rgba(0, 0, 0, 0.75));
}
.vehicle-3d span { display: inline-block; transform: scaleX(-1); animation: chassisBounce 0.38s ease-in-out infinite; }
.beam {
  position: absolute; left: 54px; bottom: 10px; width: 150px; height: 34px;
  background: linear-gradient(90deg, rgba(125, 211, 252, 0.55), rgba(254, 240, 138, 0.25), transparent);
  clip-path: polygon(0 45%, 100% 0, 100% 100%, 0 60%);
  pointer-events: none;
}

/* Glass 3D Form & Cards */
[data-testid="stForm"] {
  border-radius: 24px;
  border: 1px solid var(--line);
  background: var(--surface);
  backdrop-filter: blur(16px);
  padding: 22px 24px;
  box-shadow: 0 24px 50px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.08);
  transition: transform 0.25s ease, border-color 0.25s ease;
}
[data-testid="stForm"]:hover {
  border-color: rgba(56, 189, 248, 0.42);
}

[data-testid="stFormSubmitButton"] button, .stDownloadButton button {
  border: 0; border-radius: 14px; color: #fff; font-weight: 700;
  padding: 0.78rem 1.3rem;
  background: linear-gradient(100deg, #0284c7, #7c3aed, #ec4899, #0284c7);
  background-size: 260% 100%;
  box-shadow: 0 6px 0 #1e1b4b, 0 14px 28px rgba(124, 58, 237, 0.35);
  transition: background-position 0.45s, transform 0.1s, box-shadow 0.1s;
}
[data-testid="stFormSubmitButton"] button:hover, .stDownloadButton button:hover {
  background-position: 100% 0;
  transform: translateY(-2px);
  box-shadow: 0 8px 0 #1e1b4b, 0 20px 34px rgba(56, 189, 248, 0.35);
  color: #fff;
}
[data-testid="stFormSubmitButton"] button:active, .stDownloadButton button:active {
  transform: translateY(4px);
  box-shadow: 0 2px 0 #1e1b4b;
}

[data-testid="stMetric"] {
  border-radius: 18px;
  border: 1px solid var(--line);
  background: var(--surface-strong);
  padding: 16px 20px;
  box-shadow: 0 14px 30px rgba(0, 0, 0, 0.32);
  transition: transform 0.22s ease, border-color 0.22s ease;
}
[data-testid="stMetric"]:hover {
  transform: translateY(-4px);
  border-color: var(--cyan);
}

/* Full-size, balanced 3D Result Card */
.gauge-card {
  width: 100%;
  min-height: 410px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  border-radius: 26px;
  border: 2px solid var(--c);
  padding: 32px 24px;
  box-sizing: border-box;
  background:
    radial-gradient(circle at 50% 0%, color-mix(in srgb, var(--c) 24%, transparent), transparent 68%),
    var(--surface-strong);
  box-shadow: 0 26px 60px rgba(0, 0, 0, 0.5), 0 0 38px color-mix(in srgb, var(--c) 30%, transparent);
  transform: perspective(1000px) rotateY(var(--card-ry, 0deg));
  transition: transform 0.2s ease-out;
}
.gauge-stage {
  position: relative;
  width: 212px;
  height: 212px;
  margin: 0 auto 20px;
  display: grid;
  place-items: center;
  flex-shrink: 0;
}
.gauge-ring {
  position: absolute;
  inset: 0;
  border-radius: 50%;
  background: conic-gradient(var(--c) calc(var(--pct) * 1%), rgba(148, 163, 184, 0.16) 0);
  -webkit-mask: radial-gradient(circle, transparent 66%, #000 67.5%);
  mask: radial-gradient(circle, transparent 66%, #000 67.5%);
  filter: drop-shadow(0 0 14px color-mix(in srgb, var(--c) 55%, transparent));
}
.gauge-num {
  position: relative;
  z-index: 2;
  display: inline-flex;
  align-items: baseline;
  justify-content: center;
  gap: 3px;
  font: 800 3.2rem/1 'Syne', sans-serif;
  color: #ffffff;
  white-space: nowrap;
}
.gauge-num span {
  font-size: 1.45rem;
  opacity: 0.85;
}
.gauge-badge {
  display: inline-block;
  padding: 5px 14px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #ffffff;
  background: color-mix(in srgb, var(--c) 26%, rgba(15, 23, 46, 0.8));
  border: 1px solid color-mix(in srgb, var(--c) 65%, transparent);
  margin-bottom: 10px;
}
.gauge-verdict {
  font: 800 1.85rem/1.15 'Syne', sans-serif;
  color: var(--c);
  max-width: 100%;
  animation: popStamp 0.45s ease-out both;
}
.gauge-meta {
  color: var(--muted);
  font-size: 0.94rem;
  margin-top: 10px;
  line-height: 1.4;
}
.gauge-idle {
  width: 100%;
  min-height: 410px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  border-radius: 26px;
  border: 2px dashed rgba(125, 211, 252, 0.35);
  padding: 48px 24px;
  color: var(--muted);
  background: rgba(15, 23, 46, 0.42);
  box-sizing: border-box;
}

/* Scroll reveal */
.fx-reveal {
  opacity: 0;
  transform: translateY(24px) scale(0.98);
  transition: opacity 0.6s ease, transform 0.6s cubic-bezier(.2,.85,.25,1);
}
.fx-reveal.is-visible { opacity: 1; transform: translateY(0) scale(1); }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 10px; border-bottom: 1px solid var(--line); padding-bottom: 6px; }
.stTabs [data-baseweb="tab"] {
  border-radius: 14px; padding: 10px 20px; font-weight: 600;
  background: rgba(15, 23, 46, 0.5); border: 1px solid transparent;
  transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, rgba(56,189,248,0.22), rgba(168,85,247,0.25)) !important;
  border-color: rgba(125, 211, 252, 0.45) !important;
  transform: translateY(-2px);
}

@keyframes popStamp { from { opacity: 0; transform: scale(1.14); } to { opacity: 1; transform: scale(1); } }
@keyframes roadMove { to { transform: translateX(-96px); } }
@keyframes vehicleRun { from { left: -95px; } to { left: 106%; } }
@keyframes chassisBounce { 50% { translate: 0 -3px; } }
@keyframes cityScroll { from { background-position: 0 0; } to { background-position: -320px 0; } }
@keyframes floatOrb { from { transform: translate(0, 0); } to { transform: translate(-24px, 18px); } }
@keyframes twinkle { from { opacity: 0.45; } to { opacity: 1; } }

@media (prefers-reduced-motion: reduce) {
  .dashes, .vehicle-3d, .vehicle-3d span, .skyline-back, .aurora-orb, .stars-layer, .gauge-verdict {
    animation: none !important;
  }
}
</style>"""

HERO = (
    '<div class="stage-3d"><div class="hero-3d" id="hero3d">'
    '<div class="aurora-orb orb-a"></div><div class="aurora-orb orb-b"></div>'
    '<div class="stars-layer"></div><div class="skyline-back"></div>'
    '<div class="hero-copy">'
    '<div class="pill-3d">⚡ APEX 3D · NEURAL TELEMETRY</div>'
    '<div class="hero-title">Vehicle Insurance Claim Predictor</div>'
    '<div class="hero-sub">Interactive 3D vehicle insurance claim risk scoring with scroll parallax, motion telemetry, and tactile audio feedback.</div>'
    '</div>'
    '<div class="highway-3d"><div class="dashes"></div></div>'
    '<div class="vehicle-3d"><div class="beam"></div><span>🚗</span></div>'
    '</div></div>'
)

LABELS = {
    "AGE": "Age group",
    "GENDER": "Gender",
    "RACE": "Race",
    "DRIVING_EXPERIENCE": "Driving experience",
    "EDUCATION": "Education",
    "INCOME": "Income group",
    "CREDIT_SCORE": "Credit score (0 to 1)",
    "VEHICLE_OWNERSHIP": "Owns the vehicle",
    "VEHICLE_YEAR": "Vehicle registration year",
    "MARRIED": "Married",
    "CHILDREN": "Has children",
    "POSTAL_CODE": "Postal code",
    "ANNUAL_MILEAGE": "Annual mileage",
    "VEHICLE_TYPE": "Vehicle type",
    "SPEEDING_VIOLATIONS": "Speeding violations",
    "DUIS": "DUI offences",
    "PAST_ACCIDENTS": "Past accidents",
}
GROUPS = {
    "Driver": ["AGE", "GENDER", "RACE", "DRIVING_EXPERIENCE", "EDUCATION"],
    "Household and finances": ["INCOME", "CREDIT_SCORE", "MARRIED", "CHILDREN", "POSTAL_CODE"],
    "Vehicle and record": [
        "VEHICLE_OWNERSHIP", "VEHICLE_YEAR", "VEHICLE_TYPE", "ANNUAL_MILEAGE",
        "SPEEDING_VIOLATIONS", "DUIS", "PAST_ACCIDENTS",
    ],
}
BINARY = {"VEHICLE_OWNERSHIP", "MARRIED", "CHILDREN"}
COUNTS = {"SPEEDING_VIOLATIONS", "DUIS", "PAST_ACCIDENTS"}
ORDER = {
    "EDUCATION": ["none", "high school", "university"],
    "INCOME": ["poverty", "working class", "middle class", "upper class"],
    "VEHICLE_YEAR": ["before 2015", "after 2015"],
}


def mount_3d_engine(sound_enabled: bool, volume: float, verdict: str | None = None):
    sound_js = "true" if sound_enabled else "false"
    verdict_js = f'"{verdict}"' if verdict else "null"
    components.html(
        f"""
        <script>
        (function() {{
          const doc = window.parent.document;
          const win = window.parent;
          const soundOn = {sound_js};
          const vol = {volume};
          const verdict = {verdict_js};

          win.__apexAudio = win.__apexAudio || new (win.AudioContext || win.webkitAudioContext)();
          const ctx = win.__apexAudio;

          function tap(freq = 560, dur = 0.045, type = 'triangle', amp = 0.08) {{
            if (!soundOn) return;
            try {{
              if (ctx.state === 'suspended') ctx.resume();
              const osc = ctx.createOscillator();
              const g = ctx.createGain();
              osc.type = type;
              osc.frequency.setValueAtTime(freq, ctx.currentTime);
              osc.frequency.exponentialRampToValueAtTime(freq * 0.42, ctx.currentTime + dur);
              g.gain.setValueAtTime(amp * vol, ctx.currentTime);
              g.gain.exponentialRampToValueAtTime(0.0008, ctx.currentTime + dur);
              osc.connect(g); g.connect(ctx.destination);
              osc.start(); osc.stop(ctx.currentTime + dur);
            }} catch (_) {{}}
          }}

          if (!doc.body.dataset.apexBound) {{
            doc.body.dataset.apexBound = "1";
            doc.addEventListener("pointerdown", (e) => {{
              const target = e.target.closest("button, [role='tab'], [role='radio'], [data-baseweb='select']");
              if (!target) return;
              if (target.getAttribute("role") === "tab") tap(720, 0.05, "sine", 0.09);
              else if (target.innerText && target.innerText.includes("Predict")) tap(420, 0.08, "triangle", 0.12);
              else tap(560, 0.04, "triangle", 0.07);
            }}, true);

            win.addEventListener("scroll", () => {{
              const y = win.scrollY || doc.documentElement.scrollTop || 0;
              doc.documentElement.style.setProperty("--scroll-y", y + "px");
            }}, {{ passive: true }});

            doc.addEventListener("mousemove", (e) => {{
              const hero = doc.getElementById("hero3d");
              if (hero) {{
                const r = hero.getBoundingClientRect();
                const nx = (e.clientX - r.left) / r.width - 0.5;
                const ny = (e.clientY - r.top) / r.height - 0.5;
                hero.style.setProperty("--tilt-y", (nx * 6).toFixed(2) + "deg");
                hero.style.setProperty("--tilt-x", (-ny * 5).toFixed(2) + "deg");
              }}
              const card = doc.querySelector(".gauge-card");
              if (card) {{
                const r = card.getBoundingClientRect();
                const nx = Math.max(-1, Math.min(1, (e.clientX - (r.left + r.width / 2)) / (r.width || 1)));
                card.style.setProperty("--card-ry", (nx * 5).toFixed(2) + "deg");
              }}
            }});
          }}

          const io = new IntersectionObserver((entries) => {{
            entries.forEach(en => {{ if (en.isIntersecting) en.target.classList.add("is-visible"); }});
          }}, {{ threshold: 0.08 }});
          doc.querySelectorAll("[data-testid='stForm'], [data-testid='stMetric'], .gauge-card, .gauge-idle").forEach(el => {{
            el.classList.add("fx-reveal");
            io.observe(el);
          }});

          if (verdict === "claimed") {{
            setTimeout(() => tap(310, 0.20, "sawtooth", 0.09), 90);
            setTimeout(() => tap(210, 0.34, "sawtooth", 0.10), 260);
          }} else if (verdict === "not_claimed") {{
            setTimeout(() => tap(523.25, 0.16, "sine", 0.11), 90);
            setTimeout(() => tap(659.25, 0.20, "sine", 0.11), 210);
            setTimeout(() => tap(783.99, 0.30, "sine", 0.12), 340);
          }}
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(BASE / FILES[0])
    preprocessor = joblib.load(BASE / FILES[1])
    config = json.loads((BASE / FILES[2]).read_text())
    return model, preprocessor, config


def category_options(preprocessor):
    _, encoder, columns = preprocessor.transformers_[1]
    options = {}
    for column, values in zip(columns, encoder.categories_):
        order = ORDER.get(column, [])
        options[column] = sorted(
            values,
            key=lambda v: (
                order.index(v) if v in order else len(order),
                int(re.findall(r"\d+", v)[0]) if re.findall(r"\d+", v) else 0,
                v,
            ),
        )
    return options


def predict(frame, model, preprocessor, config, options):
    full = pd.DataFrame(index=frame.index)
    for column in preprocessor.feature_names_in_:
        if column in frame:
            full[column] = frame[column]
        else:
            full[column] = options[column][0] if column in options else 0
    full = full.fillna(config["medians"])
    matrix = preprocessor.transform(full).astype("float32")[:, config["positions"]]
    if np.isnan(matrix).any():
        raise ValueError("Some required values are empty.")
    return model.predict(matrix, verbose=0).ravel()


def input_widget(column, options, config):
    label = LABELS.get(column, column)
    if column in options:
        return st.selectbox(label, options[column], format_func=lambda v: v[:1].upper() + v[1:])
    if column in BINARY:
        return float(st.radio(label, ["No", "Yes"], horizontal=True) == "Yes")
    if column == "CREDIT_SCORE":
        return st.slider(label, 0.0, 1.0, float(round(config["medians"][column], 2)), 0.01)
    if column in COUNTS:
        return st.number_input(label, min_value=0, max_value=50, value=0, step=1)
    default = int(config["medians"].get(column, 0))
    return st.number_input(label, min_value=0, value=default, step=500)


def result_card(score, threshold, run):
    claimed = score >= threshold
    colour = "#fb7185" if claimed else "#34d399"
    status_badge = "PREDICTION: CLAIMED" if claimed else "PREDICTION: NOT CLAIMED"
    verdict = "🚨 Insurance claimed" if claimed else "✅ Insurance not claimed"
    percent = max(0, min(100, round(score * 100)))
    pct_css = max(0.0, min(100.0, score * 100.0))
    return (
        f'<div class="gauge-card run{run % 2}" style="--c:{colour};--pct:{pct_css:.1f}">'
        f'  <div class="gauge-stage">'
        f'    <div class="gauge-ring"></div>'
        f'    <div class="gauge-num">{percent}<span>%</span></div>'
        f'  </div>'
        f'  <div class="gauge-badge">{status_badge}</div>'
        f'  <div class="gauge-verdict">{verdict}</div>'
        f'  <div class="gauge-meta">Risk score {percent}% · Cut-off {threshold * 100:.0f}%</div>'
        f'</div>'
    )


st.markdown(CSS, unsafe_allow_html=True)

missing = [name for name in FILES if not (BASE / name).exists()]
if missing:
    st.error(
        f"Missing files: {', '.join(missing)}. Run export_artifacts.py in your notebook, "
        "then copy the saved files into the same folder as app.py."
    )
    st.stop()

model, preprocessor, config = load_artifacts()
options = category_options(preprocessor)
features = config["features"]

with st.sidebar:
    st.header("🎛️ Telemetry Controls")
    threshold = st.slider(
        "Claim cut-off", 0.10, 0.90, 0.50, 0.05,
        help="Scores at or above this value are predicted as claimed.",
    )
    sound_enabled = st.toggle("🔊 Tactile tapping sounds", value=True)
    volume = st.slider("Audio level", 0.1, 1.0, 0.7, 0.1, disabled=not sound_enabled)
    st.caption("Test metrics on the Model tab use 0.50.")

st.markdown(HERO, unsafe_allow_html=True)

single_tab, batch_tab, model_tab = st.tabs(["Single applicant", "Batch scoring", "Model"])
verdict_sound = None

with single_tab:
    form_col, result_col = st.columns([1.75, 1.25], gap="large")

    with form_col, st.form("applicant"):
        values = {}
        groups = {
            title: [c for c in columns if c in features]
            for title, columns in GROUPS.items()
        }
        groups = {title: columns for title, columns in groups.items() if columns}
        for holder, (title, columns) in zip(st.columns(len(groups)), groups.items()):
            with holder:
                st.subheader(title)
                for column in columns:
                    values[column] = input_widget(column, options, config)
        submitted = st.form_submit_button("Predict claim", type="primary", use_container_width=True)

    if submitted:
        with st.spinner("Running 3D neural inference..."):
            st.session_state.score = float(
                predict(pd.DataFrame([values]), model, preprocessor, config, options)[0]
            )
        st.session_state.run = st.session_state.get("run", 0) + 1
        verdict_sound = "claimed" if st.session_state.score >= threshold else "not_claimed"

    with result_col:
        if "score" not in st.session_state:
            card = (
                '<div class="gauge-idle">'
                'Fill in the applicant details and select <b>Predict claim</b> '
                'to see whether the insurance is <b>claimed</b> or <b>not claimed</b>.'
                '</div>'
            )
        else:
            card = result_card(st.session_state.score, threshold, st.session_state.run)
        st.markdown(card, unsafe_allow_html=True)

with batch_tab:
    st.write("Upload a CSV containing these columns:")
    st.code(", ".join(features), language=None)
    st.download_button(
        "Download CSV template",
        ",".join(features) + "\n",
        "applicants_template.csv",
        "text/csv",
    )
    upload = st.file_uploader("Applicant file", type="csv")
    if upload is not None:
        try:
            data = pd.read_csv(upload)
            absent = [c for c in features if c not in data.columns]
            if absent:
                st.error(f"Add these missing columns and upload again: {', '.join(absent)}")
            elif data.empty:
                st.error("The file has no rows. Add applicants and upload again.")
            else:
                scores = predict(data[features], model, preprocessor, config, options)
                result = data.assign(
                    RISK_SCORE=(scores * 100).round(1),
                    PREDICTION=np.where(scores >= threshold, "Claimed", "Not claimed"),
                ).sort_values("RISK_SCORE", ascending=False)

                a, b, c = st.columns(3)
                a.metric("Applicants", f"{len(result):,}")
                b.metric("Predicted claimed", f"{(scores >= threshold).sum():,}")
                c.metric("Predicted not claimed", f"{(scores < threshold).sum():,}")
                st.dataframe(
                    result,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "RISK_SCORE": st.column_config.ProgressColumn(
                            "Risk score", min_value=0, max_value=100, format="%.1f"
                        )
                    },
                )
                st.download_button(
                    "Download results",
                    result.to_csv(index=False),
                    "claim_predictions.csv",
                    "text/csv",
                    type="primary",
                )
        except ValueError as error:
            st.error(f"The file could not be scored. Check its values. Details: {error}")

with model_tab:
    st.subheader("Test set performance")
    for holder, (name, value) in zip(st.columns(4), config["metrics"].items()):
        holder.metric(name, f"{value:.1%}")
    st.subheader("Inputs used by the model")
    st.write(", ".join(LABELS.get(c, c) for c in features))
    st.info(
        "This is a student project for decision support. A person should review "
        "any real insurance decision."
    )

mount_3d_engine(sound_enabled=sound_enabled, volume=volume, verdict=verdict_sound)