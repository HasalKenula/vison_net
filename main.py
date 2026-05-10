import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions,
)
from PIL import Image
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VisionNet · Image Classifier",
    page_icon="#",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <link rel="stylesheet"
    href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css">
    """,
    unsafe_allow_html=True
)


# ── Global CSS (theme-adaptive — never overrides Streamlit background) ────────
st.markdown(
    """
    <style>
     
     
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Space+Mono:wght@400;700&display=swap');

    html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

    /* Inherit Streamlit's own background — works for both light & dark themes */
    .stApp { background: var(--background-color); color: var(--text-color); }

    /* Subtle mesh tint — semi-transparent so it works on any base colour */
    .stApp::before {
        content: ''; position: fixed; inset: 0;
        background:
            radial-gradient(ellipse 60% 50% at 15% 15%, rgba(16,185,129,0.05) 0%, transparent 70%),
            radial-gradient(ellipse 50% 60% at 85% 85%, rgba(99,102,241,0.05) 0%, transparent 70%),
            radial-gradient(ellipse 40% 40% at 65% 5%,  rgba(245,158,11,0.03) 0%, transparent 60%);
        pointer-events: none; z-index: 0;
    }

    /* Very faint dot-grid */
    .stApp::after {
        content: ''; position: fixed; inset: 0;
        background-image:
            linear-gradient(rgba(16,185,129,0.04) 1px, transparent 1px),
            linear-gradient(90deg, rgba(16,185,129,0.04) 1px, transparent 1px);
        background-size: 40px 40px; pointer-events: none; z-index: 0;
    }

    .block-container { max-width: 760px !important; padding: 2rem 2rem 4rem !important; position: relative; z-index: 1; }

    /* ── Hero ── */
    .hero-wrap { text-align: center; padding: 2.5rem 0 1.5rem; }
    .hero-eyebrow { font-family: 'Space Mono', monospace; font-size: 2rem; letter-spacing: 0.28em; color: #10b981; text-transform: none; margin-bottom: 0.6rem; }
    .hero-title {
        font-size: 3.2rem; font-weight: 800; line-height: 1.05;
        background: linear-gradient(135deg, var(--text-color) 30%, #10b981 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text; margin: 0;
    }
    .hero-sub { margin-top: 0.9rem; color: var(--text-color); opacity: 0.55; font-size: 1rem; }
    .hero-divider { width: 60px; height: 2px; background: linear-gradient(90deg, #10b981, #6366f1); margin: 1.4rem auto 0; border-radius: 2px; }

    /* ── Upload ── */
    [data-testid="stFileUploader"] {
        background: rgba(16,185,129,0.04);
        border: 1.5px dashed rgba(16,185,129,0.35);
        border-radius: 16px; padding: 0.5rem; transition: border-color 0.3s;
    }
    [data-testid="stFileUploader"]:hover { border-color: rgba(16,185,129,0.65); }

    /* ── Image card ── */
    .img-card {
        border-radius: 16px; overflow: hidden;
        border: 1px solid rgba(128,128,128,0.15);
        box-shadow: 0 8px 40px rgba(0,0,0,0.10);
        margin-bottom: 1.2rem;
    }

    /* ── Chips ── */
    .meta-row { display: flex; gap: 0.6rem; flex-wrap: wrap; margin: 0.8rem 0 1.4rem; }
    .chip {
        font-family: 'Space Mono', monospace; font-size: 0.72rem;
        background: rgba(16,185,129,0.09); border: 1px solid rgba(16,185,129,0.25);
        color: #10b981; padding: 0.25rem 0.75rem; border-radius: 100px; letter-spacing: 0.05em;
    }

    /* ── Button ── */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: #ffffff; font-family: 'Syne', sans-serif; font-weight: 700;
        font-size: 1rem; letter-spacing: 0.06em; border: none; border-radius: 12px;
        padding: 0.85rem 2rem; cursor: pointer; transition: all 0.25s;
        box-shadow: 0 4px 20px rgba(16,185,129,0.28);
    }
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 28px rgba(16,185,129,0.42); }

    /* ── Section headers ── */
    .results-header { display: flex; align-items: center; gap: 0.75rem; margin: 2rem 0 1.2rem; }
    .results-label { font-family: 'Space Mono', monospace; font-size: 0.72rem; letter-spacing: 0.2em; text-transform: uppercase; color: var(--text-color); opacity: 0.4; }
    .results-line { flex: 1; height: 1px; background: rgba(128,128,128,0.15); }

    /* ── Winner card ── */
    .winner-card {
        background: linear-gradient(135deg, rgba(16,185,129,0.07), rgba(99,102,241,0.07));
        border: 1px solid rgba(16,185,129,0.22); border-radius: 16px;
        padding: 1.4rem 1.6rem; margin-bottom: 1.2rem; position: relative; overflow: hidden;
    }
    .winner-card::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px; background: linear-gradient(90deg, #10b981, #6366f1); }
    .winner-badge { font-family: 'Space Mono', monospace; font-size: 0.65rem; letter-spacing: 0.2em; text-transform: uppercase; color: #10b981; margin-bottom: 0.4rem; }
    .winner-label { font-size: 1.8rem; font-weight: 800; color: var(--text-color); text-transform: capitalize; }
    .winner-score { font-family: 'Space Mono', monospace; font-size: 2.4rem; font-weight: 700; color: #10b981; line-height: 1; margin-top: 0.3rem; }
    .winner-score span { font-size: 1rem; color: var(--text-color); opacity: 0.45; font-weight: 400; }

    /* ── Prediction rows ── */
    .pred-row {
        background: rgba(128,128,128,0.05); border: 1px solid rgba(128,128,128,0.1);
        border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 0.6rem;
        position: relative; overflow: hidden;
    }
    .pred-fill { position: absolute; top: 0; left: 0; bottom: 0; background: linear-gradient(90deg, rgba(99,102,241,0.10), rgba(99,102,241,0.02)); border-radius: 12px; }
    .pred-rank { font-family: 'Space Mono', monospace; font-size: 0.65rem; color: #6366f1; letter-spacing: 0.1em; position: relative; }
    .pred-name { font-size: 1rem; font-weight: 600; color: var(--text-color); opacity: 0.8; text-transform: capitalize; position: relative; margin-top: 0.1rem; }
    .pred-pct { font-family: 'Space Mono', monospace; font-size: 0.88rem; color: var(--text-color); opacity: 0.45; position: relative; }
    .pred-top-row { display: flex; justify-content: space-between; align-items: flex-end; }

    /* ── Detail grid ── */
    .detail-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin-top: 1.5rem; }
    .detail-cell { background: rgba(128,128,128,0.05); border: 1px solid rgba(128,128,128,0.1); border-radius: 10px; padding: 0.9rem 1rem; }
    .detail-key { font-family: 'Space Mono', monospace; font-size: 0.62rem; letter-spacing: 0.18em; text-transform: uppercase; color: var(--text-color); opacity: 0.4; margin-bottom: 0.3rem; }
    .detail-val { font-size: 0.95rem; font-weight: 600; color: var(--text-color); }

    /* ── Chart label ── */
    .chart-label { font-family: 'Space Mono', monospace; font-size: 0.72rem; letter-spacing: 0.18em; text-transform: uppercase; color: var(--text-color); opacity: 0.4; margin: 1.6rem 0 0.5rem; }

    /* ── Footer ── */
    .footer { text-align: center; padding: 2.5rem 0 1rem; font-family: 'Space Mono', monospace; font-size: 0.65rem; letter-spacing: 0.1em; color: var(--text-color); opacity: 0.25; }

    .stSpinner > div { border-top-color: #10b981 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Detect Streamlit theme for matplotlib ─────────────────────────────────────
# st.get_option returns 'dark' or 'light' based on the active theme
def _is_dark() -> bool:
    try:
        return st.get_option("theme.base") == "dark"
    except Exception:
        return False


def _chart_colors():
    """Return (bg, surface, grid, dim, fg) based on active theme."""
    if _is_dark():
        return "#1a1c24", "#23262f", "#2a2d3a", "#6b7280", "#e8e4dc"
    else:
        return "#ffffff", "#f3f4f6", "#e5e7eb", "#9ca3af", "#1a1c24"


TEAL   = "#10b981"
PURPLE = "#6366f1"
AMBER  = "#f59e0b"
PINK   = "#f43f5e"
BLUE   = "#38bdf8"
PALETTE = [TEAL, PURPLE, AMBER, PINK, BLUE]


def _apply_theme(fig, axes):
    bg, surface, grid_col, dim, fg = _chart_colors()
    fig.patch.set_facecolor(bg)
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        ax.set_facecolor(surface)
        ax.tick_params(colors=dim, labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor(grid_col)
        ax.xaxis.label.set_color(dim)
        ax.yaxis.label.set_color(dim)
        ax.title.set_color(fg)
    return bg, surface, grid_col, dim, fg


# ── Charts ────────────────────────────────────────────────────────────────────

def chart_hbar(predictions):
    labels = [p[1].replace("_", " ").title() for p in predictions]
    scores = [p[2] * 100 for p in predictions]

    fig, ax = plt.subplots(figsize=(7, 3.4))
    bg, surface, grid_col, dim, fg = _apply_theme(fig, ax)

    colors = [TEAL] + [PURPLE] * (len(labels) - 1)
    bars = ax.barh(labels[::-1], scores[::-1], color=colors[::-1], height=0.52, zorder=3)

    for bar, val in zip(bars, scores[::-1]):
        ax.text(bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", ha="left",
                color=fg, fontsize=9, fontweight="bold")

    ax.set_xlim(0, max(scores) * 1.25)
    ax.set_xlabel("Confidence (%)", fontsize=9)
    ax.set_title("Top-5 Confidence Scores", fontsize=11, fontweight="bold", color=fg, pad=10)
    ax.grid(axis="x", color=grid_col, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=1.2)
    return fig


def chart_donut(predictions):
    labels = [p[1].replace("_", " ").title() for p in predictions]
    scores = [p[2] for p in predictions]

    fig, ax = plt.subplots(figsize=(5, 4.2))
    bg, surface, grid_col, dim, fg = _apply_theme(fig, ax)

    wedges, _, autotexts = ax.pie(
        scores, autopct="%1.1f%%", startangle=90,
        colors=PALETTE[: len(scores)], pctdistance=0.72,
        wedgeprops=dict(width=0.52, edgecolor=bg, linewidth=2),
    )
    for at in autotexts:
        at.set_fontsize(8); at.set_color("#ffffff"); at.set_fontweight("bold")

    ax.legend(wedges, labels, loc="lower center", bbox_to_anchor=(0.5, -0.18),
              ncol=2, fontsize=8, frameon=False, labelcolor=dim)
    ax.set_title("Prediction Distribution", fontsize=11, fontweight="bold", color=fg, pad=8)
    fig.tight_layout(pad=1.0)
    return fig


def chart_radar(predictions):
    labels = [p[1].replace("_", " ").title() for p in predictions]
    scores = [p[2] for p in predictions]
    N = len(labels)

    angles   = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    s_closed = scores + [scores[0]]
    a_closed = angles + [angles[0]]

    fig, ax = plt.subplots(figsize=(4.5, 4.5), subplot_kw=dict(polar=True))
    bg, surface, grid_col, dim, fg = _apply_theme(fig, ax)
    ax.set_facecolor(surface)

    ax.plot(a_closed, s_closed, color=TEAL, linewidth=2, zorder=4)
    ax.fill(a_closed, s_closed, color=TEAL, alpha=0.18, zorder=3)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, size=8, color=fg)
    ax.set_yticklabels([])
    ax.set_ylim(0, max(scores) * 1.2)
    ax.grid(color=grid_col, linewidth=0.8)
    ax.spines["polar"].set_color(grid_col)
    ax.set_title("Confidence Radar", fontsize=11, fontweight="bold", color=fg, pad=14)
    fig.tight_layout(pad=1.0)
    return fig


def chart_rgb_histogram(image: Image.Image):
    arr = np.array(image.resize((224, 224)))
    ch_colors = [PINK, TEAL, BLUE]
    ch_names  = ["Red", "Green", "Blue"]

    fig, axes = plt.subplots(1, 3, figsize=(7, 2.6), sharey=True)
    bg, surface, grid_col, dim, fg = _apply_theme(fig, axes)

    for ax, col, name, i in zip(axes, ch_colors, ch_names, range(3)):
        ax.hist(arr[:, :, i].ravel(), bins=64, color=col,
                alpha=0.78, range=(0, 255), density=True, zorder=3)
        ax.set_title(name, fontsize=9, color=col, fontweight="bold")
        ax.set_xlim(0, 255)
        ax.grid(axis="y", color=grid_col, linewidth=0.6, zorder=0)
        ax.set_xlabel("Pixel Value", fontsize=8)
        if i == 0:
            ax.set_ylabel("Density", fontsize=8)

    fig.suptitle("RGB Channel Histogram", fontsize=11, fontweight="bold", color=fg, y=1.02)
    fig.tight_layout(pad=0.8)
    return fig


def chart_cumulative(predictions):
    labels = [p[1].replace("_", " ").title() for p in predictions]
    scores = [p[2] * 100 for p in predictions]
    cumsum = np.cumsum(scores)

    fig, ax = plt.subplots(figsize=(7, 2.8))
    bg, surface, grid_col, dim, fg = _apply_theme(fig, ax)

    ax.fill_between(range(len(cumsum)), cumsum, alpha=0.12, color=PURPLE, zorder=2)
    ax.plot(range(len(cumsum)), cumsum, color=PURPLE, linewidth=2.5,
            marker="o", markersize=7, markerfacecolor=TEAL, markeredgecolor=bg, zorder=4)

    for x, y in zip(range(len(cumsum)), cumsum):
        ax.annotate(f"{y:.0f}%", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8, color=fg)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8, rotation=12)
    ax.set_ylabel("Cumulative %", fontsize=9)
    ax.set_title("Cumulative Confidence (Top-5)", fontsize=11, fontweight="bold", color=fg, pad=10)
    ax.grid(color=grid_col, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=1.2)
    return fig


# ── Model ─────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    return MobileNetV2(weights="imagenet")


def preprocess_image(image: Image.Image) -> np.ndarray:
    img = np.array(image.convert("RGB"))
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img.astype(np.float32))
    return np.expand_dims(img, axis=0)


def classify_image(model, image: Image.Image):
    try:
        preds = model.predict(preprocess_image(image), verbose=0)
        return decode_predictions(preds, top=5)[0]
    except Exception as exc:
        st.error(f"Classification error: {exc}")
        return None


def confidence_tier(score: float) -> str:
    if score >= 0.80: return "Very High"
    if score >= 0.50: return "High"
    if score >= 0.25: return "Moderate"
    return "Low"


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    st.markdown(
        """<div class="hero-wrap">
            <div class="hero-eyebrow">VisioNet</div>
            <h1 class="hero-title">VisionAI</h1>
            <p class="hero-sub">Drop an image. Get instant deep learning predictions.</p>
            <div class="hero-divider"></div>
        </div>""",
        unsafe_allow_html=True,
    )

    with st.spinner("Loading model weights…"):
        model = load_model()

    uploaded = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    if uploaded is None:
        st.markdown(
            """<div style="text-align:center;padding:2.5rem 0;opacity:0.3;
                font-family:'Space Mono',monospace;font-size:0.78rem;letter-spacing:0.12em;">
                DRAG &amp; DROP OR CLICK TO BROWSE</div>""",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="footer">VisioNet</div>',
                    unsafe_allow_html=True)
        return

    image   = Image.open(uploaded).convert("RGB")
    w, h    = image.size
    file_kb = round(uploaded.size / 1024, 1)

    st.markdown('<div class="img-card">', unsafe_allow_html=True)
    st.image(image, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        f"""<div class="meta-row">
            <span class="chip"><i class="fa-solid fa-ruler-combined fa-icon"></i>  {w} * {h} px</span>
            <span class="chip"><i class="fa-solid fa-file fa-icon"></i> {file_kb} KB</span>
            <span class="chip"><i class="fa-solid fa-up-right-and-down-left-from-center fa-icon"></i> Aspect {w/h:.2f}</span>
            <span class="chip"><i class="fa-solid fa-palette fa-icon"> RGB</span>
            <span class="chip">{uploaded.name}</span>
        </div>""",
        unsafe_allow_html=True,
    )

    if st.button("Classify Image", use_container_width=True):
        t0 = time.time()
        with st.spinner("Analysing with MobileNetV2…"):
            predictions = classify_image(model, image)
        elapsed = time.time() - t0

        if not predictions:
            return

        _, top_label, top_score = predictions[0]
        top_label_clean = top_label.replace("_", " ").title()

        st.markdown(
            """<div class="results-header">
                <span class="results-label">Analysis Results</span>
                <div class="results-line"></div>
            </div>""",
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""<div class="winner-card">
                <div class="winner-badge">&nbsp; Top Prediction</div>
                <div class="winner-label">{top_label_clean}</div>
                <div class="winner-score">{top_score:.1%}<span>&nbsp; confidence</span></div>
            </div>""",
            unsafe_allow_html=True,
        )

        st.markdown(
            """<div class="results-header" style="margin-top:1.4rem">
                <span class="results-label">All Candidates</span>
                <div class="results-line"></div>
            </div>""",
            unsafe_allow_html=True,
        )

        for i, (_, label, score) in enumerate(predictions[1:], start=1):
            rank_lbl    = ["2nd", "3rd", "4th", "5th"][i - 1]
            label_clean = label.replace("_", " ").title()
            st.markdown(
                f"""<div class="pred-row">
                    <div class="pred-fill" style="width:{max(int(score*100),2)}%"></div>
                    <div class="pred-top-row">
                        <div>
                            <div class="pred-rank">{rank_lbl} · {confidence_tier(score)}</div>
                            <div class="pred-name">{label_clean}</div>
                        </div>
                        <div class="pred-pct">{score:.2%}</div>
                    </div>
                </div>""",
                unsafe_allow_html=True,
            )

        entropy = -sum(s * np.log(s + 1e-9) for _, _, s in predictions)
        gap     = (predictions[0][2] - predictions[1][2]) * 100

        st.markdown(
            f"""<div class="detail-grid">
                <div class="detail-cell"><div class="detail-key">Inference Time</div><div class="detail-val">{elapsed*1000:.0f} ms</div></div>
                <div class="detail-cell"><div class="detail-key">Confidence Tier</div><div class="detail-val">{confidence_tier(top_score)}</div></div>
                <div class="detail-cell"><div class="detail-key">Margin over #2</div><div class="detail-val">{gap:.1f} pp</div></div>
                <div class="detail-cell"><div class="detail-key">Prediction Entropy</div><div class="detail-val">{entropy:.3f} nats</div></div>
                <div class="detail-cell"><div class="detail-key">Dominant Signal</div><div class="detail-val">{top_score*100:.1f}%</div></div>
                <div class="detail-cell"><div class="detail-key">Model</div><div class="detail-val">MobileNetV2</div></div>
            </div>""",
            unsafe_allow_html=True,
        )

        # ── Charts ────────────────────────────────────────────────────────
        st.markdown(
            """<div class="results-header" style="margin-top:2.5rem">
                <span class="results-label">Visual Analytics</span>
                <div class="results-line"></div>
            </div>""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="chart-label">Confidence Scores</div>',
                    unsafe_allow_html=True)
        st.pyplot(chart_hbar(predictions), use_container_width=True)
        plt.close("all")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="chart-label">Share Distribution</div>',
                        unsafe_allow_html=True)
            st.pyplot(chart_donut(predictions), use_container_width=True)
            plt.close("all")
        with col2:
            st.markdown('<div class="chart-label">Radar Chart</div>',
                        unsafe_allow_html=True)
            st.pyplot(chart_radar(predictions), use_container_width=True)
            plt.close("all")

        st.markdown('<div class="chart-label">Cumulative Confidence</div>',
                    unsafe_allow_html=True)
        st.pyplot(chart_cumulative(predictions), use_container_width=True)
        plt.close("all")

        st.markdown('<div class="chart-label">RGB Channel Histogram</div>',
                    unsafe_allow_html=True)
        st.pyplot(chart_rgb_histogram(image), use_container_width=True)
        plt.close("all")

    st.markdown(
        '<div class="footer">VisioNet</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()