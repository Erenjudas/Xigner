"""Xigner — Pakistan Sign Language alphabet recognition dashboard.

Single-file Streamlit app for Kaggle or local execution.

Kaggle note: Streamlit runs on a remote server. st.camera_input captures a
single browser-camera photo; it is not a continuous webcam stream. For true
continuous local webcam inference, run this app on the same computer as the
camera or build a browser-streaming component.

Research note: the saved MLP was trained on OpenPose-derived right-hand
landmarks. MediaPipe's 21 landmarks have a similar topology, but matching
feature count does not prove matching coordinate distributions. The
MediaPipe-to-OpenPose-style transform in this app is experimental and should
not be described as validated real-world accuracy until tested on matching
MediaPipe-collected data and unseen signers.
"""

from __future__ import annotations

import base64
import html
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn

# MediaPipe Tasks API. The app remains usable in Demo Mode if this import fails.
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - depends on runtime installation
    mp = None
    mp_python = None
    mp_vision = None
    MEDIAPIPE_ERROR = f"{type(exc).__name__}: {exc}"


# =============================================================================
# STREAMLIT PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="Xigner | Pakistan Sign Language",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


# =============================================================================
# DESIGN SYSTEM
# =============================================================================

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Instrument+Serif:ital@0;1&family=Noto+Nastaliq+Urdu:wght@400;500&display=swap');
:root {
  --bg: #070709;
  --surface: #0c0c0f;
  --surface-2: #101015;
  --line: #1e1e24;
  --line-2: #2b2b34;
  --amber: #f08a30;
  --amber-hi: #ff9f43;
  --cyan: #3fa9c4;
  --cyan-hi: #52c4d8;
  --text: #f2f2f0;
  --muted: #8e8e98;
  --dim: #666670;
  --serif: 'Instrument Serif', Georgia, serif;
  --mono: 'IBM Plex Mono', Consolas, monospace;
  --urdu: 'Noto Nastaliq Urdu', serif;
}
html, body, .stApp, [data-testid="stAppViewContainer"],
[data-testid="stHeader"], [data-testid="stMain"] {
  background: var(--bg) !important;
  color: var(--text) !important;
}
html, body, .stApp, [class*="css"] {
  font-family: var(--mono) !important;
  font-variant-numeric: tabular-nums;
}
[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
[data-testid="stAppViewContainer"] > .main { background: var(--bg) !important; }
.block-container {
  max-width: 1760px !important;
  padding: 1.15rem 2.0rem 2.4rem !important;
}
[data-testid="stVerticalBlock"] { gap: 0.85rem !important; }
[data-testid="stHorizontalBlock"] { gap: 1.0rem !important; }
hr { border-color: var(--line) !important; margin: .8rem 0 !important; }
p, li, label, .stMarkdown, .stText { color: var(--text); }
small, .muted, [data-testid="stCaptionContainer"] { color: var(--muted) !important; }
code, pre { font-family: var(--mono) !important; }

/* Streamlit tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: .45rem; border-bottom: 1px solid var(--line); background: transparent;
}
[data-testid="stTabs"] button[role="tab"] {
  color: var(--muted) !important; background: transparent !important;
  border: 1px solid transparent !important; border-radius: 2px 2px 0 0 !important;
  padding: .72rem 1rem !important; font-family: var(--mono) !important;
  font-size: .72rem !important; letter-spacing: .08em !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: var(--amber) !important; border-color: var(--line) !important;
  border-bottom: 1px solid var(--bg) !important; background: var(--surface) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: var(--amber) !important; }

/* All buttons, including file and camera widget action buttons */
.stButton button, .stDownloadButton button,
[data-testid="stFileUploader"] button,
[data-testid="stCameraInput"] button,
[data-testid="stCameraInput"] [role="button"],
[data-testid="stFileUploader"] [role="button"] {
  background: #111116 !important; color: #f2f2f0 !important;
  border: 1px solid #2b2b34 !important; border-radius: 3px !important;
  font-family: var(--mono) !important; font-size: .70rem !important;
  letter-spacing: .055em !important; min-height: 2.35rem !important;
  box-shadow: none !important; text-transform: uppercase !important;
}
.stButton button:hover, .stDownloadButton button:hover,
[data-testid="stFileUploader"] button:hover,
[data-testid="stCameraInput"] button:hover {
  border-color: var(--amber) !important; color: var(--amber-hi) !important;
  background: #171216 !important;
}
.stButton button:focus, .stDownloadButton button:focus,
[data-testid="stFileUploader"] button:focus,
[data-testid="stCameraInput"] button:focus {
  outline: 1px solid var(--amber) !important; box-shadow: none !important;
}
.stButton button[kind="primary"] {
  border-color: var(--amber) !important; background: #21160e !important;
  color: var(--amber-hi) !important;
}
[data-testid="stFileUploader"], [data-testid="stCameraInput"] {
  background: #09090c !important; border: 1px solid var(--line) !important;
  border-radius: 3px !important; padding: .45rem !important;
}
[data-testid="stFileUploader"] section,
[data-testid="stCameraInput"] section { background: transparent !important; }
[data-testid="stFileUploader"] small,
[data-testid="stCameraInput"] small { color: var(--muted) !important; }
[data-testid="stWidgetLabel"] p {
  color: var(--muted) !important; font-family: var(--mono) !important;
  font-size: .66rem !important; letter-spacing: .09em !important;
  text-transform: uppercase !important;
}
[data-testid="stSelectbox"] > div > div,
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
  background: #09090c !important; color: var(--text) !important;
  border-color: var(--line-2) !important; border-radius: 3px !important;
}
[data-testid="stCheckbox"] label p,
[data-testid="stRadio"] label p,
[data-testid="stToggle"] label p { color: var(--muted) !important; font-size: .72rem !important; }
[data-testid="stExpander"] {
  background: #09090c !important; border: 1px solid var(--line) !important;
  border-radius: 3px !important;
}
[data-testid="stExpander"] summary p { color: var(--muted) !important; font-family: var(--mono) !important; font-size: .70rem !important; }
[data-testid="stDataFrame"] { border: 1px solid var(--line) !important; }
[data-testid="stImage"] img { border: 1px solid var(--line); }
.stAlert { background: #101015 !important; border: 1px solid var(--line) !important; color: var(--text) !important; }
[data-testid="stProgressBar"] > div > div { background: var(--amber) !important; }

/* Brand and page structure */
.x-header {
  display:flex; align-items:flex-end; justify-content:space-between; gap:1.3rem;
  flex-wrap:wrap; border-bottom:1px solid var(--line);
  padding:.65rem 0 1.15rem; margin-bottom:1.0rem;
}
.x-brand { font-family:var(--serif); font-size:clamp(3.0rem,5.3vw,4.8rem); line-height:.88; letter-spacing:-.035em; color:var(--text); }
.x-brand .x-mark { color:var(--amber); font-style:italic; }
.x-subtitle { margin-top:.75rem; color:var(--muted); font:.68rem var(--mono); letter-spacing:.105em; text-transform:uppercase; line-height:1.6; }
.x-header-right { display:flex; align-items:center; justify-content:flex-end; flex-wrap:wrap; gap:.7rem; }
.x-status { display:inline-flex; align-items:center; gap:.5rem; border:1px solid var(--line-2); padding:.48rem .72rem; color:var(--text); font:.65rem var(--mono); letter-spacing:.06em; white-space:nowrap; }
.x-dot { width:7px; height:7px; border-radius:50%; background:var(--cyan); display:inline-block; }
.x-dot.demo { background:var(--amber); }
.x-kicker { color:var(--muted); font:.62rem var(--mono); letter-spacing:.14em; text-transform:uppercase; }
.x-section-head { display:flex; align-items:center; justify-content:space-between; gap:.7rem; border-bottom:1px solid var(--line); padding:0 0 .65rem; margin:0 0 .85rem; }
.x-section-title { color:var(--text); font:.75rem var(--mono); letter-spacing:.10em; text-transform:uppercase; }
.x-section-sub { color:var(--muted); font:.60rem var(--mono); letter-spacing:.07em; }
.x-panel { background:var(--surface); border:1px solid var(--line); padding:1rem; min-height:100%; }
.x-panel + .x-panel { margin-top:.8rem; }
.x-muted { color:var(--muted); }
.x-note { color:var(--muted); font:.66rem/1.65 var(--mono); }
.x-warn { color:#e8b17c; background:#15100b; border-left:2px solid var(--amber); padding:.7rem .8rem; font:.66rem/1.65 var(--mono); }
.x-good { color:var(--cyan-hi); background:#091216; border-left:2px solid var(--cyan); padding:.7rem .8rem; font:.66rem/1.65 var(--mono); }
.x-stat { border:1px solid var(--line); background:var(--surface); padding:.8rem .85rem; min-height:75px; }
.x-stat-value { font:500 1.08rem var(--mono); color:var(--text); font-variant-numeric:tabular-nums; }
.x-stat-label { margin-top:.38rem; color:var(--muted); font:.59rem var(--mono); letter-spacing:.09em; text-transform:uppercase; line-height:1.4; }
.x-urdu { font:500 clamp(4.5rem,7vw,6.3rem)/1.45 var(--urdu); color:var(--amber); direction:rtl; text-align:center; padding:.35rem .2rem .5rem; }
.x-translit { color:var(--muted); text-align:center; font:.68rem var(--mono); text-transform:uppercase; letter-spacing:.12em; }
.x-confidence { color:var(--text); text-align:center; font:500 1.55rem var(--mono); padding:.45rem 0 .7rem; }
.x-camera-box { background:#050507; border:1px solid var(--line); padding:.45rem; position:relative; }
.x-camera-box img { display:block; width:100%; height:auto; max-height:430px; object-fit:contain; }
.x-empty-camera { min-height:290px; display:flex; align-items:center; justify-content:center; text-align:center; background:#08080b; border:1px dashed #292932; padding:1.2rem; }
.x-empty-icon { font-size:2.4rem; color:var(--cyan); margin-bottom:.5rem; }
.x-prob { display:grid; grid-template-columns:2.0rem 2.0rem minmax(50px,1fr) 3.3rem; align-items:center; gap:.55rem; margin:.58rem 0; }
.x-prob-rank { color:var(--dim); font:.60rem var(--mono); }
.x-prob-char { color:var(--text); font:1.0rem var(--urdu); direction:rtl; text-align:center; }
.x-prob-track { height:5px; background:#1b1b21; }
.x-prob-fill { height:5px; background:var(--cyan); }
.x-prob-fill.first { background:var(--amber); }
.x-prob-pct { text-align:right; color:var(--muted); font:.61rem var(--mono); }
.x-arch-row { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:.4rem; margin:.7rem 0 .6rem; }
.x-arch-step { text-align:center; border:1px solid var(--line); background:#09090d; padding:.7rem .25rem; min-height:68px; }
.x-arch-step.active { border-color:#75441f; background:#17100a; }
.x-arch-name { color:var(--muted); font:.56rem var(--mono); letter-spacing:.05em; line-height:1.5; text-transform:uppercase; }
.x-arch-size { color:var(--text); font:.83rem var(--mono); margin-top:.22rem; }
.x-arch-arrow { color:var(--amber); text-align:center; font:.7rem var(--mono); margin-top:.12rem; }
.x-history { display:flex; flex-wrap:wrap; gap:.4rem; min-height:50px; align-items:center; padding:.6rem; background:#09090d; border:1px solid var(--line); }
.x-history-chip { min-width:2rem; height:2.25rem; display:inline-flex; align-items:center; justify-content:center; padding:.15rem .5rem; background:#15100a; border:1px solid #58391e; color:var(--amber); font:1.12rem var(--urdu); direction:rtl; }
.x-rule { border-top:1px solid var(--line); margin:1.0rem 0; }
.x-smallcaps { color:var(--muted); font:.62rem var(--mono); letter-spacing:.12em; text-transform:uppercase; }
.x-step-card { height:100%; border:1px solid var(--line); background:var(--surface); padding:1rem; }
.x-step-number { color:var(--amber); font:.65rem var(--mono); letter-spacing:.12em; }
.x-step-title { color:var(--text); font:1.2rem var(--serif); margin:.35rem 0 .5rem; }
.x-step-copy { color:var(--muted); font:.68rem/1.7 var(--mono); }
.x-footer { border-top:1px solid var(--line); margin-top:1.5rem; padding-top:.8rem; color:var(--muted); font:.58rem var(--mono); letter-spacing:.08em; line-height:1.6; text-transform:uppercase; }
@media(max-width:900px) {
  .block-container { padding-left:1rem !important; padding-right:1rem !important; }
  .x-header { align-items:flex-start; }
  .x-header-right { justify-content:flex-start; }
  .x-arch-row { grid-template-columns:1fr; }
  .x-arch-step { text-align:left; padding:.65rem .8rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# =============================================================================
# CONSTANTS AND LABELS
# =============================================================================

CHECKPOINT_CANDIDATES = [
    Path(os.environ.get("PSL_CHECKPOINT", "/kaggle/working/PSL_Neural_Network/psl_37class_mlp.pth")),
    APP_ROOT / "psl_37class_mlp.pth",
    APP_ROOT / "PSL_Neural_Network" / "psl_37class_mlp.pth",
    APP_ROOT / "models" / "psl_37class_mlp.pth",
]

HAND_TASK_PATH = Path(os.environ.get("MP_HAND_TASK", str(APP_ROOT / "hand_landmarker.task")))
HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

BASELINE = {
    "accuracy": "99.87%",
    "correct": "766 / 767",
    "macro_f1": "99.90%",
    "top3": "100.00%",
    "ece": "0.001763",
    "brier": "0.003319",
}

DEFAULT_CLASSES = [
    "ء", "ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ",
    "ر", "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ",
    "ف", "ق", "ل", "م", "ن", "و", "ٹ", "پ", "چ", "ڈ",
    "ڑ", "ژ", "ک", "گ", "ہ", "ی", "ے",
]

TRANSLITERATION = {
    "ء": "Hamza", "ا": "Alif", "ب": "Bey", "ت": "Tey",
    "ث": "Sey", "ج": "Jeem", "ح": "Hay", "خ": "Khay",
    "د": "Daal", "ذ": "Zaal", "ر": "Rey", "ز": "Zey",
    "س": "Seen", "ش": "Sheen", "ص": "Saad", "ض": "Zaad",
    "ط": "Toay", "ظ": "Zoay", "ع": "Ain", "غ": "Ghain",
    "ف": "Fey", "ق": "Qaaf", "ل": "Laam", "م": "Meem",
    "ن": "Noon", "و": "Wao", "ٹ": "Ttay", "پ": "Pay",
    "چ": "Chay", "ڈ": "Ddaal", "ڑ": "Rray", "ژ": "Zhay",
    "ک": "Kaaf", "گ": "Gaaf", "ہ": "Hay", "ی": "Yay",
    "ے": "Barri Yay",
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def clean_label(value: Any) -> str:
    text = str(value)
    for char in ("\u200e", "\u200f", "\u202a", "\u202b", "\u202c", "\u202d", "\u202e"):
        text = text.replace(char, "")
    return text.strip()


def html_escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


# =============================================================================
# PYTORCH MODEL — CHECKPOINT COMPATIBLE
# =============================================================================

class PSLMLP(nn.Module):
    """Trained 42 -> 128 -> 64 -> 32 -> 37 MLP with BatchNorm and Dropout."""

    def __init__(self, input_size: int = 42, num_classes: int = 37):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        h1_linear = self.network[0](x)
        h1_bn = self.network[1](h1_linear)
        h1 = self.network[2](h1_bn)
        h1_drop = self.network[3](h1)

        h2_linear = self.network[4](h1_drop)
        h2_bn = self.network[5](h2_linear)
        h2 = self.network[6](h2_bn)
        h2_drop = self.network[7](h2)

        h3_linear = self.network[8](h2_drop)
        h3 = self.network[9](h3_linear)
        logits = self.network[10](h3)

        if return_activations:
            return logits, {"input": x, "h1": h1, "h2": h2, "h3": h3}
        return logits


@st.cache_resource(show_spinner=False)
def load_model(checkpoint_path: str):
    path = Path(checkpoint_path)
    if not path.exists():
        return None, f"Checkpoint not found: {path}"

    try:
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            checkpoint = torch.load(path, map_location="cpu")

        required = {
            "model_state_dict", "class_names", "feature_columns",
            "feature_mean", "feature_std", "reference_distance",
        }
        missing = required.difference(checkpoint.keys())
        if missing:
            raise ValueError(f"Checkpoint is missing: {sorted(missing)}")

        classes = [clean_label(x) for x in checkpoint["class_names"]]
        features = list(checkpoint["feature_columns"])
        if len(classes) != 37 or len(features) != 42:
            raise ValueError(f"Expected 37 classes and 42 features, got {len(classes)} and {len(features)}")

        model = PSLMLP(42, 37)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        parameter_count = sum(p.numel() for p in model.parameters())
        if parameter_count != 17445:
            raise ValueError(f"Expected 17,445 parameters, found {parameter_count}")

        mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32).reshape(-1)
        std = np.asarray(checkpoint["feature_std"], dtype=np.float32).reshape(-1)
        std[std < 1e-6] = 1.0
        if mean.shape != (42,) or std.shape != (42,):
            raise ValueError("The scaler must contain 42 mean and 42 standard-deviation values")

        return {
            "model": model,
            "class_names": classes,
            "feature_columns": features,
            "mean": mean,
            "std": std,
            "reference_distance": float(checkpoint["reference_distance"]),
            "parameter_count": parameter_count,
            "checkpoint_path": str(path),
        }, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def find_checkpoint() -> Optional[Path]:
    for candidate in CHECKPOINT_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def load_label_map() -> dict[str, str]:
    mapping = TRANSLITERATION.copy()
    label_map_path = APP_ROOT / "label_map.json"
    if label_map_path.exists():
        try:
            supplied = json.loads(label_map_path.read_text(encoding="utf-8"))
            if isinstance(supplied, dict):
                for key, value in supplied.items():
                    mapping[clean_label(key)] = str(value)
        except Exception as exc:
            st.warning(f"Could not read label_map.json: {exc}")
    return mapping


# =============================================================================
# MEDIAPIPE TASKS — IMAGE INPUT
# =============================================================================

@st.cache_resource(show_spinner=False)
def ensure_hand_task(task_path: str) -> tuple[bool, str]:
    path = Path(task_path)
    if path.exists() and path.stat().st_size > 1_000_000:
        return True, str(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HAND_TASK_URL, path)
        if path.stat().st_size < 1_000_000:
            raise RuntimeError("Downloaded hand_landmarker.task is unexpectedly small")
        return True, str(path)
    except Exception as exc:
        return False, f"Could not download MediaPipe hand model: {exc}"


@st.cache_resource(show_spinner=False)
def get_hand_landmarker(task_path: str):
    if mp is None or mp_python is None or mp_vision is None:
        raise RuntimeError(f"MediaPipe Tasks is unavailable: {MEDIAPIPE_ERROR}")

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=task_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def select_right_hand(result):
    if not result.hand_landmarks:
        return None, "No hand detected"
    for index, categories in enumerate(result.handedness or []):
        if categories:
            name = getattr(categories[0], "category_name", "Unknown")
            if str(name).lower() == "right":
                return result.hand_landmarks[index], "Right"
    first_name = "Unknown"
    if result.handedness and result.handedness[0]:
        first_name = getattr(result.handedness[0][0], "category_name", "Unknown")
    return result.hand_landmarks[0], str(first_name)


def draw_skeleton(image_bgr: np.ndarray, landmarks: list) -> np.ndarray:
    output = image_bgr.copy()
    height, width = output.shape[:2]
    points = [
        (int(np.clip(p.x * width, 0, width - 1)), int(np.clip(p.y * height, 0, height - 1)))
        for p in landmarks
    ]
    cyan_bgr = (196, 169, 63)   # #3fa9c4
    amber_bgr = (48, 138, 240)  # #f08a30
    for a, b in HAND_CONNECTIONS:
        cv2.line(output, points[a], points[b], cyan_bgr, 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(output, point, 4, amber_bgr, -1, cv2.LINE_AA)
        cv2.circle(output, point, 6, (10, 10, 12), 1, cv2.LINE_AA)
    return output


def mediapipe_to_model_features(landmarks: list, width: int, height: int, reference_distance: float) -> np.ndarray:
    """Experimental MediaPipe -> OpenPose-like vector transformation.

    Feature order must match training: x1..x21 followed by y1..y21.
    Similar landmark count/order does not prove distributional equivalence.
    """
    coordinates = np.asarray(
        [[float(p.x) * width, float(p.y) * height] for p in landmarks],
        dtype=np.float32,
    )
    if coordinates.shape != (21, 2) or not np.isfinite(coordinates).all():
        raise ValueError("Expected 21 valid 2D hand landmarks")

    coordinates = coordinates - coordinates[0].copy()
    wrist_to_middle_mcp = float(np.linalg.norm(coordinates[9]))
    if wrist_to_middle_mcp < 1e-6:
        raise ValueError("Could not normalize this hand shape")

    coordinates *= float(reference_distance) / wrist_to_middle_mcp
    coordinates += np.array([150.0, 150.0], dtype=np.float32)
    vector = np.concatenate([coordinates[:, 0], coordinates[:, 1]]).astype(np.float32)
    if vector.shape != (42,) or not np.isfinite(vector).all():
        raise ValueError("Could not create the 42 input features")
    return vector


def analyze_image(image_bytes: bytes, bundle: Optional[dict], mirror: bool, experimental: bool) -> dict:
    started = time.perf_counter()
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("The selected image could not be opened")
    if mirror:
        frame = cv2.flip(frame, 1)

    ok, task_result = ensure_hand_task(str(HAND_TASK_PATH))
    if not ok:
        raise RuntimeError(task_result)

    landmarker = get_hand_landmarker(task_result)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    detection = landmarker.detect(mp_image)
    landmarks, handedness = select_right_hand(detection)

    result = {
        "annotated": frame,
        "detected": landmarks is not None,
        "handedness": handedness,
        "prediction": None,
        "confidence": None,
        "probabilities": None,
        "activations": None,
        "feature_info": None,
        "latency_ms": (time.perf_counter() - started) * 1000.0,
        "warning": None,
    }

    if landmarks is None:
        return result

    result["annotated"] = draw_skeleton(frame, landmarks)
    if handedness.lower() == "left":
        result["warning"] = "MediaPipe marked this as a left hand. The saved model was trained on right-hand samples. Try mirroring the input or use a right hand."
        return result

    if bundle is None:
        result["warning"] = "Model weights are not loaded. Hand landmarks were found, but no prediction was made."
        return result
    if not experimental:
        result["warning"] = "Turn on the experimental feature bridge to test the saved model with MediaPipe landmarks."
        return result

    height, width = frame.shape[:2]
    raw_features = mediapipe_to_model_features(
        landmarks, width, height, bundle["reference_distance"]
    )
    standardized = (raw_features - bundle["mean"]) / bundle["std"]
    if not np.isfinite(standardized).all():
        raise ValueError("Standardized model inputs contain invalid numbers")

    tensor = torch.from_numpy(standardized).float().unsqueeze(0)
    model = bundle["model"]
    model.eval()
    with torch.inference_mode():
        logits, activations = model(tensor, return_activations=True)
        probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    winner = int(np.argmax(probabilities))
    z_abs = np.abs(standardized)
    result.update({
        "prediction": bundle["class_names"][winner],
        "confidence": float(probabilities[winner]),
        "probabilities": probabilities,
        "activations": {
            key: value.squeeze(0).cpu().numpy().astype(np.float32)
            for key, value in activations.items()
        },
        "feature_info": {
            "count": int(standardized.size),
            "minimum": float(standardized.min()),
            "maximum": float(standardized.max()),
            "within_three_std": float(np.mean(z_abs <= 3.0)),
            "finite": bool(np.isfinite(standardized).all()),
        },
    })
    result["latency_ms"] = (time.perf_counter() - started) * 1000.0
    return result


# =============================================================================
# NEURAL NETWORK VISUALIZER — REAL ACTIVATIONS + REAL WEIGHTS
# =============================================================================

INPUT_SHOW = 12
H1_SHOW = 18
H2_SHOW = 14
H3_SHOW = 10
OUTPUT_SHOW = 17


def evenly_spaced_indices(total: int, count: int) -> list[int]:
    return np.linspace(0, total - 1, min(total, count), dtype=int).tolist()


def make_network_payload(bundle: Optional[dict], analysis: Optional[dict]) -> dict:
    """Create a compact but truthful view of sampled real model neurons."""
    if bundle is None or analysis is None or analysis.get("activations") is None:
        rng = np.random.default_rng(23)
        return {
            "demo": True,
            "labels": DEFAULT_CLASSES,
            "input": rng.normal(0, .25, INPUT_SHOW).tolist(),
            "h1": np.maximum(rng.normal(.35, .20, H1_SHOW), 0).tolist(),
            "h2": np.maximum(rng.normal(.32, .18, H2_SHOW), 0).tolist(),
            "h3": np.maximum(rng.normal(.28, .16, H3_SHOW), 0).tolist(),
            "output": (np.ones(OUTPUT_SHOW) / OUTPUT_SHOW).tolist(),
            "winner_slot": -1,
            "active": ["—", "—", "—"],
            "weight_matrices": None,
            "output_labels": [],
        }

    model = bundle["model"]
    activations = analysis["activations"]
    probabilities = np.asarray(analysis["probabilities"], dtype=np.float32)
    winner = int(np.argmax(probabilities))

    input_idx = evenly_spaced_indices(42, INPUT_SHOW)
    h1_idx = evenly_spaced_indices(128, H1_SHOW)
    h2_idx = evenly_spaced_indices(64, H2_SHOW)
    h3_idx = evenly_spaced_indices(32, H3_SHOW)

    # Always include the winning output in the visible output sample.
    output_idx = evenly_spaced_indices(37, OUTPUT_SHOW)
    if winner not in output_idx:
        output_idx[-1] = winner
    output_idx = sorted(set(output_idx))
    while len(output_idx) < OUTPUT_SHOW:
        candidate = next(i for i in range(37) if i not in output_idx)
        output_idx.append(candidate)
    output_idx = sorted(output_idx[:OUTPUT_SHOW])
    winner_slot = output_idx.index(winner)

    w1 = model.network[0].weight.detach().cpu().numpy()[np.ix_(h1_idx, input_idx)]
    w2 = model.network[4].weight.detach().cpu().numpy()[np.ix_(h2_idx, h1_idx)]
    w3 = model.network[8].weight.detach().cpu().numpy()[np.ix_(h3_idx, h2_idx)]
    w4 = model.network[10].weight.detach().cpu().numpy()[np.ix_(output_idx, h3_idx)]

    output_labels = [bundle["class_names"][i] for i in output_idx]
    active = [
        f"{int(np.count_nonzero(activations['h1'] > 0))} / 128",
        f"{int(np.count_nonzero(activations['h2'] > 0))} / 64",
        f"{int(np.count_nonzero(activations['h3'] > 0))} / 32",
    ]

    return {
        "demo": False,
        "labels": bundle["class_names"],
        "input": np.asarray(activations["input"], dtype=np.float32)[input_idx].tolist(),
        "h1": np.asarray(activations["h1"], dtype=np.float32)[h1_idx].tolist(),
        "h2": np.asarray(activations["h2"], dtype=np.float32)[h2_idx].tolist(),
        "h3": np.asarray(activations["h3"], dtype=np.float32)[h3_idx].tolist(),
        "output": probabilities[output_idx].tolist(),
        "winner_slot": winner_slot,
        "active": active,
        "weight_matrices": [w1.tolist(), w2.tolist(), w3.tolist(), w4.tolist()],
        "output_labels": output_labels,
    }


def network_html(payload: dict) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    template = r'''<!doctype html>
<html><head><meta charset="utf-8">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Noto+Nastaliq+Urdu:wght@400;500&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}html,body{margin:0;padding:0;background:#0c0c0f;color:#f2f2f0;font-family:'IBM Plex Mono',monospace;overflow:hidden}
.viz-shell{width:100%;border:1px solid #1e1e24;background:#0b0b0e}
.viz-top{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:11px 13px;border-bottom:1px solid #1e1e24;min-height:39px}
.viz-title{font-size:9px;letter-spacing:.15em;color:#8e8e98;text-transform:uppercase}
.viz-badge{font-size:8px;letter-spacing:.12em;padding:5px 7px;border:1px solid #2b2b34;color:#f08a30;white-space:nowrap}
.layers{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:5px;padding:11px 9px 8px;border-bottom:1px solid #1e1e24}
.layer{min-width:0;text-align:center;padding:7px 2px;background:#09090c;border:1px solid #1e1e24;line-height:1.45}
.layer b{display:block;font-size:8px;color:#f2f2f0;letter-spacing:.025em;font-weight:500;white-space:normal}
.layer span{display:block;font-size:8px;color:#8e8e98;margin-top:2px}
.layer.hot{border-color:#75441f;background:#17100a}.layer.hot b{color:#ff9f43}
.canvas-wrap{padding:5px 8px 0;position:relative}
canvas{width:100%;height:330px;display:block}
.viz-foot{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;padding:8px 12px 10px;border-top:1px solid #1e1e24;color:#777782;font-size:8px;letter-spacing:.06em}
.legend{display:flex;gap:12px;flex-wrap:wrap}.legend i{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:4px}
@media(max-width:580px){canvas{height:290px}.layer b,.layer span{font-size:7px}.viz-top{padding:9px}}
</style></head><body>
<div class="viz-shell">
 <div class="viz-top"><div class="viz-title">How the AI processes a hand sign</div><div class="viz-badge" id="modeBadge">DEMO VIEW</div></div>
 <div class="layers">
  <div class="layer"><b>INPUT</b><span>42 values</span></div>
  <div class="layer"><b>HIDDEN 1</b><span>128 neurons</span></div>
  <div class="layer"><b>HIDDEN 2</b><span>64 neurons</span></div>
  <div class="layer"><b>HIDDEN 3</b><span>32 neurons</span></div>
  <div class="layer hot"><b>OUTPUT</b><span>37 letters</span></div>
 </div>
 <div class="canvas-wrap"><canvas id="networkCanvas"></canvas></div>
 <div class="viz-foot"><div id="activeText">Example network activity · no prediction in demo</div><div class="legend"><span><i style="background:#f08a30"></i>Active / positive</span><span><i style="background:#3fa9c4"></i>Low / negative</span></div></div>
</div>
<script>
const D=__PAYLOAD__;
const canvas=document.getElementById('networkCanvas');
const ctx=canvas.getContext('2d');
const C={amber:'#f08a30',glow:'#ff9f43',cyan:'#3fa9c4',text:'#f2f2f0',muted:'#777782'};
const layerData=[D.input,D.h1,D.h2,D.h3,D.output];
const X=[.045,.265,.485,.705,.94];
const counts=layerData.map(a=>a.length);
const activeText=document.getElementById('activeText');
document.getElementById('modeBadge').textContent=D.demo?'DEMO VIEW · SAMPLE ANIMATION':'LIVE · REAL MODEL VALUES';
if(!D.demo){activeText.textContent='Active neurons: '+D.active.join('   ·   ')+'   ·   representative nodes shown';}
function nodePos(layer,i,w,h){const n=counts[layer],pad=15;const ratio=n<=1?.5:i/(n-1);return{x:X[layer]*w,y:pad+ratio*(h-2*pad)};}
function maxAbs(mat){if(!mat)return 1;let m=0;for(const row of mat)for(const v of row)m=Math.max(m,Math.abs(v));return m||1;}
function drawEdges(layer,t,w,h){
 const mat=D.weight_matrices?D.weight_matrices[layer]:null;
 const src=layerData[layer],dst=layerData[layer+1];
 const maxW=maxAbs(mat);
 for(let j=0;j<src.length;j++){
  for(let k=0;k<dst.length;k++){
   let weight=mat?mat[k][j]:Math.sin((j+1)*13+(k+2)*7)*.55;
   const strength=Math.min(1,Math.abs(weight)/maxW);
   const destinationMagnitude=Math.min(1,Math.abs(dst[k]||0)/(Math.max(.0001,...dst.map(v=>Math.abs(v)))));
   const p1=nodePos(layer,j,w,h),p2=nodePos(layer+1,k,w,h);
   const color=weight>=0?C.amber:C.cyan;
   const pulse=.78+.22*Math.sin(t*.0017+(j+k)*.17);
   const bend=(p2.x-p1.x)*.42;
   ctx.beginPath();ctx.moveTo(p1.x,p1.y);
   ctx.bezierCurveTo(p1.x+bend,p1.y,p2.x-bend,p2.y,p2.x,p2.y);
   ctx.strokeStyle=color;
   ctx.globalAlpha=(.035+.17*strength+.10*destinationMagnitude)*pulse;
   ctx.lineWidth=.35+.65*strength;
   ctx.stroke();
  }
 }
 ctx.globalAlpha=1;
}
function drawNodes(layer,t,w,h){
 const values=layerData[layer];
 const maximum=Math.max(.0001,...values.map(v=>Math.abs(v)));
 values.forEach((value,i)=>{
  const p=nodePos(layer,i,w,h);
  const magnitude=Math.min(1,Math.abs(value)/maximum);
  const winning=(layer===4&&i===D.winner_slot);
  const active=(layer===4)?winning:(value>0.00001);
  const color=active?C.amber:C.cyan;
  const radius=(layer===0?2.5:layer===4?2.7:3.0)+magnitude*1.4;
  const pulse=active?.76+.24*Math.sin(t*.003+i*.5):1;
  if(winning){ctx.beginPath();ctx.arc(p.x,p.y,radius+5,0,Math.PI*2);ctx.strokeStyle=C.glow;ctx.globalAlpha=.34*pulse;ctx.lineWidth=1;ctx.stroke();}
  ctx.beginPath();ctx.arc(p.x,p.y,radius,0,Math.PI*2);
  ctx.fillStyle=color;ctx.globalAlpha=(active?.94:.40)*pulse;ctx.fill();ctx.globalAlpha=1;
  if(layer===4&&winning){ctx.fillStyle=C.glow;ctx.font="10px 'IBM Plex Mono',monospace";ctx.textAlign='right';ctx.fillText('WIN',p.x-8,p.y+3);}
 });
}
function drawFlow(t){
 const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
 if(!w||!h)return;
 const W=Math.floor(w*dpr),H=Math.floor(h*dpr);
 if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H;}
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
 // Soft horizontal guide lines separate the five stages.
 for(let i=0;i<5;i++){
  const x=X[i]*w;ctx.beginPath();ctx.moveTo(x,5);ctx.lineTo(x,h-5);
  ctx.strokeStyle='#17171d';ctx.lineWidth=1;ctx.setLineDash([2,7]);ctx.stroke();ctx.setLineDash([]);
 }
 for(let l=0;l<4;l++)drawEdges(l,t,w,h);
 for(let l=0;l<5;l++)drawNodes(l,t,w,h);
 requestAnimationFrame(drawFlow);
}
requestAnimationFrame(drawFlow);
</script></body></html>'''
    return template.replace("__PAYLOAD__", data)


# =============================================================================
# UI HELPERS
# =============================================================================

def section_header(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="x-section-head"><div class="x-section-title">{html_escape(title)}</div>'
        f'<div class="x-section-sub">{html_escape(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def stat_html(value: str, label: str) -> str:
    return (
        f'<div class="x-stat"><div class="x-stat-value">{html_escape(value)}</div>'
        f'<div class="x-stat-label">{html_escape(label)}</div></div>'
    )


def probabilities_html(class_names: list[str], probabilities: np.ndarray, names: dict[str, str], limit: int = 7) -> str:
    order = np.argsort(probabilities)[::-1][:limit]
    rows = []
    for rank, class_index in enumerate(order):
        character = clean_label(class_names[int(class_index)])
        probability = float(probabilities[int(class_index)])
        fill_class = "first" if rank == 0 else ""
        rows.append(
            '<div class="x-prob">'
            f'<span class="x-prob-rank">{rank + 1:02d}</span>'
            f'<span class="x-prob-char">{html_escape(character)}</span>'
            f'<div class="x-prob-track"><div class="x-prob-fill {fill_class}" style="width:{max(.4, probability * 100):.2f}%"></div></div>'
            f'<span class="x-prob-pct">{probability * 100:.1f}%</span>'
            '</div>'
        )
    return "".join(rows)


def weight_heatmap_html(bundle: Optional[dict]) -> str:
    if bundle is None:
        return '<div class="x-note">Load the trained checkpoint to see its real output-layer weights.</div>'
    weights = bundle["model"].network[10].weight.detach().cpu().numpy()
    max_abs = float(np.max(np.abs(weights))) or 1.0
    cells = []
    for row in weights:
        for value in row:
            normalized = float(np.clip(value / max_abs, -1, 1))
            if normalized >= 0:
                alpha = .12 + .78 * normalized
                color = f"rgba(240,138,48,{alpha:.3f})"
            else:
                alpha = .12 + .78 * abs(normalized)
                color = f"rgba(63,169,196,{alpha:.3f})"
            cells.append(f'<span style="background:{color}"></span>')
    return (
        '<div style="display:grid;grid-template-columns:repeat(32,minmax(0,1fr));gap:2px;'
        'padding:8px;background:#09090d;border:1px solid #1e1e24">'
        + "".join(cells)
        + '</div><div class="x-note" style="margin-top:.5rem">37 output letters × 32 incoming connections · amber positive · cyan negative</div>'
    )


def show_analysis_image(analysis: Optional[dict]) -> None:
    if not analysis or analysis.get("annotated") is None:
        st.markdown(
            '<div class="x-empty-camera"><div><div class="x-empty-icon">⌁</div>'
            '<div class="x-smallcaps">Waiting for a hand photo</div>'
            '<div class="x-note" style="margin-top:.55rem">Take a photo or upload an image.<br>We will draw the hand points here.</div></div></div>',
            unsafe_allow_html=True,
        )
        return
    rgb = cv2.cvtColor(analysis["annotated"], cv2.COLOR_BGR2RGB)
    st.image(rgb, use_container_width=True)


# =============================================================================
# SESSION STATE AND CHECKPOINT
# =============================================================================

for key, initial in {
    "analysis": None,
    "prediction_history": [],
    "test_log": [],
    "show_mistake": False,
    "last_input_hash": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = initial

checkpoint_path = find_checkpoint()
if checkpoint_path is not None:
    bundle, checkpoint_error = load_model(str(checkpoint_path))
else:
    bundle, checkpoint_error = None, "No .pth checkpoint was found in the expected Kaggle paths."

# Optional manual checkpoint upload from sidebar.
with st.sidebar:
    st.markdown("### Model files")
    st.caption("Upload the trained PyTorch checkpoint if it is not already in /kaggle/working.")
    uploaded_checkpoint = st.file_uploader("Checkpoint (.pt / .pth)", type=["pt", "pth"], key="xigner_checkpoint")
    st.caption("Optional: place label_map.json beside app.py to customize the English names.")

if uploaded_checkpoint is not None:
    import hashlib
    checkpoint_hash = hashlib.sha256(uploaded_checkpoint.getvalue()).hexdigest()[:16]
    temp_checkpoint = Path("/tmp") / f"xigner_{checkpoint_hash}.pth"
    temp_checkpoint.write_bytes(uploaded_checkpoint.getvalue())
    bundle, checkpoint_error = load_model(str(temp_checkpoint))

DISPLAY_NAMES = load_label_map()
classes = bundle["class_names"] if bundle else DEFAULT_CLASSES


# =============================================================================
# HEADER
# =============================================================================

if bundle:
    status_markup = '<span class="x-status"><i class="x-dot"></i>Model Ready</span>'
    model_line = f"Model file: {html_escape(Path(bundle['checkpoint_path']).name)} · 37 letters · CPU inference"
else:
    status_markup = '<span class="x-status"><i class="x-dot demo"></i>Demo Mode</span>'
    model_line = "Network animation is active · real predictions need the trained checkpoint"

st.markdown(
    f'<div class="x-header">'
    f'<div><div class="x-brand"><span class="x-mark">X</span>igner</div>'
    f'<div class="x-subtitle">Pakistan Sign Language · Real-Time Hand Sign Recognition<br>'
    f'NEURAL NETWORK / 42 → 128 → 64 → 32 → 37 · ADAMW · 17,445 PARAMETERS</div></div>'
    f'<div class="x-header-right">{status_markup}<div class="x-kicker">37 Urdu alphabet signs</div></div>'
    f'</div>',
    unsafe_allow_html=True,
)
st.markdown(f'<div class="x-note" style="margin:-.15rem 0 .7rem">{model_line}</div>', unsafe_allow_html=True)
if not bundle:
    st.warning(f"Demo Mode: {checkpoint_error} The app still opens, but it will not invent a sign prediction.")

home_tab, learn_tab, test_tab = st.tabs([
    "01  Live Translator",
    "02  How Xigner Thinks (MLP)",
    "03  Check Accuracy",
])


# =============================================================================
# TAB 1 — LIVE TRANSLATOR
# =============================================================================

with home_tab:
    st.markdown(
        '<div class="x-smallcaps" style="margin:.9rem 0 1rem">Show a hand sign · let the model read the points · see the result</div>',
        unsafe_allow_html=True,
    )

    left, center, right = st.columns([1.00, 1.42, 1.02], gap="large")
    analysis = st.session_state.analysis

    # LEFT COLUMN: CAMERA / INPUT
    with left:
        section_header("1. Show Your Hand", "PHOTO INPUT")
        camera_photo = st.camera_input(
            "Take a picture of your hand",
            key="xigner_camera",
            resolution="720p",
            label_visibility="visible",
        )
        uploaded_photo = st.file_uploader(
            "Or upload an image",
            type=["png", "jpg", "jpeg", "webp"],
            key="xigner_upload",
            help="Use a clear photo showing one full right hand.",
        )
        source = camera_photo if camera_photo is not None else uploaded_photo
        mirror = st.checkbox(
            "Mirror the camera image",
            value=True,
            help="Keep this on for a selfie-style camera. Turn it off for a normal uploaded photo.",
        )
        experimental_bridge = st.checkbox(
            "Allow experimental model test",
            value=False,
            help="The model was trained with OpenPose landmarks. MediaPipe input has not yet been proven equivalent.",
        )
        analyze_clicked = st.button(
            "Analyze Hand Sign",
            use_container_width=True,
            type="primary",
            disabled=source is None,
            key="xigner_analyze",
        )
        clear_clicked = st.button(
            "Clear Photo / Result",
            use_container_width=True,
            key="xigner_clear",
        )

        if clear_clicked:
            st.session_state.analysis = None
            st.session_state.last_input_hash = None
            st.rerun()

        if analyze_clicked and source is not None:
            try:
                with st.spinner("Finding the hand points and checking the sign..."):
                    image_bytes = source.getvalue()
                    import hashlib
                    source_hash = hashlib.sha256(image_bytes).hexdigest()
                    new_analysis = analyze_image(
                        image_bytes=image_bytes,
                        bundle=bundle,
                        mirror=mirror,
                        experimental=experimental_bridge,
                    )
                    new_analysis["source_hash"] = source_hash
                    st.session_state.analysis = new_analysis
                    st.session_state.last_input_hash = source_hash
                    analysis = new_analysis
            except Exception as exc:
                st.error(f"Could not analyze this image: {type(exc).__name__}: {exc}")
                analysis = None

        show_analysis_image(analysis)
        if analysis is not None:
            if analysis.get("detected"):
                st.markdown('<div class="x-good" style="margin-top:.7rem">Hand found · 21 points are shown as amber joints and cyan lines.</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="x-note" style="margin-top:.45rem">Hand side reported by MediaPipe: {html_escape(analysis.get("handedness", "Unknown"))}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="x-warn" style="margin-top:.7rem">No hand found. Move the full hand into the frame and try another photo.</div>', unsafe_allow_html=True)
            if analysis.get("warning"):
                st.markdown(f'<div class="x-warn" style="margin-top:.55rem">{html_escape(analysis["warning"])}</div>', unsafe_allow_html=True)

        with st.expander("OpenPose and MediaPipe Check", expanded=False):
            st.markdown(
                "**What the model learned:** 21 right-hand points from the OpenPose-based training table.\n\n"
                "**What this app detects:** 21 hand points from MediaPipe.\n\n"
                "**Feature order:** x1 to x21, followed by y1 to y21 (42 numbers).\n\n"
                "**First conversion:** move the wrist to the origin, scale using the wrist-to-middle-finger joint distance, then shift to the training coordinate center."
            )
            st.markdown(
                '<div class="x-warn">The two tools use similar hand-point layouts, but their values may differ. This live connection is experimental. A high offline score does not prove webcam accuracy.</div>',
                unsafe_allow_html=True,
            )
            if analysis and analysis.get("feature_info"):
                feature_info = analysis["feature_info"]
                st.write(f"Feature count: {feature_info['count']} / 42")
                st.write(f"Standardized range: {feature_info['minimum']:.2f} to {feature_info['maximum']:.2f}")
                st.write(f"Features within ±3 training standard deviations: {feature_info['within_three_std'] * 100:.1f}%")
                st.write("All 42 values are valid:", "Yes" if feature_info["finite"] else "No")
            else:
                st.caption("Analyze a hand photo to see the feature checks.")

    # CENTER COLUMN: NETWORK
    with center:
        section_header("2. AI Brain (Live Neural Network)", "HOW THE SIGNAL MOVES")
        architecture = (
            '<div class="x-arch-row">'
            '<div class="x-arch-step"><div class="x-arch-name">Input</div><div class="x-arch-size">42</div><div class="x-arch-arrow">Hand points</div></div>'
            '<div class="x-arch-step"><div class="x-arch-name">Hidden 1</div><div class="x-arch-size">128</div><div class="x-arch-arrow">ReLU</div></div>'
            '<div class="x-arch-step"><div class="x-arch-name">Hidden 2</div><div class="x-arch-size">64</div><div class="x-arch-arrow">ReLU</div></div>'
            '<div class="x-arch-step"><div class="x-arch-name">Hidden 3</div><div class="x-arch-size">32</div><div class="x-arch-arrow">ReLU</div></div>'
            '<div class="x-arch-step active"><div class="x-arch-name">Output</div><div class="x-arch-size">37</div><div class="x-arch-arrow">Urdu signs</div></div>'
            '</div>'
        )
        st.markdown(architecture, unsafe_allow_html=True)
        if analysis and analysis.get("activations") is not None:
            activation = analysis["activations"]
            active_text = (
                f"{int(np.count_nonzero(activation['h1'] > 0))} / 128 active  ·  "
                f"{int(np.count_nonzero(activation['h2'] > 0))} / 64 active  ·  "
                f"{int(np.count_nonzero(activation['h3'] > 0))} / 32 active"
            )
        else:
            active_text = "Waiting for a hand sign · demo motion only"
        st.markdown(f'<div class="x-note" style="margin:.15rem 0 .55rem">{html_escape(active_text)}</div>', unsafe_allow_html=True)
        payload = make_network_payload(bundle, analysis)
        components.html(network_html(payload), height=465, scrolling=False)
        st.markdown(
            '<div class="x-note" style="margin-top:.45rem">The canvas shows selected neurons so the network stays easy to read. Each layer heading shows the real number of neurons in the model.</div>',
            unsafe_allow_html=True,
        )

    # RIGHT COLUMN: RESULT
    with right:
        section_header("3. Result", "PREDICTED URDU LETTER")
        predicted = analysis.get("prediction") if analysis else None
        probabilities = analysis.get("probabilities") if analysis else None

        if predicted is not None and probabilities is not None:
            confidence = float(analysis["confidence"])
            transliteration = DISPLAY_NAMES.get(predicted, "PSL alphabet sign")
            st.markdown(f'<div class="x-urdu">{html_escape(predicted)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="x-translit">{html_escape(transliteration)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="x-confidence">{confidence * 100:.2f}%<div class="x-smallcaps" style="margin-top:.25rem">Model score · experimental input</div></div>', unsafe_allow_html=True)
            st.markdown('<div class="x-rule"></div>', unsafe_allow_html=True)
            section_header("Best matching signs", "TOP 7")
            st.markdown(probabilities_html(bundle["class_names"], probabilities, DISPLAY_NAMES, 7), unsafe_allow_html=True)
            if st.button("Add Letter to My Sequence", use_container_width=True, key="add_sequence"):
                if len(st.session_state.prediction_history) < 100:
                    st.session_state.prediction_history.append(predicted)
                    st.success("Letter added to your sequence.")
                else:
                    st.warning("Sequence is full. Clear it to continue.")
        else:
            st.markdown('<div class="x-urdu">—</div>', unsafe_allow_html=True)
            st.markdown('<div class="x-translit">No letter yet</div>', unsafe_allow_html=True)
            st.markdown('<div class="x-confidence">—<div class="x-smallcaps" style="margin-top:.25rem">Waiting for a hand photo</div></div>', unsafe_allow_html=True)
            st.markdown('<div class="x-rule"></div>', unsafe_allow_html=True)
            st.markdown('<div class="x-note">Take or upload a clear hand photo, then press <b>Analyze Hand Sign</b>. A result appears only when the checkpoint is loaded and experimental input is enabled.</div>', unsafe_allow_html=True)

        st.markdown('<div class="x-rule"></div>', unsafe_allow_html=True)
        section_header("Speed", "IMAGE SNAPSHOT")
        latency = float(analysis["latency_ms"]) if analysis else None
        if latency is not None:
            st.markdown(stat_html(f"{latency:.1f} ms", "Hand detection + prediction time"), unsafe_allow_html=True)
        else:
            st.markdown(stat_html("—", "Time per photo"), unsafe_allow_html=True)
        st.markdown('<div class="x-note" style="margin-top:.5rem">This is one-photo processing time, not continuous video FPS.</div>', unsafe_allow_html=True)

    # BOTTOM STRIP
    st.markdown('<div class="x-rule"></div>', unsafe_allow_html=True)
    base_col, weight_col, history_col = st.columns([1.05, 1.05, 1.0], gap="large")

    with base_col:
        section_header("Offline Model Results", "RANDOM-SPLIT TEST")
        metric_grid = (
            '<div style="display:grid;grid-template-columns:1fr 1fr;gap:.55rem">'
            + stat_html(BASELINE["accuracy"], "Test accuracy · 766 / 767")
            + stat_html(BASELINE["macro_f1"], "Macro F1")
            + stat_html(BASELINE["ece"], "Expected calibration error")
            + stat_html(BASELINE["brier"], "Brier score")
            + '</div>'
        )
        st.markdown(metric_grid, unsafe_allow_html=True)
        st.markdown('<div class="x-note" style="margin-top:.55rem">Offline benchmark only. It is not a claim of live camera accuracy.</div>', unsafe_allow_html=True)

    with weight_col:
        section_header("Output Layer Weights", "37 LETTERS × 32 INPUTS")
        st.markdown(weight_heatmap_html(bundle), unsafe_allow_html=True)

    with history_col:
        section_header("My Letter Sequence", "MANUAL CONFIRMATION")
        history = st.session_state.prediction_history
        if history:
            chips = "".join(f'<span class="x-history-chip">{html_escape(char)}</span>' for char in history)
            st.markdown(f'<div class="x-history">{chips}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="x-note" style="margin-top:.45rem">{len(history)} letter(s) added. This is a letter sequence, not full sentence translation.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="x-history"><span class="x-note">No letters added yet.</span></div>', unsafe_allow_html=True)
        if st.button("Clear My Sequence", use_container_width=True, key="clear_sequence"):
            st.session_state.prediction_history = []
            st.rerun()


# =============================================================================
# TAB 2 — SIMPLE MODEL EXPLANATION
# =============================================================================

with learn_tab:
    st.markdown('<div class="x-smallcaps" style="margin:.9rem 0 1rem">How Xigner turns hand points into one Urdu letter</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="x-panel"><div class="x-section-title">THE MODEL IN ONE LINE</div>'
        '<div style="font:500 clamp(1.2rem,3vw,2rem) var(--mono);color:#f08a30;margin:.7rem 0">42 → 128 → 64 → 32 → 37</div>'
        '<div class="x-note">42 hand numbers go in. The hidden layers learn hand patterns. 37 output scores choose the most likely Urdu letter.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div style="height:.85rem"></div>', unsafe_allow_html=True)

    cards = st.columns(5, gap="medium")
    card_data = [
        ("STEP 01", "Hand points", "MediaPipe finds 21 points on the hand. Every point has an X and Y position. 21 × 2 = 42 numbers."),
        ("STEP 02", "128 neurons", "The first layer looks for simple patterns, such as where fingers and joints are placed."),
        ("STEP 03", "64 neurons", "The second layer combines those small patterns to understand more of the hand shape."),
        ("STEP 04", "32 neurons", "The third layer makes a smaller, more useful summary before the final decision."),
        ("STEP 05", "37 letters", "The output layer gives one score to each Urdu alphabet sign. The highest score is the model's choice."),
    ]
    for column, (number, title, copy) in zip(cards, card_data):
        with column:
            st.markdown(
                f'<div class="x-step-card"><div class="x-step-number">{number}</div>'
                f'<div class="x-step-title">{html_escape(title)}</div>'
                f'<div class="x-step-copy">{html_escape(copy)}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="x-rule"></div>', unsafe_allow_html=True)
    expl_left, expl_right = st.columns([1.1, 1.0], gap="large")
    with expl_left:
        section_header("What happens inside the network", "SIMPLE ENGLISH")
        explain_rows = [
            ("ReLU", "Keeps positive signals and turns negative values into zero. This helps the network learn patterns that are not just straight-line relationships."),
            ("Batch Normalization", "Keeps the values inside the network on a steadier scale while training."),
            ("Dropout", "Temporarily switches off some neurons during training. This helps reduce memorizing the training examples."),
            ("Softmax", "Turns the 37 final scores into probabilities that add up to 100%."),
            ("AdamW", "Updates the model's weights after it checks how far its prediction was from the correct answer."),
        ]
        for title, copy in explain_rows:
            st.markdown(
                f'<div style="padding:.75rem 0;border-bottom:1px solid #1e1e24">'
                f'<div style="color:#f08a30;font:.70rem var(--mono);margin-bottom:.3rem">{html_escape(title)}</div>'
                f'<div class="x-note">{html_escape(copy)}</div></div>',
                unsafe_allow_html=True,
            )
    with expl_right:
        section_header("Model facts", "YOUR TRAINED CHECKPOINT")
        facts = [
            ("Model type", "Custom PyTorch MLP"),
            ("Input", "42 numbers · 21 hand points"),
            ("Hidden layers", "128 → 64 → 32 neurons"),
            ("Output", "37 Urdu letters"),
            ("Trainable parameters", "17,445"),
            ("Optimizer", "AdamW · learning rate 0.001"),
            ("Loss", "Cross Entropy"),
            ("Training split", "3,578 samples"),
            ("Validation split", "767 samples"),
            ("Test split", "767 samples"),
        ]
        for label, value in facts:
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;gap:1rem;padding:.55rem 0;border-bottom:1px solid #1e1e24">'
                f'<span class="x-note">{html_escape(label)}</span><span style="color:#f2f2f0;font:.65rem var(--mono);text-align:right">{html_escape(value)}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="x-rule"></div>', unsafe_allow_html=True)
    section_header("Your Offline Test Results", "RANDOM ROW-LEVEL TEST · 767 SAMPLES")
    st.markdown(
        '<div class="x-warn">These numbers come from the saved dataset test split. Some samples may be related rotated versions of the same original hand sign. These results are not yet a measure of performance on new people or live camera input.</div>',
        unsafe_allow_html=True,
    )
    metric_cols = st.columns(5, gap="small")
    metric_values = [
        ("99.87%", "Test accuracy"),
        ("99.90%", "Macro F1"),
        ("100.00%", "Top-3 accuracy"),
        ("0.001763", "ECE"),
        ("0.003319", "Brier score"),
    ]
    for column, (value, label) in zip(metric_cols, metric_values):
        with column:
            st.markdown(stat_html(value, label), unsafe_allow_html=True)
    st.markdown('<div class="x-rule"></div>', unsafe_allow_html=True)
    mistake_col, note_col = st.columns([.8, 1.4], gap="large")
    with mistake_col:
        st.markdown(
            '<div class="x-panel"><div class="x-section-title">ONE WRONG ANSWER</div>'
            '<div style="display:flex;align-items:center;justify-content:center;gap:1rem;padding:.8rem 0">'
            '<div style="text-align:center"><div style="font:2.7rem var(--urdu);color:#f2f2f0">ڈ</div><div class="x-smallcaps">Correct</div></div>'
            '<div style="color:#8e8e98">→</div>'
            '<div style="text-align:center"><div style="font:2.7rem var(--urdu);color:#f08a30">م</div><div class="x-smallcaps">Predicted</div></div>'
            '</div><div class="x-note" style="text-align:center">Model score for the wrong answer: 96.61%</div></div>',
            unsafe_allow_html=True,
        )
    with note_col:
        st.markdown(
            '<div class="x-note">The model got 766 of the 767 test samples right. It confused one <b>ڈ</b> sample with <b>م</b>. A confident score can still be wrong, so the app shows confidence as a model score, not a guarantee.</div>'
            '<div class="x-warn" style="margin-top:.8rem">Next research step: make a new split that keeps related augmented examples together, then test on people who were not part of training.</div>',
            unsafe_allow_html=True,
        )


# =============================================================================
# TAB 3 — TEST MODE
# =============================================================================

with test_tab:
    st.markdown('<div class="x-smallcaps" style="margin:.9rem 0 1rem">Check how well the model works on new hand photos</div>', unsafe_allow_html=True)
    section_header("Check Accuracy", "EXPECTED SIGN VS MODEL RESULT")
    st.markdown(
        '<div class="x-warn">This test log records your live photo experiments. Because the current MediaPipe-to-OpenPose feature bridge is experimental, do not mix these results with the 99.87% offline dataset benchmark.</div>',
        unsafe_allow_html=True,
    )

    test_left, test_right = st.columns([.9, 1.4], gap="large")
    with test_left:
        expected = st.selectbox(
            "Which sign are you showing?",
            options=classes,
            format_func=lambda label: f"{label}  ·  {DISPLAY_NAMES.get(label, 'Urdu sign')}",
            key="xigner_expected_label",
        )
        current = st.session_state.analysis
        current_prediction = current.get("prediction") if current else None
        if current_prediction is not None:
            st.markdown(f'<div class="x-note">Current model result: <span style="color:#f08a30">{html_escape(current_prediction)}</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="x-note">Go to Live Translator, capture a photo and analyze it first. Then return here to record the test.</div>', unsafe_allow_html=True)

        can_log = bool(bundle and current_prediction is not None)
        if st.button("Save This Test", use_container_width=True, disabled=not can_log, type="primary", key="save_test"):
            row = {
                "time_local": pd.Timestamp.now().isoformat(timespec="seconds"),
                "expected_sign": expected,
                "predicted_sign": current_prediction,
                "confidence_percent": round(float(current["confidence"]) * 100, 2),
                "correct": bool(expected == current_prediction),
                "input_type": "MediaPipe photo · experimental feature bridge",
            }
            st.session_state.test_log.append(row)
            st.success("Test saved.")

        if st.button("Clear Test Log", use_container_width=True, key="clear_test_log"):
            st.session_state.test_log = []
            st.rerun()

    with test_right:
        log_df = pd.DataFrame(st.session_state.test_log)
        if not log_df.empty:
            count = len(log_df)
            correct_count = int(log_df["correct"].sum())
            live_accuracy = correct_count / count * 100
            metric_cols = st.columns(3, gap="small")
            for column, value, label in zip(
                metric_cols,
                [f"{live_accuracy:.1f}%", f"{correct_count} / {count}", str(count)],
                ["Photo test accuracy", "Correct tests", "Total tests"],
            ):
                with column:
                    st.markdown(stat_html(value, label), unsafe_allow_html=True)
            st.dataframe(log_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Test Results (CSV)",
                data=log_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="xigner_psl_test_results.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.markdown(
                '<div class="x-empty-camera"><div><div class="x-smallcaps">No tests saved yet</div>'
                '<div class="x-note" style="margin-top:.5rem">For every test, choose the correct sign before checking the model result.</div></div></div>',
                unsafe_allow_html=True,
            )


# =============================================================================
# FOOTER
# =============================================================================

st.markdown(
    '<div class="x-footer">Xigner · Pakistan Sign Language Alphabet Recognition · Research Prototype<br>'
    'Static alphabet classification only · Not a full sentence translator · Offline benchmark is not live-camera accuracy</div>',
    unsafe_allow_html=True,
)
