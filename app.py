import glob
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import plotly.graph_objects as go
import py3DCal as p3d
from py3DCal import datasets, models
import streamlit as st
import torch

st.set_page_config(
    page_title="Vision-Based Tactile Sensor: 3D Mapping & Event Emulation",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
TARGET_SIZE = (240, 320)  # (height, width) for arrays; PIL resize uses (width, height)
DEFAULT_PX_PER_MM = 18.0


def _ensure_fallback_images() -> tuple[Path, Path]:
  """Ensure local fallback blank and pressed images exist so the UI always runs."""
  ASSETS_DIR.mkdir(parents=True, exist_ok=True)
  blank_path = ASSETS_DIR / "fallback_blank.png"
  pressed_path = ASSETS_DIR / "fallback_pressed.png"

  if not blank_path.exists():
    h, w = TARGET_SIZE
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    blank = np.stack(
        [
            np.clip(95 + 20 * np.sin(x / 55.0), 0, 255),
            np.clip(115 + 18 * np.cos(y / 45.0), 0, 255),
            np.clip(135 + 15 * np.sin((x + y) / 70.0), 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    Image.fromarray(blank).save(blank_path)

  if not pressed_path.exists():
    img = Image.open(blank_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    cx, cy = img.width // 2, img.height // 2
    for radius, color in [
        (56, (150, 145, 165)),
        (38, (185, 175, 195)),
        (20, (220, 210, 225)),
    ]:
      draw.ellipse(
          (cx - radius, cy - radius, cx + radius, cy + radius),
          fill=color,
      )
    img.save(pressed_path)

  return blank_path, pressed_path


def _load_digit_dataset_safe(root: str = "./data"):
  """Try local dataset first, then try downloading once without crashing startup."""
  for should_download in (False, True):
    try:
      return datasets.DIGIT(root=root, download=should_download)
    except Exception as exc:
      if should_download:
        st.warning(
            f"DIGIT dataset download unavailable ({exc}). Using local sample and"
            " uploaded images instead."
        )
  return None


def _load_touchnet_model(device: str):
  """Load pretrained TouchNet model safely across py3DCal versions/signatures."""
  candidates = [
      lambda: models.TouchNet(
          load_pretrained=True, sensor_type=p3d.SensorType.DIGIT, root="./data"
      ),
      lambda: models.TouchNet(
          load_pretrained=True, sensor_type=p3d.SensorType.DIGIT
      ),
      lambda: models.TouchNet(),
  ]
  last_err = None
  for build_fn in candidates:
    try:
      model = build_fn()
      if hasattr(model, "to"):
        model = model.to(device)
      if hasattr(model, "eval"):
        model.eval()
      return model
    except Exception as exc:
      last_err = exc
  raise RuntimeError(f"Failed to initialize TouchNet model: {last_err}")


@st.cache_resource
def load_digit_database_and_model():
  device = "cuda" if torch.cuda.is_available() else "cpu"
  px_per_mm = DEFAULT_PX_PER_MM
  ds = _load_digit_dataset_safe(root="./data")

  bg_library: dict[str, np.ndarray] = {}
  pil_w, pil_h = TARGET_SIZE[1], TARGET_SIZE[0]

  if ds is not None and getattr(ds, "dataset_path", None):
    ds_dir = Path(ds.dataset_path)
    meta_path = ds_dir / "annotations" / "metadata.json"
    blank_file = ds_dir / "blank_images" / "blank.png"

    if meta_path.exists():
      try:
        with meta_path.open("r", encoding="utf-8") as f:
          meta = json.load(f)
        if "px_per_mm" in meta and float(meta["px_per_mm"]) > 0:
          px_per_mm = float(meta["px_per_mm"])
      except Exception:
        pass

    if blank_file.exists():
      try:
        with Image.open(blank_file) as img:
          bg_library["DIGIT_Official_blank.png"] = np.array(
              img.convert("RGB").resize(
                  (pil_w, pil_h), Image.Resampling.LANCZOS
              ),
              dtype=np.uint8,
          )
      except Exception:
        pass

  pretrained = _load_touchnet_model(device)

  os.makedirs("bgs", exist_ok=True)
  if len(glob.glob("bgs/*.*")) < 3 and not Path("/tmp/.sparsh_attempted").exists():
    Path("/tmp/.sparsh_attempted").touch()
    try:
      subprocess.run(
          [
              "git",
              "clone",
              "--depth",
              "1",
              "https://github.com/facebookresearch/sparsh.git",
              "/tmp/sparsh",
          ],
          check=False,
          timeout=30,
      )
      script_path = Path("/tmp/sparsh/scripts/download_digitv1_dataset.sh")
      if script_path.exists():
        subprocess.run(
            (
                f"sed -i 's|path_dataset=.*|path_dataset=\"/tmp/sparsh_data\"|g'"
                f" {script_path} && bash {script_path}"
            ),
            shell=True,
            check=False,
            timeout=60,
        )
      for bg_p in sorted(
          glob.glob("/tmp/sparsh_data/digitv1/Object-Slide/bgs/*.*")
      ):
        shutil.copy(bg_p, f"bgs/{Path(bg_p).name}")
    except Exception:
      pass

  for p in sorted(glob.glob("bgs/**/*.*", recursive=True)):
    if p.lower().endswith((".png", ".jpg", ".jpeg")):
      try:
        with Image.open(p) as img:
          bg_library[Path(p).name] = np.array(
              img.convert("RGB").resize(
                  (pil_w, pil_h), Image.Resampling.LANCZOS
              ),
              dtype=np.uint8,
          )
      except Exception:
        pass

  fallback_blank, _ = _ensure_fallback_images()
  if not bg_library:
    with Image.open(fallback_blank) as img:
      bg_library["Fallback_blank.png"] = np.array(
          img.convert("RGB").resize((pil_w, pil_h), Image.Resampling.LANCZOS),
          dtype=np.uint8,
      )

  return ds, pretrained, device, bg_library, px_per_mm


def _extract_sample_paths(ds) -> tuple[Path, Path]:
  fallback_blank, fallback_pressed = _ensure_fallback_images()
  blank_out = fallback_blank
  pressed_out = fallback_pressed

  if ds is not None and len(ds) > 0:
    try:
      item = ds[0]
      if isinstance(item, dict):
        for key in ("blank_path", "blank"):
          val = item.get(key)
          if isinstance(val, (str, Path)) and Path(val).exists():
            blank_out = Path(val)
            break
        for key in ("image_path", "image", "rgb"):
          val = item.get(key)
          if isinstance(val, (str, Path)) and Path(val).exists():
            pressed_out = Path(val)
            break
    except Exception:
      pass

  return blank_out, pressed_out


def _save_image_to_temp(
    uploaded_file, fallback_path: Path, bg_array: np.ndarray | None = None
) -> Path:
  pil_w, pil_h = TARGET_SIZE[1], TARGET_SIZE[0]
  if uploaded_file is not None:
    pil_img = (
        Image.open(uploaded_file)
        .convert("RGB")
        .resize((pil_w, pil_h), Image.Resampling.LANCZOS)
    )
  elif bg_array is not None:
    pil_img = Image.fromarray(bg_array).resize(
        (pil_w, pil_h), Image.Resampling.LANCZOS
    )
  else:
    pil_img = (
        Image.open(fallback_path)
        .convert("RGB")
        .resize((pil_w, pil_h), Image.Resampling.LANCZOS)
    )

  tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
  pil_img.save(tmp.name)
  return Path(tmp.name)


def _predict_depth_mm(
    model, pressed_path: Path, blank_path: Path, px_per_mm: float
) -> np.ndarray:
  try:
    raw_depth = p3d.get_depthmap(
        model=model, image_path=str(pressed_path), blank_path=str(blank_path)
    )
  except TypeError:
    raw_depth = p3d.get_depthmap(model=model, image_path=str(pressed_path))

  if isinstance(raw_depth, torch.Tensor):
    depth_arr = raw_depth.detach().cpu().numpy()
  else:
    depth_arr = np.asarray(raw_depth)

  depth_arr = np.squeeze(depth_arr).astype(np.float32)
  if depth_arr.ndim != 2:
    depth_arr = np.zeros(TARGET_SIZE, dtype=np.float32)

  return np.maximum(0.0, depth_arr / max(px_per_mm, 1e-6))


def _analyze_contact(
    depth_mm: np.ndarray, px_per_mm: float, k_gel: float, noise_pct: float
) -> dict:
  max_depth = float(depth_mm.max()) if depth_mm.size else 0.0
  if max_depth <= 1e-6:
    return {
        "max_depth_mm": 0.0,
        "force_n": 0.0,
        "area_mm2": 0.0,
        "centroid_px": (0, 0),
        "shape_label": "No Contact",
    }

  mask = (depth_mm > max_depth * (noise_pct / 100.0)).astype(np.uint8) * 255
  active = mask > 0
  pixel_area_mm2 = (1.0 / max(px_per_mm, 1e-6)) ** 2

  area_mm2 = float(np.sum(active) * pixel_area_mm2)
  displaced_vol_mm3 = float(np.sum(depth_mm[active]) * pixel_area_mm2)
  force_n = float(k_gel * displaced_vol_mm3)

  moments = cv2.moments(mask)
  if moments["m00"] != 0:
    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
  else:
    cy, cx = [int(v) for v in np.unravel_index(np.argmax(depth_mm), depth_mm.shape)]

  mean_d = float(depth_mm[active].mean()) if np.any(active) else 1e-6
  sharpness = max_depth / (mean_d + 1e-6)
  if sharpness > 1.85:
    shape_label = "Sharp Tip / Cone"
  elif sharpness < 1.35:
    shape_label = "Flat / Blunt Surface"
  else:
    shape_label = "Sphere / Rounded Dome"

  return {
      "max_depth_mm": max_depth,
      "force_n": force_n,
      "area_mm2": area_mm2,
      "centroid_px": (cx, cy),
      "shape_label": shape_label,
  }


def _make_heatmap(
    depth_mm: np.ndarray, centroid_px: tuple[int, int]
) -> np.ndarray:
  norm = cv2.normalize(depth_mm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
  colored = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
  rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
  cx, cy = centroid_px
  cv2.drawMarker(rgb, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
  return rgb


def _make_3d_surface(depth_mm: np.ndarray, px_per_mm: float) -> go.Figure:
  step = 2 if max(depth_mm.shape) > 180 else 1
  z_sub = depth_mm[::step, ::step]
  h, w = z_sub.shape
  x_mm = np.arange(w) * step / max(px_per_mm, 1e-6)
  y_mm = np.arange(h) * step / max(px_per_mm, 1e-6)

  fig = go.Figure(
      data=[
          go.Surface(
              z=z_sub,
              x=x_mm,
              y=y_mm,
              colorscale="Viridis",
              colorbar=dict(title="Depth (mm)"),
          )
      ]
  )
  fig.update_layout(
      scene=dict(
          xaxis_title="X (mm)",
          yaxis_title="Y (mm)",
          zaxis_title="Depth (mm)",
      ),
      margin=dict(l=0, r=0, b=0, t=30),
      height=440,
  )
  return fig


st.title("Vision-Based Tactile Sensor: 3D Mapping & Event Emulation")

(
    ds,
    pretrained,
    device,
    bg_library,
    db_px_per_mm,
) = load_digit_database_and_model()
default_blank, default_pressed = _extract_sample_paths(ds)

with st.sidebar:
  st.header("Sensor Inputs & Calibration")
  st.caption(f"Compute device: `{device}`")
  pressed_upload = st.file_uploader(
      "Pressed Sensor Image", type=["png", "jpg", "jpeg"]
  )
  blank_upload = st.file_uploader(
      "Blank Reference Image (Optional)", type=["png", "jpg", "jpeg"]
  )
  bg_names = list(bg_library.keys())
  selected_bg = st.selectbox("Reference Blank Background", options=bg_names)
  px_per_mm = st.number_input(
      "Scale (pixels per mm)",
      min_value=1.0,
      max_value=200.0,
      value=float(db_px_per_mm),
      step=0.5,
  )
  k_gel = st.slider(
      "Gel Stiffness K (N/mm³)",
      min_value=0.05,
      max_value=2.0,
      value=0.45,
      step=0.05,
  )
  noise_pct = st.slider(
      "Noise Threshold (% of Max Depth)",
      min_value=5,
      max_value=60,
      value=20,
      step=5,
  )

pressed_path = _save_image_to_temp(pressed_upload, default_pressed)
blank_path = _save_image_to_temp(
    blank_upload, default_blank, bg_array=bg_library.get(selected_bg)
)

depth_mm = _predict_depth_mm(pretrained, pressed_path, blank_path, px_per_mm)
metrics = _analyze_contact(depth_mm, px_per_mm, k_gel, noise_pct)

tab_3d, tab_slip = st.tabs(
    ["3D Surface & Contact Analysis", "Emulated Event & Slip Frame"]
)

with tab_3d:
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Max Depth", f"{metrics['max_depth_mm']:.2f} mm")
  c2.metric("Estimated Force", f"{metrics['force_n']:.2f} N")
  c3.metric("Contact Area", f"{metrics['area_mm2']:.2f} mm²")
  c4.metric("Shape Estimate", metrics["shape_label"])

  left_col, right_col = st.columns([1, 1.3])
  with left_col:
    st.image(
        str(pressed_path), caption="Input Pressed Image", use_container_width=True
    )
    st.image(
        _make_heatmap(depth_mm, metrics["centroid_px"]),
        caption="Depth Map & Centroid",
        use_container_width=True,
    )
  with right_col:
    st.plotly_chart(
        _make_3d_surface(depth_mm, px_per_mm), use_container_width=True
    )

with tab_slip:
  next_upload = st.file_uploader(
      "Second Frame for Slip / Event Comparison (Optional)",
      type=["png", "jpg", "jpeg"],
  )
  if next_upload is not None:
    next_path = _save_image_to_temp(next_upload, pressed_path)
    next_depth_mm = _predict_depth_mm(
        pretrained, next_path, blank_path, px_per_mm
    )
    next_metrics = _analyze_contact(next_depth_mm, px_per_mm, k_gel, noise_pct)

    dx_mm = (
        next_metrics["centroid_px"][0] - metrics["centroid_px"][0]
    ) / max(px_per_mm, 1e-6)
    dy_mm = (
        next_metrics["centroid_px"][1] - metrics["centroid_px"][1]
    ) / max(px_per_mm, 1e-6)
    shift_mm = float(np.hypot(dx_mm, dy_mm))

    st.metric(
        "Centroid Shift",
        f"{shift_mm:.3f} mm",
        delta=f"dx={dx_mm:+.2f} mm, dy={dy_mm:+.2f} mm",
    )

    g1 = cv2.cvtColor(
        np.array(Image.open(pressed_path).convert("RGB")), cv2.COLOR_RGB2GRAY
    )
    g2 = cv2.cvtColor(
        np.array(Image.open(next_path).convert("RGB")), cv2.COLOR_RGB2GRAY
    )
    event_frame = np.zeros((g1.shape[0], g1.shape[1], 3), dtype=np.uint8)
    diff = g2.astype(np.int16) - g1.astype(np.int16)
    event_frame[diff > 12] = [0, 220, 130]
    event_frame[diff < -12] = [235, 70, 70]
    st.image(
        event_frame,
        caption=(
            "Emulated Polarity Event Frame (Green = Increase, Red = Decrease)"
        ),
        use_container_width=True,
    )
  else:
    st.info(
        "Upload a second frame to compute centroid displacement and emulated"
        " event polarity."
    )
