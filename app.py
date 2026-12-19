import glob
import io
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import py3DCal as p3d
from py3DCal import datasets, models
import streamlit as st
import torch

st.set_page_config(page_title="Vision-Based Tactile Sensor", layout="wide")
st.title("Vision-Based Tactile Sensor: 3D Mapping & Event Emulation")

TARGET_SIZE = (240, 320)  # (height, width) expected by TouchNet / py3DCal
DEFAULT_PX_PER_MM = 18.0

HF_BASE_URL = (
    "https://huggingface.co/chocololololololoholic/tactile-touchnet-weights/"
    "resolve/main"
)
HF_WEIGHTS_URL = f"{HF_BASE_URL}/digit_pretrained_weights.pth"
HF_CALIB_URL = f"{HF_BASE_URL}/digit_calibration_data.tar.gz"

LOCAL_WEIGHTS_PATH = "./weights/digit_pretrained_weights.pth"
LOCAL_CALIB_ARCHIVE = "./data/digit_calibration_data.tar.gz"
LOCAL_DATA_DIR = "./data"


def _download_file(url: str, dest_path: str, label: str) -> str | None:
  """Download a file from Hugging Face if not already present locally."""
  if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
    return dest_path
  parent = os.path.dirname(dest_path)
  if parent:
    os.makedirs(parent, exist_ok=True)
  try:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=240) as resp:
      with open(dest_path, "wb") as f:
        shutil.copyfileobj(resp, f)
    return dest_path
  except Exception as exc:
    st.warning(f"Could not download {label} from Hugging Face ({exc}).")
    return None


def _ensure_calibration_data() -> tuple[str | None, str | None]:
  """Download and extract calibration data from Hugging Face if needed."""
  blank_matches = glob.glob(
      os.path.join(LOCAL_DATA_DIR, "**/blank_images/blank.png"), recursive=True
  )
  meta_matches = glob.glob(
      os.path.join(LOCAL_DATA_DIR, "**/annotations/metadata.json"),
      recursive=True,
  )
  if blank_matches and meta_matches:
    return blank_matches[0], meta_matches[0]

  archive_path = _download_file(
      HF_CALIB_URL, LOCAL_CALIB_ARCHIVE, "calibration data"
  )
  if archive_path and os.path.exists(archive_path):
    try:
      import tarfile

      with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=LOCAL_DATA_DIR)
    except Exception as exc:
      st.warning(f"Could not extract calibration data ({exc}).")

  blank_matches = glob.glob(
      os.path.join(LOCAL_DATA_DIR, "**/blank_images/blank.png"), recursive=True
  )
  meta_matches = glob.glob(
      os.path.join(LOCAL_DATA_DIR, "**/annotations/metadata.json"),
      recursive=True,
  )
  return (
      blank_matches[0] if blank_matches else None,
      meta_matches[0] if meta_matches else None,
  )


def _ensure_fallback_blank(blank_path: str) -> str:
  """Create a synthetic fallback blank image if no official blank exists."""
  parent_dir = os.path.dirname(blank_path)
  if parent_dir:
    os.makedirs(parent_dir, exist_ok=True)
  if not os.path.exists(blank_path):
    h, w = TARGET_SIZE
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    fallback = np.stack(
        [
            np.clip(95 + 20 * np.sin(x / 55.0), 0, 255),
            np.clip(115 + 18 * np.cos(y / 45.0), 0, 255),
            np.clip(135 + 15 * np.sin((x + y) / 70.0), 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    Image.fromarray(fallback).save(blank_path)
  return blank_path


def _load_touchnet(device: str):
  """Initialize TouchNet and load Hugging Face or local weights."""
  ckpt_path = _download_file(
      HF_WEIGHTS_URL, LOCAL_WEIGHTS_PATH, "TouchNet weights"
  )
  for build_fn in (
      lambda: models.TouchNet(
          load_pretrained=False,
          sensor_type=p3d.SensorType.DIGIT,
          root=LOCAL_DATA_DIR,
      ),
      lambda: models.TouchNet(
          load_pretrained=False, sensor_type=p3d.SensorType.DIGIT
      ),
      lambda: models.TouchNet(),
  ):
    try:
      model = build_fn()
      if ckpt_path and os.path.exists(ckpt_path) and hasattr(model, "load_state_dict"):
        state = torch.load(ckpt_path, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
          state = state["state_dict"]
        if isinstance(state, dict):
          model.load_state_dict(state, strict=False)
      if hasattr(model, "to"):
        model = model.to(device)
      if hasattr(model, "eval"):
        model.eval()
      return model
    except Exception:
      continue
  raise RuntimeError("Could not initialize TouchNet.")


def _resize_rgb(file_or_path, out_png_path: str | None = None) -> np.ndarray:
  """Resize image to TARGET_SIZE (width=320, height=240) as uint8 RGB."""
  pil_size = (TARGET_SIZE[1], TARGET_SIZE[0])
  with Image.open(file_or_path) as img:
    rgb = img.convert("RGB")
    if rgb.size != pil_size:
      rgb = rgb.resize(pil_size, Image.Resampling.LANCZOS)
    if out_png_path:
      rgb.save(out_png_path)
    return np.array(rgb, dtype=np.uint8)


@st.cache_resource
def load_digit_database_and_model():
  device = "cuda" if torch.cuda.is_available() else "cpu"
  fallback_blank = _ensure_fallback_blank("./data/blank_images/blank.png")
  db_blank_path = fallback_blank
  db_px_per_mm = DEFAULT_PX_PER_MM

  cand_blank, cand_meta = _ensure_calibration_data()
  if cand_blank and os.path.exists(cand_blank):
    db_blank_path = cand_blank
  if cand_meta and os.path.exists(cand_meta):
    try:
      with open(cand_meta, "r", encoding="utf-8") as f:
        meta = json.load(f)
      if "px_per_mm" in meta and float(meta["px_per_mm"]) > 0:
        db_px_per_mm = float(meta["px_per_mm"])
    except Exception:
      pass

  try:
    ds = datasets.DIGIT(root=LOCAL_DATA_DIR, download=False)
    if ds is not None and getattr(ds, "dataset_path", None):
      ds_blank = os.path.join(ds.dataset_path, "blank_images", "blank.png")
      ds_meta = os.path.join(ds.dataset_path, "annotations", "metadata.json")
      if os.path.exists(ds_blank):
        db_blank_path = ds_blank
      if os.path.exists(ds_meta):
        try:
          with open(ds_meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
          if "px_per_mm" in meta and float(meta["px_per_mm"]) > 0:
            db_px_per_mm = float(meta["px_per_mm"])
        except Exception:
          pass
  except Exception:
    pass

  pretrained = _load_touchnet(device)

  base_blanks: dict[str, np.ndarray] = {}
  if db_blank_path and os.path.exists(db_blank_path):
    try:
      base_blanks["DIGIT_Official_blank.png"] = _resize_rgb(db_blank_path)
    except Exception:
      pass
  if fallback_blank and os.path.exists(fallback_blank):
    try:
      base_blanks["Fallback_blank.png"] = _resize_rgb(fallback_blank)
    except Exception:
      pass

  return device, pretrained, db_blank_path, db_px_per_mm, base_blanks


def match_dataset_lighting(
    img_path: str, ref_blank_path: str, out_path: str
) -> str:
  """Match per-channel RGB mean and std to the reference blank."""
  img = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
  if ref_blank_path and os.path.exists(ref_blank_path):
    ref_raw = Image.open(ref_blank_path).convert("RGB")
    if ref_raw.size != (img.shape[1], img.shape[0]):
      ref_raw = ref_raw.resize(
          (img.shape[1], img.shape[0]), Image.Resampling.LANCZOS
      )
    ref = np.array(ref_raw, dtype=np.float32)
  else:
    ref = img.copy()

  matched = np.zeros_like(img)
  for c in range(3):
    img_mean, img_std = img[:, :, c].mean(), img[:, :, c].std() + 1e-6
    ref_mean, ref_std = ref[:, :, c].mean(), ref[:, :, c].std()
    matched[:, :, c] = (img[:, :, c] - img_mean) * (ref_std / img_std) + ref_mean
  matched = np.clip(matched, 0, 255).astype(np.uint8)
  Image.fromarray(matched).save(out_path)
  return out_path


def find_best_matching_blank(pressed_arr: np.ndarray, bg_library: dict):
  """Match against real blanks first; only fall back to Fallback_blank if none exist."""
  candidates = {
      k: v for k, v in bg_library.items() if k != "Fallback_blank.png"
  } or bg_library
  h, w, _ = pressed_arr.shape
  border_mask = np.ones((h, w), dtype=bool)
  border_mask[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)] = False
  p_border = pressed_arr[border_mask].astype(np.float32)
  p_mean = pressed_arr.astype(np.float32).mean(axis=(0, 1))

  best_name, best_arr, best_score = None, None, float("inf")
  for name, cand_arr in candidates.items():
    c_border = cand_arr[border_mask].astype(np.float32)
    c_mean = cand_arr.astype(np.float32).mean(axis=(0, 1))
    score = np.mean((p_border - c_border) ** 2) + 0.5 * np.mean(
        (p_mean - c_mean) ** 2
    )
    if score < best_score:
      best_score, best_name, best_arr = score, name, cand_arr

  rmse = np.sqrt(best_score)
  similarity_pct = max(0.0, min(100.0, 100.0 * (1.0 - rmse / 128.0)))
  return best_name, best_arr, similarity_pct


def align_to_reference(curr_rgb: np.ndarray, prev_rgb: np.ndarray) -> np.ndarray:
  curr_gray = cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
  prev_gray = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
  warp_matrix = np.eye(2, 3, dtype=np.float32)
  criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
  try:
    _, warp_matrix = cv2.findTransformECC(
        prev_gray, curr_gray, warp_matrix, cv2.MOTION_TRANSLATION, criteria
    )
    return cv2.warpAffine(
        curr_rgb,
        warp_matrix,
        (prev_rgb.shape[1], prev_rgb.shape[0]),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
  except cv2.error:
    return curr_rgb


def compute_emulated_event_frame(
    curr_rgb: np.ndarray,
    prev_rgb: np.ndarray,
    c_th: float = 0.075,
    eps: float = 1.0,
):
  aligned_curr = align_to_reference(curr_rgb, prev_rgb)
  I_curr = aligned_curr.astype(np.float32).mean(axis=2)
  I_prev = prev_rgb.astype(np.float32).mean(axis=2)
  log_I_curr = np.log(I_curr + eps)
  log_I_prev = np.log(I_prev + eps)
  delta_t = log_I_curr - log_I_prev
  delta_t -= np.median(delta_t)
  event_frame = np.full(
      (delta_t.shape[0], delta_t.shape[1], 3), 255, dtype=np.uint8
  )
  event_frame[delta_t > c_th] = [0, 0, 255]
  event_frame[delta_t < -c_th] = [255, 0, 0]
  return log_I_curr, log_I_prev, delta_t, event_frame


def get_centroid(mask_or_depth: np.ndarray, is_mask: bool = False):
  if not is_mask:
    contact_threshold = mask_or_depth.max() * 0.2
    binary_mask = (mask_or_depth > contact_threshold).astype(np.uint8) * 255
  else:
    binary_mask = mask_or_depth
  M = cv2.moments(binary_mask)
  if M["m00"] != 0:
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
  cy, cx = np.unravel_index(np.argmax(mask_or_depth), mask_or_depth.shape)
  return int(cx), int(cy)


def run_depthmap(model, press_path: str, blank_path: str, device: str):
  for fn in (
      lambda: p3d.get_depthmap(model, press_path, blank_path, device),
      lambda: p3d.get_depthmap(
          model=model, image_path=press_path, blank_image_path=blank_path
      ),
      lambda: p3d.get_depthmap(model=model, image_path=press_path),
  ):
    try:
      result = fn()
      if isinstance(result, torch.Tensor):
        result = result.detach().cpu().numpy()
      arr = np.squeeze(np.asarray(result, dtype=np.float32))
      if arr.ndim == 2:
        return arr
    except TypeError:
      continue
  return np.zeros(TARGET_SIZE, dtype=np.float32)


with st.spinner("Loading TouchNet model & DIGIT calibration data..."):
  device, pretrained, db_blank_path, db_px_per_mm, base_blanks = (
      load_digit_database_and_model()
  )

col1, col2 = st.columns(2)
with col1:
  pressed_files = st.file_uploader(
      "Choose one or more PRESSED photos (you can select multiple files):",
      type=["png", "jpg", "jpeg"],
      accept_multiple_files=True,
  )
with col2:
  blank_file = st.file_uploader(
      "Choose a BLANK photo (or leave empty to auto-match / use dataset blank):",
      type=["png", "jpg", "jpeg"],
  )

blank_tmp_raw = os.path.join(tempfile.gettempdir(), "colab_style_blank.png")
norm_blank_path = os.path.join(
    tempfile.gettempdir(), "colab_style_norm_blank.png"
)

bg_library = dict(base_blanks)
if blank_file is not None:
  user_blank_arr = _resize_rgb(blank_file, blank_tmp_raw)
  match_dataset_lighting(blank_tmp_raw, db_blank_path, norm_blank_path)
  bg_library[blank_file.name] = user_blank_arr
  custom_blank_mode = True
  custom_blank_label = f"Custom: {blank_file.name}"
else:
  user_blank_arr = None
  custom_blank_mode = False
  custom_blank_label = None

with st.expander(
    f"View Reference Blank Library ({len(bg_library)} blanks loaded)"
):
  if st.button("Reload Blank Library"):
    st.cache_resource.clear()
    st.rerun()
  cols = st.columns(3)
  for idx, (b_name, b_arr) in enumerate(bg_library.items()):
    with cols[idx % 3]:
      st.image(b_arr, caption=b_name, use_container_width=True)

ctrl1, ctrl2, ctrl3 = st.columns(3)
with ctrl1:
  c_th = st.slider("c_th:", 0.01, 0.20, 0.075, 0.005)
with ctrl2:
  cmap_choice = st.selectbox(
      "Colours", ["viridis", "magma", "inferno", "turbo"], index=0
  )
with ctrl3:
  px_per_mm = st.number_input(
      "Scale (pixels per mm)", value=db_px_per_mm, min_value=1.0, step=0.5
  )

if pressed_files:
  zip_buffer = io.BytesIO()
  with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
    for idx, p_file in enumerate(pressed_files):
      st.divider()
      raw_press_path = os.path.join(
          tempfile.gettempdir(), f"colab_press_{idx}.png"
      )
      norm_press_path = os.path.join(
          tempfile.gettempdir(), f"colab_norm_press_{idx}.png"
      )

      pressed_arr = _resize_rgb(p_file, raw_press_path)
      match_dataset_lighting(raw_press_path, db_blank_path, norm_press_path)

      if custom_blank_mode:
        blank_arr = user_blank_arr
        blank_label = custom_blank_label
        active_blank_for_depth = norm_blank_path
      else:
        matched_name, blank_arr, sim_pct = find_best_matching_blank(
            pressed_arr, bg_library
        )
        blank_label = f"Auto-Matched: {matched_name} ({sim_pct:.1f}% match)"
        matched_raw_path = os.path.join(
            tempfile.gettempdir(), f"matched_blank_{idx}.png"
        )
