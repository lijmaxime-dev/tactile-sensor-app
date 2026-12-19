import glob
import io
import json
import os
import shutil
import tarfile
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

TARGET_SIZE = (240, 320)  # (height, width) matching Colab target_size = (240, 320)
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
  """Download a file from Hugging Face if not already saved locally."""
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
  """Download and extract digit_calibration_data.tar.gz from Hugging Face."""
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
  """Create a local fallback blank PNG if the dataset blank is unavailable."""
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


def _load_digit_dataset_safe(root: str = LOCAL_DATA_DIR):
  """Try local dataset first without hitting Zenodo."""
  try:
    return datasets.DIGIT(root=root, download=False)
  except Exception:
    return None


def _try_load_local_checkpoint(model, device: str) -> bool:
  """Load Hugging Face or local TouchNet weights if available."""
  ckpt_file = _download_file(
      HF_WEIGHTS_URL, LOCAL_WEIGHTS_PATH, "TouchNet weights"
  )
  candidates = [
      ckpt_file,
      "./data/touchnet_digit.pth",
      "./data/touchnet_digit.pt",
      "./weights/touchnet_digit.pth",
      "./weights/touchnet_digit.pt",
  ]
  for ckpt_path in candidates:
    if ckpt_path and os.path.exists(ckpt_path):
      try:
        state = torch.load(ckpt_path, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
          state = state["state_dict"]
        if isinstance(state, dict) and hasattr(model, "load_state_dict"):
          model.load_state_dict(state, strict=False)
          return True
      except Exception:
        continue
  return False


def _load_touchnet_safe(device: str):
  """Initialize TouchNet using Hugging Face weights (avoids Zenodo 403)."""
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
      if _try_load_local_checkpoint(model, device):
        if hasattr(model, "to"):
          model = model.to(device)
        if hasattr(model, "eval"):
          model.eval()
        return model
    except Exception:
      continue

  st.warning(
      "Could not load TouchNet weights from Hugging Face. Using uninitialized"
      " TouchNet fallback."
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
      if hasattr(model, "to"):
        model = model.to(device)
      if hasattr(model, "eval"):
        model.eval()
      return model
    except Exception:
      continue

  raise RuntimeError("Could not initialize TouchNet.")


def _collect_reference_blanks(
    db_blank_path: str, fallback_blank: str, ds
) -> dict[str, np.ndarray]:
  """Build reference blank library matching Colab's target_size = (240, 320)."""
  pil_size = (TARGET_SIZE[1], TARGET_SIZE[0])  # PIL (width, height) = (320, 240)
  bg_library: dict[str, np.ndarray] = {}

  for label, path in [
      ("DIGIT_Official_blank.png", db_blank_path),
      ("Fallback_blank.png", fallback_blank),
  ]:
    if path and os.path.exists(path):
      try:
        with Image.open(path) as img:
          bg_library[label] = np.array(
              img.convert("RGB").resize(pil_size, Image.Resampling.LANCZOS),
              dtype=np.uint8,
          )
      except Exception:
        pass

  # Pull shallowest frames from DIGIT dataset if available (mirrors Colab Section 3)
  if ds is not None and getattr(ds, "dataset_path", None) and hasattr(ds, "data"):
    D = ds.dataset_path
    df = ds.data
    try:
      sorted_df = (
          df.sort_values("z_mm").head(12)
          if "z_mm" in df.columns
          else df.iloc[:: max(1, len(df) // 12)]
      )
      for idx, (_, row) in enumerate(sorted_df.iterrows()):
        p = os.path.join(D, "probe_images", str(row["img_name"]))
        if os.path.exists(p):
          with Image.open(p) as img:
            bg_library[f"digit_shallow_{idx:02d}.png"] = np.array(
                img.convert("RGB").resize(pil_size, Image.Resampling.LANCZOS),
                dtype=np.uint8,
            )
    except Exception:
      pass

  for p in sorted(glob.glob("bgs/**/*.*", recursive=True)):
    if p.lower().endswith((".png", ".jpg", ".jpeg")):
      try:
        with Image.open(p) as img:
          bg_library[os.path.basename(p)] = np.array(
              img.convert("RGB").resize(pil_size, Image.Resampling.LANCZOS),
              dtype=np.uint8,
          )
      except Exception:
        continue

  return bg_library


@st.cache_resource
def load_digit_database_and_model():
  device = "cuda" if torch.cuda.is_available() else "cpu"
  fallback_blank = _ensure_fallback_blank("./data/blank_images/blank.png")
  db_blank_path = fallback_blank
  db_px_per_mm = DEFAULT_PX_PER_MM

  # 1. Extract Hugging Face calibration archive (blank.png + metadata.json)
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

  # 2. Check local py3DCal dataset wrapper if present
  ds = _load_digit_dataset_safe(root=LOCAL_DATA_DIR)
  if ds is not None and getattr(ds, "dataset_path", None):
    D = ds.dataset_path
    ds_blank = os.path.join(D, "blank_images", "blank.png")
    ds_meta = os.path.join(D, "annotations", "metadata.json")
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

  # 3. Load TouchNet model
  pretrained = _load_touchnet_safe(device)

  # 4. Build reference blank library
  bg_library = _collect_reference_blanks(db_blank_path, fallback_blank, ds)

  return device, pretrained, db_blank_path, db_px_per_mm, bg_library, ds


def _prepare_sensor_image(file_or_path, out_png_path: str) -> np.ndarray:
  """Resize uploaded/blank image to target_size = (240, 320) just like Colab."""
  pil_size = (TARGET_SIZE[1], TARGET_SIZE[0])  # (320, 240)
  with Image.open(file_or_path) as img:
    rgb = img.convert("RGB")
    if rgb.size != pil_size:
      rgb = rgb.resize(pil_size, Image.Resampling.LANCZOS)
    rgb.save(out_png_path)
    return np.array(rgb, dtype=np.uint8)


def match_dataset_lighting(
    img_path: str, ref_blank_path: str, out_path: str
) -> str:
  """Adjusts per-channel RGB mean and std to match DIGIT dataset lighting."""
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
  h, w, _ = pressed_arr.shape
  border_mask = np.ones((h, w), dtype=bool)
  border_mask[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)] = False
  p_border = pressed_arr[border_mask].astype(np.float32)
  p_mean = pressed_arr.astype(np.float32).mean(axis=(0, 1))
  best_name, best_arr, best_score = None, None, float("inf")
  for name, cand_arr in bg_library.items():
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
    curr_rgb: np.ndarray, prev_rgb: np.ndarray, c_th: float = 0.075, eps: float = 1.0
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
  event_frame[delta_t > c_th] = [0, 0, 255]  # ON (+c_th) -> Blue
  event_frame[delta_t < -c_th] = [255, 0, 0]  # OFF (-c_th) -> Red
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
  call_attempts = [
      lambda: p3d.get_depthmap(model, press_path, blank_path, device),
      lambda: p3d.get_depthmap(
          model=model, image_path=press_path, blank_image_path=blank_path
      ),
      lambda: p3d.get_depthmap(model=model, image_path=press_path),
  ]
  last_err = None
  for fn in call_attempts:
    try:
      result = fn()
      if isinstance(result, torch.Tensor):
        result = result.detach().cpu().numpy()
      arr = np.squeeze(np.asarray(result, dtype=np.float32))
      if arr.ndim == 2:
        return arr
    except TypeError as err:
      last_err = err
  if last_err is not None:
    raise last_err
  return np.zeros(TARGET_SIZE, dtype=np.float32)


with st.spinner("Loading TouchNet model & DIGIT calibration data..."):
  (
      device,
      pretrained,
      db_blank_path,
      db_px_per_mm,
      bg_library,
      ds,
  ) = load_digit_database_and_model()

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

with st.expander(
    f"View Reference Blank Library ({len(bg_library)} blanks loaded)"
):
  if st.button("Reload Blank Library"):
    st.cache_resource.clear()
    st.rerun()
  cols = st.columns(5)
  for idx, (b_name, b_arr) in enumerate(bg_library.items()):
    with cols[idx % 5]:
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
  blank_tmp_raw = os.path.join(tempfile.gettempdir(), "colab_style_blank.png")
  norm_blank_path = os.path.join(
      tempfile.gettempdir(), "colab_style_norm_blank.png"
  )

  if blank_file is not None:
    user_blank_arr = _prepare_sensor_image(blank_file, blank_tmp_raw)
    match_dataset_lighting(blank_tmp_raw, db_blank_path, norm_blank_path)
    custom_blank_mode = True
    custom_blank_label = f"Custom: {blank_file.name}"
  else:
    user_blank_arr = None
    custom_blank_mode = False
    custom_blank_label = None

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

      pressed_arr = _prepare_sensor_image(p_file, raw_press_path)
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
        matched_norm_path = os.path.join(
            tempfile.gettempdir(), f"matched_norm_blank_{idx}.png"
        )
        Image.fromarray(blank_arr).save(matched_raw_path)
        match_dataset_lighting(
            matched_raw_path, db_blank_path, matched_norm_path
        )
        active_blank_for_depth = matched_norm_path

      my_depth = run_depthmap(
          pretrained, norm_press_path, active_blank_for_depth, device
      )
      cx, cy = get_centroid(my_depth)
      yy, xx = np.mgrid[0 : my_depth.shape[0], 0 : my_depth.shape[1]]
      stem = os.path.splitext(p_file.name)[0].replace(" ", "_")

      st.subheader(f"({idx + 1}/{len(pressed_files)}) {p_file.name}")
      st.caption(
          f"Reference Background: **{blank_label}** | Deepest point:"
          f" {my_depth.max():.1f} px = {my_depth.max() / px_per_mm:.2f} mm"
      )

      tab1, tab2, tab3, tab4 = st.tabs([
          "1. Sensor Photo, Predicted Depth & 3D Surface",
          "2. Clearing Up Background Noise (mm)",
          "3. Individual Event Frame (4-Panel)",
          "4. RGB Diagnostic",
      ])

      with tab1:
        fig1 = plt.figure(figsize=(15, 4.8))
        ax0 = fig1.add_subplot(1, 3, 1)
        ax0.imshow(pressed_arr)
        ax0.set_title(f"Photo {idx + 1}: {p_file.name}")
        ax0.axis("off")

        ax1 = fig1.add_subplot(1, 3, 2)
        im1 = ax1.imshow(my_depth, cmap=cmap_choice)
        cross_size = 15
        ax1.plot(
            [cx - cross_size, cx + cross_size],
            [cy, cy],
            color="white",
            linewidth=2,
        )
        ax1.plot(
            [cx, cx],
            [cy - cross_size, cy + cross_size],
            color="white",
            linewidth=2,
        )
        ax1.set_title(
            f"Predicted Depth\nCentroid: ({cx} px, {cy} px) | {my_depth[cy, cx]:.2f} px"
        )
        ax1.axis("off")
        fig1.colorbar(im1, ax=ax1, label="depth (pixels)", shrink=0.7)

        ax2 = fig1.add_subplot(1, 3, 3, projection="3d")
        surf1 = ax2.plot_surface(
            xx, yy, my_depth, cmap=cmap_choice, edgecolor="none"
        )
        ax2.set_title(f"Reconstructed 3D Contact Surface ({idx + 1}/{len(pressed_files)})")
        ax2.set_xlabel("X (pixels)")
        ax2.set_ylabel("Y (pixels)")
        ax2.set_zlabel("Depth (pixels)")
        fig1.colorbar(surf1, ax=ax2, label="Depth Scale", shrink=0.5)

        plt.tight_layout()
        st.pyplot(fig1, use_container_width=True)
        buf1 = io.BytesIO()
        fig1.savefig(buf1, format="png", dpi=200, bbox_inches="tight")
        zf.writestr(f"{idx+1:02d}_{stem}_depth_3d.png", buf1.getvalue())
        plt.close(fig1)

      with tab2:
        depth_mm = my_depth / px_per_mm
        noise_floor_mm = depth_mm.max() * 0.30
        contact_mask = (depth_mm > noise_floor_mm).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        cleaned_mask = cv2.morphologyEx(contact_mask, cv2.MORPH_OPEN, kernel)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            cleaned_mask
        )
        if num_labels > 1:
          largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
          cleaned_mask = np.where(labels == largest_label, 255, 0).astype(
              np.uint8
          )
        isolated_depth_mm = np.where(cleaned_mask > 0, depth_mm, 0.0)
        icx, icy = get_centroid(cleaned_mask, is_mask=True)
        centroid_depth_val = isolated_depth_mm[icy, icx]

        fig2 = plt.figure(figsize=(15, 6))
        ax1 = fig2.add_subplot(1, 2, 1)
        im2 = ax1.imshow(isolated_depth_mm, cmap=cmap_choice)
        cross_size = 15
        ax1.plot(
            [icx - cross_size, icx + cross_size],
            [icy, icy],
            color="white",
            linewidth=2,
            label="Centroid (Center of Mass)",
        )
        ax1.plot(
            [icx, icx],
            [icy - cross_size, icy + cross_size],
            color="white",
            linewidth=2,
        )
        ax1.set_title(
            f"Isolated 2D Contact Area\nCenter: ({icx} px, {icy} px) | Depth:"
            f" {centroid_depth_val:.2f} mm"
        )
        ax1.axis("off")
        ax1.legend(loc="upper right")
        fig2.colorbar(im2, ax=ax1, label="Depth (mm)", shrink=0.7)

        ax2 = fig2.add_subplot(1, 2, 2, projection="3d")
        surf2 = ax2.plot_surface(
            xx, yy, isolated_depth_mm, cmap=cmap_choice, edgecolor="none"
        )
        ax2.set_title("Isolated 3D Probing Profile")
        ax2.set_xlabel("X (pixels)")
        ax2.set_ylabel("Y (pixels)")
        ax2.set_zlabel("Depth (mm)")
        ax2.set_zlim(0, max(0.5, float(isolated_depth_mm.max())))
        fig2.colorbar(surf2, ax=ax2, label="Depth (mm)", shrink=0.5)

        plt.suptitle(
            f"Corrected Depth Map ({p_file.name}): Contact Isolated From Noise",
            fontsize=14,
            y=0.98,
        )
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        buf2 = io.BytesIO()
        fig2.savefig(buf2, format="png", dpi=200, bbox_inches="tight")
        zf.writestr(f"{idx+1:02d}_{stem}_isolated_mm.png", buf2.getvalue())
        plt.close(fig2)

      with tab3:
        log_curr, log_prev, delta_t, event_frame = compute_emulated_event_frame(
            pressed_arr, blank_arr, c_th=c_th
        )
        fig3, ax = plt.subplots(1, 4, figsize=(16, 4.5))
        ax[0].imshow(log_prev, cmap="gray")
        ax[0].set_title(f"log(I(t - Δ))\n({blank_label})")
        ax[0].axis("off")
        ax[1].imshow(log_curr, cmap="gray")
        ax[1].set_title(f"log(I(t))\n({p_file.name})")
        ax[1].axis("off")
        vmax = max(np.percentile(np.abs(delta_t), 99), c_th * 1.5)
        ax[2].imshow(delta_t, cmap="gray", vmin=-vmax, vmax=vmax)
        ax[2].set_title("δ(t) = log(I(t)) - log(I(t - Δ))")
        ax[2].axis("off")
        ax[3].imshow(event_frame)
        ax[3].set_title(
            f"Event Frame (±c_th = ±{c_th:.3f})\nBlue: ON (+), Red: OFF (-)"
        )
        ax[3].axis("off")
        plt.suptitle(
            f"Individual Event Frame ({idx + 1}/{len(pressed_files)}):"
            f" {p_file.name}",
            fontsize=14,
            y=1.02,
        )
        plt.tight_layout()
        st.pyplot(fig3, use_container_width=True)
        buf3 = io.BytesIO()
        fig3.savefig(buf3, format="png", dpi=200, bbox_inches="tight")
        zf.writestr(f"{idx+1:02d}_{stem}_event_4panel.png", buf3.getvalue())
        plt.close(fig3)

      with tab4:
        diff_img = cv2.absdiff(pressed_arr, blank_arr)
        fig4, ax = plt.subplots(1, 3, figsize=(15, 5))
        ax[0].imshow(pressed_arr)
        ax[0].set_title(f"Pressed: {p_file.name}")
        ax[0].axis("off")
        ax[1].imshow(blank_arr)
        ax[1].set_title(f"Blank Photo ({blank_label})")
        ax[1].axis("off")
        ax[2].imshow(
            np.clip(diff_img.astype(np.int16) * 3, 0, 255).astype(np.uint8)
        )
        ax[2].set_title("RGB Difference (Amplified x3)")
        ax[2].axis("off")
        plt.suptitle(f"Diagnostic: {p_file.name}", fontsize=14)
        plt.tight_layout()
        st.pyplot(fig4, use_container_width=True)
        buf4 = io.BytesIO()
        fig4.savefig(buf4, format="png", dpi=200, bbox_inches="tight")
        zf.writestr(f"{idx+1:02d}_{stem}_diagnostic.png", buf4.getvalue())
        plt.close(fig4)

  st.sidebar.download_button(
      label="Download All Outputs (ZIP)",
      data=zip_buffer.getvalue(),
      file_name="tactile_results.zip",
      mime="application/zip",
  )
