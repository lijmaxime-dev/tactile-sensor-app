import glob
import io
import json
import os
import shutil
import subprocess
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


@st.cache_resource
def load_digit_database_and_model():
  device = "cuda" if torch.cuda.is_available() else "cpu"
  ds = datasets.DIGIT(root="./data", download=True)
  D = ds.dataset_path
  db_blank_path = f"{D}/blank_images/blank.png"
  with open(f"{D}/annotations/metadata.json") as f:
    db_px_per_mm = float(json.load(f)["px_per_mm"])
  pretrained = models.TouchNet(
      load_pretrained=True, sensor_type=p3d.SensorType.DIGIT, root="./data"
  )
  target_size = (240, 320)
  bg_library = {}
  if os.path.exists(db_blank_path):
    with Image.open(db_blank_path) as img:
      bg_library["DIGIT_Official_blank.png"] = np.array(
          img.convert("RGB").resize(target_size, Image.Resampling.LANCZOS),
          dtype=np.uint8,
      )

  os.makedirs("bgs", exist_ok=True)
  if len(glob.glob("bgs/*.*")) < 3:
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
    )
    if os.path.exists("/tmp/sparsh/scripts/download_digitv1_dataset.sh"):
      subprocess.run(
          (
              "sed -i 's|path_dataset=.*|path_dataset=\"/tmp/sparsh_data\"|g'"
              " /tmp/sparsh/scripts/download_digitv1_dataset.sh && bash"
              " /tmp/sparsh/scripts/download_digitv1_dataset.sh"
          ),
          shell=True,
          check=False,
      )
    for bg_p in sorted(
        glob.glob("/tmp/sparsh_data/digitv1/Object-Slide/bgs/*.*")
    ):
      shutil.copy(bg_p, f"bgs/{os.path.basename(bg_p)}")

  for p in sorted(glob.glob("bgs/**/*.*", recursive=True)):
    if p.lower().endswith((".png", ".jpg", ".jpeg")):
      try:
        with Image.open(p) as img:
          arr = np.array(
              img.convert("RGB").resize(target_size, Image.Resampling.LANCZOS),
              dtype=np.uint8,
          )
          bg_library[os.path.basename(p)] = arr
      except Exception:
        continue
  return device, pretrained, db_blank_path, db_px_per_mm, bg_library


def find_best_matching_blank(pressed_arr, bg_library):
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


def match_dataset_lighting_arr(img_arr, ref_blank_path):
  img = img_arr.astype(np.float32)
  ref = np.array(Image.open(ref_blank_path).convert("RGB"), dtype=np.float32)
  matched = np.zeros_like(img)
  for c in range(3):
    img_mean, img_std = img[:, :, c].mean(), img[:, :, c].std() + 1e-6
    ref_mean, ref_std = ref[:, :, c].mean(), ref[:, :, c].std()
    matched[:, :, c] = (img[:, :, c] - img_mean) * (ref_std / img_std) + ref_mean
  return np.clip(matched, 0, 255).astype(np.uint8)


def align_to_reference(curr_rgb, prev_rgb):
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


def compute_emulated_event_frame(curr_rgb, prev_rgb, c_th=0.075, eps=1.0):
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


def get_centroid(mask_or_depth, is_mask=False):
  if not is_mask:
