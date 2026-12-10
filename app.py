import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import py3DCal as p3d
from py3DCal import datasets, models
import streamlit as st
import torch

st.set_page_config(page_title='Vision-Based Tactile Sensor', layout='wide')
st.title('Vision-Based Tactile Sensor: 3D Mapping')


@st.cache_resource
def load_model_and_blank():
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  ds = datasets.DIGIT(root='./data', download=True)
  default_blank_path = f'{ds.dataset_path}/blank_images/blank.png'
  pretrained = models.TouchNet(
      load_pretrained=True, sensor_type=p3d.SensorType.DIGIT, root='./data'
  )
  return device, default_blank_path, pretrained


def match_lighting(img_arr, ref_arr):
  matched = np.zeros_like(img_arr, dtype=np.float32)
  for c in range(3):
    i_mean, i_std = img_arr[:, :, c].mean(), img_arr[:, :, c].std() + 1e-6
    r_mean, r_std = ref_arr[:, :, c].mean(), ref_arr[:, :, c].std()
    matched[:, :, c] = (img_arr[:, :, c] - i_mean) * (r_std / i_std) + r_mean
  return np.clip(matched, 0, 255).astype(np.uint8)


with st.spinner('Loading TouchNet model (runs once)...'):
  device, default_blank_path, pretrained = load_model_and_blank()

col1, col2 = st.columns(2)
with col1:
  pressed_file = st.file_uploader(
      'Pressed Sensor Photo', type=['png', 'jpg', 'jpeg']
  )
with col2:
  blank_file = st.file_uploader(
      'Blank Sensor Photo (Optional)', type=['png', 'jpg', 'jpeg']
  )

c_th = st.slider(
    'Event Threshold (c_th)',
    min_value=0.01,
    max_value=0.20,
    value=0.075,
    step=0.005,
)

if pressed_file is not None:
  target_size = (240, 320)
  pressed_pil = Image.open(pressed_file).convert('RGB').resize(target_size)
  blank_pil = (
      Image.open(blank_file).convert('RGB').resize(target_size)
      if blank_file is not None
      else Image.open(default_blank_path).convert('RGB')
  )

  ref_arr = np.array(
      Image.open(default_blank_path).convert('RGB'), dtype=np.float32
  )
  norm_press = match_lighting(np.array(pressed_pil, dtype=np.float32), ref_arr)
  norm_blank = match_lighting(np.array(blank_pil, dtype=np.float32), ref_arr)

  Image.fromarray(norm_press).save('temp_press.png')
  Image.fromarray(norm_blank).save('temp_blank.png')

  depth = p3d.get_depthmap(pretrained, 'temp_press.png', 'temp_blank.png', device)

  # 2D & 3D Depth Plot
  yy, xx = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
  fig = plt.figure(figsize=(10, 4))
  ax1 = fig.add_subplot(1, 2, 1)
  ax1.imshow(depth, cmap='viridis')
  ax1.set_title('2D Depth Map')
  ax1.axis('off')

  ax2 = fig.add_subplot(1, 2, 2, projection='3d')
  ax2.plot_surface(xx, yy, depth, cmap='viridis', edgecolor='none')
  ax2.set_title('3D Contact Surface')
  plt.tight_layout()

  # Event Frame
  I_curr = np.array(pressed_pil, dtype=np.float32).mean(axis=2)
  I_prev = np.array(blank_pil, dtype=np.float32).mean(axis=2)
  delta_t = np.log(I_curr + 1.0) - np.log(I_prev + 1.0)
  delta_t -= np.median(delta_t)

  event_frame = np.full(
      (delta_t.shape[0], delta_t.shape[1], 3), 255, dtype=np.uint8
  )
  event_frame[delta_t > c_th] = [0, 0, 255]
  event_frame[delta_t < -c_th] = [255, 0, 0]

  out1, out2 = st.columns([2, 1])
  with out1:
    st.subheader('2D Depth & 3D Surface Reconstruction')
    st.pyplot(fig)
  with out2:
    st.subheader('Emulated Event Frame')
    st.image(event_frame, use_container_width=True)
