# Leaf Disease Image Segmentation (OpenCV, K-Means & PyTorch U-Net)

A computer vision and digital image processing project for segmenting diseased regions on plant leaves, comparing classical image processing pipelines (**OpenCV**, **`rembg`**, **K-Means clustering**) against deep learning semantic segmentation (**PyTorch U-Net** and **ResNet34-UNet** via `segmentation-models-pytorch`).

---

## Overview

Accurate segmentation of plant leaf lesions supports automated plant health assessment and precision agriculture. This notebook implements and evaluates two complementary segmentation approaches:

### 1. Classical Image Processing Pipeline
- **Background Removal:** Isolates foreground plant foliage using `rembg` (alpha-channel masking) with an OpenCV fallback pipeline.
- **Disease Region Extraction & K-Means Clustering:** Separates healthy leaf area from diseased regions using color-space thresholding and K-Means pixel clustering (`k = 3`), computing disease area ratios and comparing predicted masks against ground truth.

### 2. Deep Learning Semantic Segmentation (PyTorch)
- **Custom & Pretrained U-Net Architectures:** Implements a custom PyTorch `DoubleConv` / `UNet` encoder-decoder (`[64, 128, 256, 512]`) alongside a transfer-learning **ResNet34-UNet** (`segmentation-models-pytorch` with ImageNet weights).
- **Data Augmentation (`Albumentations`):** Applies resizing, random rotation (`Â±30Â°`), horizontal/vertical flips, and normalization across train/validation/test splits.
- **Training & Evaluation:** Tracks **Pixel Accuracy** and **Dice Coefficient** across epochs (`lr = 3e-5`, `weight_decay = 1e-5`, `batch_size = 16`, `epochs = 10`) with GPU/CPU (`torch.device`) support.

---

## Tech Stack

- **Deep Learning:** PyTorch, `segmentation-models-pytorch` (ResNet34 U-Net), `Albumentations`
- **Computer Vision:** OpenCV (`cv2`), Pillow (`PIL`), `rembg`, Scikit-learn (`KMeans`)
- **Utilities & Visualization:** NumPy, Matplotlib, `tqdm`, Jupyter Notebook

---

## Project Structure

```text
leaf-disease-segmentation-unet/
â”œâ”€â”€ 094_164_221_Code Project PCD Kel 1.ipynb   # Full segmentation, training & evaluation notebook
â”œâ”€â”€ .gitignore
â””â”€â”€ README.md
```

---

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/lofianrafi845/leaf-disease-segmentation-unet.git
   cd leaf-disease-segmentation-unet
   ```

2. **Install dependencies**
   ```bash
   pip install torch torchvision segmentation-models-pytorch albumentations opencv-python rembg pillow scikit-learn numpy matplotlib tqdm jupyter
   ```

3. **Configure dataset paths**
   Update `IMGS_DIR` and `MASKS_DIR` in the notebook to point to your local leaf images and ground-truth binary masks folders, then launch Jupyter:
   ```bash
   jupyter notebook "094_164_221_Code Project PCD Kel 1.ipynb"
   ```

---

## Author

- **Lofian Rafi Qurrotul Ain** (23031554221) â€” Data Science, Universitas Negeri Surabaya
