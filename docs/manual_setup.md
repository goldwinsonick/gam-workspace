# Manual Setup

Tested with Python 3.11, uv, CUDA driver supporting CUDA 13.0 (RTX 3060).

> Haven't tested clean install, expect some trial and erros 🥲.

## 1. Clone and environment

```bash
git clone --recursive https://github.com/goldwinsonick/gam-workspace.git   # brings GAM, LIBERO-PRO, Depth-Anything-3
cd gam-workspace
uv venv --python 3.11 && source .venv/bin/activate

# torch first, from the PyTorch index (not on PyPI with CUDA 13)
uv pip install "torch==2.13.*" "torchvision==0.28.*" --index-url https://download.pytorch.org/whl/cu130

# simulator, data tools, Depth Anything 3
uv pip install -r requirements.txt

# perception_bench and the rest of its dependencies
uv pip install -e .
uv pip install ultralytics scikit-image rerun-sdk rerun-notebook pyrealsense2 huggingface_hub
uv pip install git+https://github.com/ultralytics/CLIP.git                 # text encoder for YOLO-World
uv pip install git+https://github.com/facebookresearch/co-tracker.git      # CoTracker3
```

Pins that matter: `numpy==1.26.4` (robosuite 1.4 segmentation breaks on numpy 2) and `pandas==2.2.3`
(pandas 3 needs numpy 2). Check with `uv pip install --dry-run ...` before adding packages, so
nothing replaces them silently.

## 2. LIBERO-PRO

LIBERO-PRO is not a pip package; put it on the Python path and answer its first-run question once:

```bash
echo "$PWD/LIBERO-PRO" > .venv/lib/python3.11/site-packages/libero_pro.pth
echo n | python -c "import libero.libero"
```

## 3. GAM and WildDet3D (optional, needs a large GPU)

Only for GAM evaluation and the `wilddet3d` method. Used on Colab (L4), not on the local machine.

```bash
uv pip install -r Grounded-Action-Model/requirements.txt
uv pip install -e Grounded-Action-Model
```

## 4. Model weights

All weights go to `weights/` (gitignored). Download them explicitly; the code expects the files to
exist and does not fetch gated models.

```bash
mkdir -p weights weights/clip weights/checkpoints
A=https://github.com/ultralytics/assets/releases/download/v8.4.0

# YOLOE-26 (open-vocabulary detection + segmentation; -pf = prompt-free) and its text encoder
curl -L --fail -o weights/yoloe-26x-seg.pt    $A/yoloe-26x-seg.pt
curl -L --fail -o weights/yoloe-26x-seg-pf.pt $A/yoloe-26x-seg-pf.pt
curl -L --fail -o weights/yoloe-26l-seg.pt    $A/yoloe-26l-seg.pt
curl -L --fail -o weights/mobileclip2_b.ts    $A/mobileclip2_b.ts

# YOLOE-11 (older configs in configs/legacy) and its text encoder
curl -L --fail -o weights/yoloe-11s-seg.pt    $A/yoloe-11s-seg.pt
curl -L --fail -o weights/yoloe-11l-seg.pt    $A/yoloe-11l-seg.pt
curl -L --fail -o weights/yoloe-11l-seg-pf.pt $A/yoloe-11l-seg-pf.pt
curl -L --fail -o weights/mobileclip_blt.ts   $A/mobileclip_blt.ts     # 572 MB

# YOLO-World (open-vocabulary detection, boxes only) and its CLIP text encoder
curl -L --fail -o weights/yolov8s-worldv2.pt  $A/yolov8s-worldv2.pt
curl -L --fail -o weights/yolov8l-worldv2.pt  $A/yolov8l-worldv2.pt
curl -L --fail -o weights/clip/ViT-B-32.pt \
  https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt

# CoTracker3, online model
curl -L --fail -o weights/scaled_online.pth https://huggingface.co/facebook/cotracker3/resolve/main/scaled_online.pth

# Depth Anything 3, metric model (Apache 2.0)
hf download depth-anything/DA3METRIC-LARGE --local-dir weights/DA3METRIC-LARGE

# SAM 3 (gated: request access at https://huggingface.co/facebook/sam3, then log in)
hf auth login
hf download facebook/sam3 sam3.pt --local-dir weights

# WildDet3D: general (4.7 GB) and LIBERO fine-tuned (4.7 GB), from GAM's releases
hf download gehaozhang/gam-wilddet3d wilddet3d_general_v1.pt --local-dir weights
hf download gehaozhang/gam-libero-pro checkpoints/wilddet3d_libero_pro.pt --local-dir weights
```

Ultralytics looks for helper files (like `mobileclip2_b.ts` and `clip/ViT-B-32.pt`) in the current
folder, then in its `weights_dir` setting, and downloads them if both miss. Point the setting at
`weights/` once:

```bash
yolo settings weights_dir="$PWD/weights"
```

Run Ultralytics with `YOLO_AUTOINSTALL=False` so it reports a missing package instead of installing it.

## 5. LIBERO demonstrations (for frame export)

```bash
B=https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/main
mkdir -p data/libero/libero_object data/libero/libero_goal
curl -L --fail -C - -o data/libero/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket_demo.hdf5 \
  $B/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket_demo.hdf5
for t in put_the_bowl_on_top_of_the_cabinet put_the_cream_cheese_in_the_bowl; do
  curl -L --fail -C - -o data/libero/libero_goal/${t}_demo.hdf5 $B/libero_goal/${t}_demo.hdf5
done
```

Frames are exported from these with [02_libero_source.ipynb](../notebooks/02_libero_source.ipynb).
