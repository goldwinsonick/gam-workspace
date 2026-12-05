# gam-workspace

This repository contains my workspace experimenting with the [**Grounded Action Model (GAM)**](https://grounded-action-model.github.io/).

The project was tested on:
- **Google Colab extension in VSCode** for GPU runtimes (T4 / L4).
- **Local Machine** with **RTX 3060 6GB** and **24GB RAM**.

Dataset comes from **LIBERO Simulations** and **Realsense D435i** recordings.

## Project Structure

```
gam-workspace/
├── Grounded-Action-Model/  # GAM (submodule)
├── LIBERO-PRO/             # LIBERO-PRO (submodule)
|
├── perception_bench/       # library for perception experimentations
├── notebooks/              # Python Notebooks for GAM and Perception testing
├── configs/                # YAML configs
├── data/                   # datasets and saved frames (.gitignored)
├── weights/                # downloaded model weights (.gitignored)
|
├── docs/                   # documentations
├── pyproject.toml          # perception_bench deps
└── requirements.txt
```

## Dependencies

Tested with Python 3.11, uv, CUDA driver supporting CUDA 13.0 (RTX 3060).

### 1. Clone and environment

```bash
git clone --recursive https://github.com/goldwinsonick/gam-workspace.git   # brings GAM, LIBERO-PRO, Depth-Anything-3
cd gam-workspace
uv venv --python 3.11 && source .venv/bin/activate

# torch first, from the PyTorch index (not on PyPI with CUDA 13)
uv pip install "torch==2.13.*" "torchvision==0.28.*" --index-url https://download.pytorch.org/whl/cu130

# everything else (simulator, perception_bench, Ultralytics, Depth Anything 3)
uv pip install -r requirements.txt
```

Pins that matter: `numpy==1.26.4` (robosuite 1.4 segmentation breaks on numpy 2) and `pandas==2.2.3`
(pandas 3 needs numpy 2). Check with `uv pip install --dry-run ...` before adding packages, so
nothing replaces them silently.

### 2. LIBERO-PRO

LIBERO-PRO is not a pip package; put it on the Python path and answer its first-run question once:

```bash
echo "$PWD/LIBERO-PRO" > .venv/lib/python3.11/site-packages/libero_pro.pth
echo n | python -c "import libero.libero"
```

### 3. Model weights

All weights go to `weights/` (gitignored). Download them explicitly; the code expects the files to
exist and does not fetch gated models.

```bash
mkdir -p weights
A=https://github.com/ultralytics/assets/releases/download/v8.4.0

# YOLOE (open-vocabulary detection + segmentation) and its text encoder
curl -L --fail -o weights/yoloe-11s-seg.pt   $A/yoloe-11s-seg.pt
curl -L --fail -o weights/yoloe-11l-seg.pt   $A/yoloe-11l-seg.pt
curl -L --fail -o weights/mobileclip_blt.ts  $A/mobileclip_blt.ts     # 572 MB

# YOLO-World (open-vocabulary detection, boxes only)
curl -L --fail -o weights/yolov8s-worldv2.pt $A/yolov8s-worldv2.pt
curl -L --fail -o weights/yolov8l-worldv2.pt $A/yolov8l-worldv2.pt

# Depth Anything 3, metric model (Apache 2.0)
hf download depth-anything/DA3METRIC-LARGE --local-dir weights/DA3METRIC-LARGE

# SAM 3 (gated: request access at https://huggingface.co/facebook/sam3, then log in)
hf auth login
hf download facebook/sam3 sam3.pt --local-dir weights
```

Ultralytics looks for helper files (like `mobileclip_blt.ts`) in the current folder, then in its
`weights_dir` setting, and downloads them into the current folder if both miss. Point the setting at
`weights/` once:

```bash
yolo settings weights_dir="$PWD/weights"
```

### 4. LIBERO demonstrations (for frame export)

```bash
B=https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/main
mkdir -p data/libero/libero_object data/libero/libero_goal
curl -L --fail -C - -o data/libero/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket_demo.hdf5 \
  $B/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket_demo.hdf5
for t in put_the_bowl_on_top_of_the_cabinet put_the_cream_cheese_in_the_bowl; do
  curl -L --fail -C - -o data/libero/libero_goal/${t}_demo.hdf5 $B/libero_goal/${t}_demo.hdf5
done
```

Frames are exported from these with [02_libero_source.ipynb](./notebooks/02_libero_source.ipynb).

## How to Use

### Quick Demos
``` bash
python scripts/live.py --method configs/methods/sam3.yaml --targets "person,phone" 
```

``` bash
python scripts/record.py --out data/perception_bench/realsense/cafe --name cafe_01
```

``` bash
python scripts/view.py data/perception_bench/libero_goal/frames
```

## Notes / LogBooks

### 01/12/2026 - MuJoCo and LeRobot's LIBERO Tutorial

Getting grasp on MuJoCo Simulation with [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/tutorial.ipynb)

Follow through LIBERO Tutorial: [**LeRobot's LIBERO Introduction**](https://huggingface.co/docs/lerobot//libero)


<!-- ### 02/12/2026 - LIBERO-PRO Test on GAM

Ran Object-Language and Goal-Object evaluation on LIBERO-PRO.

Used **Colab's L4 GPU**, it took 2-4s per step (max 300 steps), which is very slow. Set WildDet3D to bf16 and deterministic false to speed up.

[**01_eval_gam_libero_pro.ipynb**](./notebooks/01_eval_gam_libero_pro.ipynb)


Got Object-Language (1.0) and Goal-Object (0.6). Similar to paper's (0.99 and 0.69).


<table>
    <tr>
        <th>goal-obj t01</th>
        <th>goal-obj t05</th>
        <th>goal-obj t06</th>
    </tr>
    <tr>
        <td><video src="docs/assets/libero_t01_goal-obj.mp4" controls />
        <td><video src="docs/assets/libero_t05_goal-obj.mp4" controls />
        <td><video src="docs/assets/libero_t06_goal-obj.mp4" controls />
    </tr>
    <tr>
        <td><b>Task:</b> put the bowl on top of the cabinet</td>
        <td><b>Task:</b> put the bowl on top of the cabinet</td>
        <td><b>Task:</b> put the cream cheese in the bowl</td>
    </tr>
</table>
 -->