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

## Notes / LogBooks

### 01/12/2026 - MuJoCo and LeRobot's LIBERO Tutorial

Getting grasp on MuJoCo Simulation with [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/tutorial.ipynb)

Follow through LIBERO Tutorial: [**LeRobot's LIBERO Introduction**](https://huggingface.co/docs/lerobot//libero)


### 02/12/2026 - LIBERO-PRO Test on GAM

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
