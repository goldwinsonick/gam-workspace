<h1 align="center">gam-workspace</h1>

This repository contains my workspace experimenting with the [**Grounded Action Model (GAM)**](https://grounded-action-model.github.io/), focusing on perceptions.

There are few main questions I want to answer:
- Can GAM's image grounding pipeline (WildDet3D + Cotracker3) be replaced with ligther models?
- Does adding a motion path as a grounding signal improve the performance of GAM?
- In GAM's object tracking pipeline, what recovery behaviour should be implemented when the object is lost?

To answer those question, I experimented with the following tools:
- Object Detections (**YOLOE**, **YOLO-World**, **SAM3**)
- Depth Estimation (**Depth Anything 3**)
- Object Tracking (**CoTracker3**)
- Trajectory Planner (**Dijsktra**)

---

## System architecture

<img src="docs/assets/system_architecture.png" />

### 1. Data Collection
The system starts with data collection from a camera (Realsense D435i) or a simulator (LIBERO), stored as .npz files in `data/` containing `Frame` objects.

<div align="center">
<video src="https://github.com/user-attachments/assets/fd3c20fc-8661-4b1e-a0d0-f8a11c6ab302" controls height="300"></video>
</div>

### 2. Object-Centric Perception
These frames that contains **RGBD Images** and **Camera Intrinsics** is then feed into object detection/tracking (**YOLOE** + **CoTracker**), lifted to 3D boxes (use sensor data / DepthAnything3), and post-processed with **One Euro Filter** and missing frame handling.
The output of this step is MethodOutput (2D Boxes, 3D Boxes, Depth Image).

<div align="center">
    <video src="https://github.com/user-attachments/assets/3583ef1d-d4bd-4c38-816d-70e7949f354f" controls height="300"></video>
</div>

The output still needs lots of work, especially for the detection.

- YOLOE is able to detect reliably basic objects given prompts like `person`, `phone`, `cup`.

- It detects attributes like `blue cup` or `red cup` but less reliably with some loss detections if the object moves.

- Object behind another object is not detected most of the time. Although, the cotracker3 is able to track the visible points. 

I also tried replacing the Depth Sensor data with DepthAnything3 + RGB Image, but as expected, there's scale ambiguity.

Post processing in TemporalFilter method:

- The One Euro Filter is able to smooth the 3D Boxes movement but adds a bit of a delay.
- Sudden jumps are eliminated through outlier detections.
- Missing detections are handled by keeping last known position for a few frames.

### 3. Trajectory Planner Perception and Image Grounding

The depth image is converted into voxel grids and inflated.
Then, we use Dijsktra to generate the path from the robot's end-effector to the target.

The idea is to give the policy a sense of the path from the robot end efector to the target's object. Although I still need to read more literature and testing to know whether this helps or worsen the model.

> And now that I think about it, this could be the other way around. The policy decides when to give command the robot to move using classical robotics approach like trajectory planning and switch to action chunks when dealing with complex task like picking up a bowl.

<div align="center">
    <video src="https://github.com/user-attachments/assets/c8dd561e-19f4-4571-9c58-f8e6e36ca09c" controls height="300"></video>
    <video src="https://github.com/user-attachments/assets/23bfe04b-6ab8-4478-ba56-f908bef595b4" controls height="300"></video>
</div>

### 4. Encoder + Policy Training

> Still in progress.
> Needs computing power and time to train the policy model.

Converts the perception output into tokens through encoders and feed into the policy model for training.


---

The project was tested on:
- **Google Colab extension in VSCode** for GPU runtimes (T4 / L4).
    > for heavy VRAM use (WildDet3D, SAM3, LIBERO Evaluation)
- **Local Machine** with **RTX 3060 6GB** and **24GB RAM**.
    > for most of *perception bench* work without WildDet3D

Dataset comes from **LIBERO Simulations** and **Realsense D435i** recordings, stored as .npz files in `data/`.

---

## Project Structure and Setup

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
To setup the workspace, follow the
[**Setup Instruction Guide**](docs/manual_setup.md).

## Usage

### Available Scripts
``` bash
# Run perception live on camera (realsense d435i)
python scripts/live.py --method configs/methods/yoloe_26_cotracker_filter.yaml --targets "cup"
```

``` bash
# Record perception data from camera (realsense d435i)
python scripts/record.py --out data/perception_bench/realsense/desk_with_cups --name desk_with_cups
```

``` bash
# View recorded perception data, optionally with a method running on it
python scripts/view.py data/perception_bench/realsense/desk_with_cups/desk_with_cups_9
python scripts/view.py data/perception_bench/realsense/desk_with_cups/desk_with_cups_9 \
    --method configs/methods/yoloe_26_cotracker_filter.yaml --targets "water bottle"
```

## Additional Notes

This `gam-workspace` repository is really an interesting entry for me to the robot learning world coming from classical robotics background.

A lot of the code structure are still non-ideally structured and written for experimenting. Might need re-factoring if things get too hard to scale. I've also tried out other tools like MuJoCo, LIBERO-PRO, and LeRobot in the process.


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
        <td><video src="https://github.com/user-attachments/assets/d9f55ecf-7291-4435-b108-04c8305f026d" controls />
        <td><video src="https://github.com/user-attachments/assets/b644b6d5-1bdd-458f-90b5-6ccc0d4b00b9" controls />
        <td><video src="https://github.com/user-attachments/assets/d22235e0-8cba-4971-b1c5-1cd099bc021c" controls />
    </tr>
    <tr>
        <td><b>Task:</b> put the bowl on top of the cabinet</td>
        <td><b>Task:</b> put the bowl on top of the cabinet</td>
        <td><b>Task:</b> put the cream cheese in the bowl</td>
    </tr>
</table>

A lot of these evaluation are very slow to generate even using the L4 GPU from Google Colab.

I tried the Goal - Object LIBERO-PRO evaluation and it seems that a lot of the time, the robot is not able to pick up the bowl or an object. Either a perception problem or the fact that this is an imitation learning that is not able to generalized how to pick up item.

I also suspected the GAM's struggle in Pos tasks is due to it memorizing the position of the object/target rather than the task itself.

### 04/12/2026 - 08/12/2026 Perception Bench Development

The idea is to put aside the robot learning part and focus on analysing and trying out the perception that can be given to robots. After finishing the robot learning, I want to focus on how well (or how bad) the perception is for the robot to learn.
