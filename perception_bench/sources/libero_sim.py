"""LIBERO as a frame source: create a task environment and read one frame from it.

    env = make_env("…/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl")
    obs = env.reset()
    frame = get_frame(env, obs)

A frame holds what perception methods get as input (images, depth, camera calibration, instruction)
and the ground truth to compare against (object poses, segmentation, robot parts).
"""
import math
import os

os.environ.setdefault("MUJOCO_GL", "egl")      # headless rendering; must be set before LIBERO is imported

import numpy as np

from perception_bench.frame import CameraView, Frame, ObjectGT, RobotState

CAMERAS = ("agentview", "robot0_eye_in_hand")   # front camera (the one GAM uses) and wrist camera


# ---- camera helpers -------------------------------------------------------------------------------
# Copied from Grounded-Action-Model/benchmarks/libero_pro/sim_utils.py (not an installed package).

FLIP = np.diag([1.0, -1.0, -1.0])   # MuJoCo / OpenGL camera axes -> OpenCV camera axes


def real_depth(sim, d_norm):
    """MuJoCo's normalised depth buffer (0..1) -> metres."""
    extent = sim.model.stat.extent
    near = sim.model.vis.map.znear * extent
    far = sim.model.vis.map.zfar * extent
    return near / (1.0 - d_norm * (1.0 - near / far))


def cam_K(sim, cam_name, W, H):
    """3x3 pinhole intrinsics from the camera's vertical field of view."""
    cid = sim.model.camera_name2id(cam_name)
    f = (H / 2.0) / math.tan(math.radians(float(sim.model.cam_fovy[cid]) / 2.0))
    return np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]], np.float64)


def cam_E(sim, cam_name):
    """3x4 extrinsics [R | t], world -> camera, OpenCV axes (x right, y down, z forward)."""
    cid = sim.model.camera_name2id(cam_name)
    cam_pos = np.asarray(sim.data.cam_xpos[cid], np.float64)
    R_c2w = np.asarray(sim.data.cam_xmat[cid], np.float64).reshape(3, 3) @ FLIP
    R_w2c = R_c2w.T
    return np.concatenate([R_w2c, (-R_w2c @ cam_pos)[:, None]], axis=1)


# ---- environment ----------------------------------------------------------------------------------

def make_env(bddl_file, res=512, cameras=CAMERAS):
    """A LIBERO task environment with RGB, depth and instance segmentation for each camera.
    Same camera settings as GAM's evaluation (agentview, 512x512)."""
    from libero.libero.envs import OffScreenRenderEnv
    return OffScreenRenderEnv(
        bddl_file_name=str(bddl_file),
        camera_names=list(cameras),
        camera_heights=res, camera_widths=res,
        camera_depths=True,
        camera_segmentations="instance",
    )


def id_mapping(env):
    """Segmentation pixel id -> (name, kind), kind in {"background", "object", "robot"}.

    Built here instead of using LIBERO's segmentation_id_mapping, which recognises the robot by
    hard-coded names and gets them wrong in some scenes (e.g. floor scenes: "OnTheGroundPanda0")."""
    robot = env.env.robots[0]
    robot_parts = {robot.robot_model.name, robot.robot_model.mount.name, robot.gripper.name}
    mapping = {0: ("background", "background")}
    for i, name in enumerate(env.env.model.instances_to_ids.keys()):
        mapping[i + 1] = (name, "robot" if name in robot_parts else "object")   # pixel value = index + 1
    return mapping


# ---- one frame ------------------------------------------------------------------------------------

def get_frame(env, obs, cameras=CAMERAS, source=None) -> Frame:
    """Everything about the current simulator state that the benchmark needs, as a Frame.

    Images are flipped upright (LIBERO renders them upside down); depth is in metres.
    `source` records where the frame came from, e.g. {"task": ..., "demo": ..., "step": ...}."""
    sim = env.env.sim
    ids = id_mapping(env)

    cams = {}
    for cam in cameras:
        rgb = obs[f"{cam}_image"][::-1]
        H, W = rgb.shape[:2]
        cams[cam] = CameraView(
            rgb=np.ascontiguousarray(rgb),
            depth=real_depth(sim, obs[f"{cam}_depth"][::-1, :, 0]).astype(np.float32),
            K=cam_K(sim, cam, W, H),
            E=cam_E(sim, cam),
            seg=np.ascontiguousarray(obs[f"{cam}_segmentation_instance"][::-1, :, 0]).astype(np.int32),
        )

    # Poses straight from the simulator: LIBERO makes {name}_pos observations only for movable objects,
    # not for fixtures (cabinet, stove, rack); obj_body_id has both. Same values as LIBERO's observables.
    body_id = env.env.obj_body_id
    objects = {
        name: ObjectGT(seg_id=pid,
                       pos=np.array(sim.data.body_xpos[body_id[name]], np.float64),
                       quat=np.array(sim.data.body_xquat[body_id[name]][[1, 2, 3, 0]], np.float64))   # wxyz -> xyzw
        for pid, (name, kind) in ids.items() if kind == "object" and name in body_id
    }

    robot = RobotState(
        joint_pos=np.asarray(obs["robot0_joint_pos"], np.float64),
        eef_pos=np.asarray(obs["robot0_eef_pos"], np.float64),
        eef_quat=np.asarray(obs["robot0_eef_quat"], np.float64),
        gripper_qpos=np.asarray(obs["robot0_gripper_qpos"], np.float64),
        seg_ids=[pid for pid, (_, kind) in ids.items() if kind == "robot"],
    )

    return Frame(
        instruction=env.language_instruction,
        cameras=cams,
        objects=objects,
        robot=robot,
        objects_of_interest=list(env.obj_of_interest),
        id_to_name={pid: name for pid, (name, _) in ids.items()},
        sim_state=sim.get_state().flatten(),     # the master copy: env.set_init_state(this) recreates the frame
        source=dict(source or {}),
    )
