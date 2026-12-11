"""Render alternative human actions against one measured robot trajectory."""
import json

import numpy as np
import torch


def render_fixed(env, cfg, settings, reference, condition, motion, pose, parts, write_human):
    scene = env.unwrapped.scene
    robot, camera = scene["robot"], scene["phase2_camera"]
    torso_index = robot.body_names.index("torso_link")
    offset = torch.tensor([settings["camera_offset_m"]], device="cuda:0")
    from isaaclab.utils.math import quat_apply

    name = f"normal_rise-{condition}"
    source = json.loads((reference / f"{name}.json").read_text())
    with np.load(reference / f"{name}.npz", allow_pickle=False) as capture:
        times = capture["time_s"]
        reference_poses = capture["camera_pose_w_xyzw"]
    trace = source["trace"]
    indices = np.searchsorted([sample["time_s"] for sample in trace], times)
    if not np.array_equal(times, [trace[i]["time_s"] for i in indices]):
        raise ValueError("Reference sensor clock failed to align with the image frames")
    assets = {key: scene[f"human_{key}"] for key in parts}
    env.reset()
    frames, human = [], []
    errors, joint_errors = [], []

    def tensor(values):
        return torch.tensor([values], device="cuda:0", dtype=torch.float32)

    for timestamp, camera_pose, index in zip(times, reference_poses, indices, strict=True):
        sample = trace[index]
        robot.write_root_link_pose_to_sim_index(
            root_pose=tensor(sample["position_w_m"] + sample["orientation_w_xyzw"]))
        q = tensor(sample["joint_position_rad"])
        robot.write_joint_state_to_sim_index(position=q, velocity=tensor(sample["joint_velocity_rad_s"]))
        points = pose(motion, timestamp)
        expected = write_human(assets, points)
        env.unwrapped.sim.forward()
        orientation = robot.data.body_link_quat_w.torch[:, torso_index]
        position = robot.data.body_link_pos_w.torch[:, torso_index] + quat_apply(orientation, offset)
        transform = tensor(camera_pose.tolist())
        mismatch = min(float((orientation - transform[:, 3:]).norm().item()),
                       float((orientation + transform[:, 3:]).norm().item()))
        errors.append(max(float((position - transform[:, :3]).norm().item()), mismatch))
        joint_errors.append(float((robot.data.joint_pos.torch - q).abs().max().item()))
        camera.set_world_poses(transform[:, :3], transform[:, 3:], convention="world")
        camera.update(0., force_recompute=True)
        observed = np.stack([asset.data.root_pos_w.torch[0].cpu().numpy() for asset in assets.values()])
        if np.max(np.abs(observed - expected)) > .001:
            raise RuntimeError("Fixed renderer failed to apply the human trajectory")
        frames.append(camera.data.output["rgb"].torch[0].cpu().numpy().copy())
        human.append(list(points.values()))
    if max(errors) > .001 or max(joint_errors) > .0001:
        raise RuntimeError(f"Fixed G1 replay disagrees with reference: torso {max(errors)}, joints {max(joint_errors)}")
    source.update(reference_episode=name, replay_kind="kinematic rendering of recorded G1 physics",
                  maximum_root_camera_reconstruction_error=max(errors), maximum_joint_error_rad=max(joint_errors),
                  motion=motion, human_source_id=f"authored-armchair-{motion}")
    return source, {"rgb": np.stack(frames), "time_s": times,
                    "camera_pose_w_xyzw": reference_poses, "human_joints_w_m": human}
