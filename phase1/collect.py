"""Collect a matched RGB dataset and an independent RGB/depth feasibility sample."""
import argparse
import hashlib
from pathlib import Path
import time

import mujoco
import numpy as np

from common import atomic_json, atomic_npz, read_config
from scene import SEAT_X, SIT_START_Y, human_pose, observer_pose, scene, set_pose
from scripts.check_replay_geometry import check_clip


def source_clips(config):
    durations = dict(walk=.8, quick_sit=.50, bend=.80, fall=.36, lie_down=1.45, on_floor=1.)
    rng = np.random.default_rng(config["seed"])
    for activity in config["activities"]:
        for split in ("train", "validation", "test"):
            onset = 0 if activity == "on_floor" else rng.uniform(.98, 1.12)
            duration = durations[activity] * rng.uniform(.91, 1.09)
            placement = [rng.uniform(3.00, 3.28), rng.uniform(-.18, .18), 0]
            stature = rng.uniform(.95, 1.06)
            if activity == "quick_sit":
                placement = [SEAT_X + (placement[0] - 3.14) / 2, SIT_START_Y, 0.]
                stature = 1.
            yield {
                "id": f"{activity}-{split}", "activity": activity, "split": split,
                "onset": None if activity == "on_floor" else onset,
                "rest": onset + duration if activity in ("quick_sit", "fall", "lie_down") else None,
                "duration": duration, "placement": placement,
                "stature": stature, "shade": rng.uniform(.60, .75),
            }


def record(config, clip, condition, depth_sample=False, observer=observer_pose):
    model, data = scene(config, clip["shade"])
    timestamps = np.arange(config["frames"]) / config["fps"]
    if depth_sample:
        timestamps = timestamps[[0, 16, 22, 30, 38]]
    rgb, depth, poses, transforms, people, visibility, distance, occlusion, depth_error = ([] for _ in range(9))
    camera_id = model.camera("rgb").id
    f = config["height"] / (2 * np.tan(np.deg2rad(config["fovy"]) / 2))
    blockers = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    geom_id = np.zeros(1, dtype=np.int32)
    with mujoco.Renderer(model, height=config["height"], width=config["width"]) as renderer:
        for timestamp in timestamps:
            position, yaw = observer(condition, timestamp)
            data.time = timestamp
            data.mocap_pos[model.body("observer").mocapid[0]] = position
            data.mocap_quat[model.body("observer").mocapid[0]] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            points = human_pose(clip["activity"], timestamp, clip["onset"] or 0,
                                clip["duration"], clip["placement"], clip["stature"])
            set_pose(model, data, points)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="rgb")
            rgb.append(renderer.render().copy())
            if depth_sample:
                renderer.enable_depth_rendering()
                depth.append(renderer.render().copy())
                renderer.disable_depth_rendering()
            camera_position = data.cam_xpos[camera_id].copy()
            camera_rotation = data.cam_xmat[camera_id].reshape(3, 3).copy()
            joints = np.stack(list(points.values()))
            camera_joints = (joints - camera_position) @ camera_rotation
            px = f * camera_joints[:, 0] / -camera_joints[:, 2] + config["width"] / 2
            py = f * camera_joints[:, 1] / camera_joints[:, 2] + config["height"] / 2
            inside = ((camera_joints[:, 2] < 0) & (px >= 0) & (px < config["width"])
                      & (py >= 0) & (py < config["height"]))
            blocked = np.zeros(len(joints), dtype=bool)
            for index in np.flatnonzero(inside):
                ray = joints[index] - camera_position
                fraction = mujoco.mj_ray(model, data, camera_position, ray, blockers, True, -1, geom_id)
                blocked[index] = 0 <= fraction < 1
            occlusion.append(blocked.mean())
            if depth_sample:
                row, col = config["height"] // 2, config["width"] // 2
                ray = camera_rotation @ np.array([(col + .5 - config["width"]/2) / f,
                                                  -(row + .5 - config["height"]/2) / f, -1])
                expected = mujoco.mj_ray(model, data, camera_position, ray, None, True, -1, geom_id)
                if expected > 0:
                    depth_error.append(abs(float(depth[-1][row, col]) - expected))
            poses.append([*position, yaw])
            transforms.append(np.column_stack((camera_rotation, camera_position)))
            people.append(joints)
            visibility.append(inside.mean())
            distance.append(np.linalg.norm(points["hips"] - camera_position))
    poses = np.array(poses)
    spacing = np.diff(timestamps, prepend=timestamps[0] - 1 / config["fps"])
    rate = np.diff(poses[:, 3], prepend=poses[0, 3]) / spacing
    velocity = np.diff(poses[:, :3], axis=0, prepend=poses[:1, :3]) / spacing[:, None]
    acceleration = np.diff(velocity, axis=0, prepend=velocity[:1, :]) / spacing[:, None]
    result = dict(rgb=np.stack(rgb), time_s=timestamps, gyro_z_rad_s=rate,
                  scripted_acceleration_world_m_s2=acceleration, scripted_velocity_world_m_s=velocity,
                  camera_to_world=np.array(transforms), human_joints_world=np.array(people),
                  joint_names=np.array(list(points)), in_frame_joint_fraction=visibility,
                  distance_m=distance, environment_occluded_joint_fraction=occlusion, intrinsics=[[f, 0, config["width"]/2],
                                                   [0, f, config["height"]/2], [0, 0, 1]])
    if depth_sample:
        result["depth_m"] = np.stack(depth)
        result["depth_center_ray_error_m"] = np.asarray(depth_error)
    return result


def validate(data, config, timestamps):
    expected = (len(timestamps), config["height"], config["width"], 3)
    if data["rgb"].shape != expected or data["rgb"].dtype != np.uint8:
        raise ValueError("Unexpected RGB shape or dtype")
    if not np.array_equal(data["time_s"], timestamps) or not np.all(np.diff(timestamps) > 0):
        raise ValueError("Invalid timestamps")
    if "depth_m" in data:
        depth = data["depth_m"]
        if (depth.shape != expected[:-1] or not np.isfinite(depth).all()
                or depth.min() <= 0 or np.array_equal(depth[0], depth[-1])):
            raise ValueError("Depth must be finite, positive and changing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--camera-test", action="store_true")
    args = parser.parse_args()
    config = read_config()
    clips = list(source_clips(config))
    for clip in clips:
        check_clip(clip, (config["frames"] - 1) / config["fps"])
    if args.camera_test:
        started = time.monotonic()
        clip = next(clip for clip in clips if clip["activity"] == "bend")
        data = record(config, clip, "turn", depth_sample=True)
        validate(data, config, np.array([0, 16, 22, 30, 38]) / config["fps"])
        errors = data["depth_center_ray_error_m"]
        if not len(errors) or errors.max() > .12:
            raise ValueError(f"Depth did not match camera-axis ray intersections: {errors}")
        if np.array_equal(data["rgb"][0], data["rgb"][-1]):
            raise ValueError("RGB sample did not change")
        atomic_npz(args.output / "camera_sample.npz", **data)
        atomic_json(args.output / "camera.json", {
            "backend": "MuJoCo EGL", "version": mujoco.__version__, "clip": clip,
            "rgb_shape": list(data["rgb"].shape), "depth_shape": list(data["depth_m"].shape),
            "depth_range_m": [float(data["depth_m"].min()), float(data["depth_m"].max())],
            "depth_center_ray_error_m": errors.tolist(),
            "elapsed_s": time.monotonic() - started,
        })
        return

    identity = hashlib.sha256()
    for path in ("pilot.json", "scene.py", "collect.py", "requirements.lock", "scripts/check_replay_geometry.py"):
        identity.update(Path(path).read_bytes())
    dataset = args.output / identity.hexdigest()[:16]
    manifest = {"schema": config["schema"], "dataset_id": dataset.name, "config": config,
                "source": "Original procedural stand-ins", "clips": clips, "episodes": []}
    timestamps = np.arange(config["frames"]) / config["fps"]
    for clip in clips:
        paired_joints = None
        for condition in config["conditions"]:
            path = dataset / f"{clip['id']}-{condition}.npz"
            write = True
            if path.exists():
                try:
                    with np.load(path, allow_pickle=False) as payload:
                        data = dict(payload)
                    validate(data, config, timestamps)
                    write = False
                except (ValueError, OSError, KeyError):
                    data = record(config, clip, condition)
            else:
                data = record(config, clip, condition)
            validate(data, config, timestamps)
            joints = data["human_joints_world"]
            if paired_joints is not None and not np.array_equal(paired_joints, joints):
                raise ValueError(f"Matched replay mismatch for {clip['id']}")
            paired_joints = joints
            if write:
                atomic_npz(path, **data)
            manifest["episodes"].append({"file": path.name, "clip_id": clip["id"], "condition": condition})
        print(f"Validated {clip['id']}", flush=True)
    atomic_json(dataset / "manifest.json", manifest)
    print(dataset)


if __name__ == "__main__":
    main()
