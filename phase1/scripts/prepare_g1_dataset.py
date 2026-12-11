"""Convert validated Newton recordings into matched temporal-model inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from common import atomic_json, atomic_npz, read_config


def feedback_values(samples):
    fields = (("imu_gyro_b_rad_s", 1), ("imu_acceleration_b_m_s2", 10),
              ("joint_position_rad", 3), ("joint_velocity_rad_s", 10))
    return np.concatenate([np.asarray([sample[key] for sample in samples], dtype=np.float32) / scale
                           for key, scale in fields], axis=1)


def make_episode(raw, trace, intrinsics):
    times = raw["time_s"]
    trace_times = np.array([sample["time_s"] for sample in trace])
    indexes = np.searchsorted(trace_times, times)
    if not np.array_equal(trace_times[indexes], times) or not np.allclose(np.diff(times), .06):
        raise ValueError("Telemetry and images do not share the expected simulation clock")
    if any(item["reset"] for item in trace):
        raise ValueError("Simulator reset during capture")
    imu = feedback_values([trace[index] for index in indexes])
    joints = raw["human_joints_w_m"]
    camera = raw["camera_pose_w_xyzw"]
    displacement = joints - camera[:, None, :3]
    axes = Rotation.from_quat(camera[:, 3:]).inv().as_matrix()
    forward, left, up = np.einsum("tij,tkj->itk", axes, displacement)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = intrinsics[0, 2] - intrinsics[0, 0] * left / forward
        y = intrinsics[1, 2] - intrinsics[1, 1] * up / forward
    in_frame = (forward > 0) & (x >= 0) & (x < 320) & (y >= 0) & (y < 240)
    return {"rgb": raw["rgb"], "time_s": times, "gyro_z_rad_s": imu[:, 2], "robot_feedback": imu,
            "intrinsics": intrinsics, "in_frame_joint_fraction": in_frame.mean(axis=1),
            "distance_m": np.linalg.norm(displacement[:, 0], axis=1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    index = json.loads((args.capture / "manifest.json").read_text())
    config = read_config()
    config.update(fps=50 / 3, feedback_channels=80, source="Newton G1 torso camera and IMU")
    revision = hashlib.sha256(Path(__file__).read_bytes())
    revision.update(json.dumps(index, sort_keys=True).encode())
    data = []
    clips = {}
    paired = {}
    for item in index["episodes"]:
        telemetry = json.loads((args.capture / item["telemetry"]).read_text())
        clip = telemetry["human_source"]
        if clip["id"] != item["clip_id"] or clip["split"] != item["split"]:
            raise ValueError("Source metadata does not match the capture manifest")
        clips[clip["id"]] = clip
        path = args.capture / item["rgb"]
        revision.update(path.read_bytes())
        trace = telemetry["traces"][item["condition"]]
        revision.update(json.dumps(trace, sort_keys=True).encode())
        with np.load(path, allow_pickle=False) as raw:
            expected = paired.setdefault(clip["id"], (raw["time_s"], raw["human_joints_w_m"]))
            if not all(np.array_equal(a, raw[key]) for a, key in
                       zip(expected, ("time_s", "human_joints_w_m"), strict=True)):
                raise ValueError(f"Replay pairing failed for {clip['id']}")
            observation = make_episode(raw, trace, np.asarray(telemetry["intrinsics"]))
        if (observation["rgb"].shape != (42, 240, 320, 3)
                or observation["robot_feedback"].shape != (42, config["feedback_channels"])
                or not np.isfinite(observation["robot_feedback"]).all()):
            raise ValueError(f"Invalid inputs for {path}")
        data.append(({"file": f"{clip['id']}-{item['condition']}.npz",
                      "clip_id": clip["id"], "condition": item["condition"]}, observation))
    if len(clips) != 18 or len(data) != 54:
        raise ValueError("Expected 18 sources and 54 renderings")
    dataset_id = f"g1-{revision.hexdigest()[:12]}"
    output = args.output / dataset_id
    for item, observation in data:
        atomic_npz(output / item["file"], **observation)
    atomic_json(output / "manifest.json", {"schema": 2, "dataset_id": dataset_id, "config": config,
                 "capture_revision": index["geometry_revision"], "controller_sha256": index["controller_sha256"],
                 "clips": list(clips.values()), "episodes": [item for item, _ in data]})
    print(output)


if __name__ == "__main__":
    main()
