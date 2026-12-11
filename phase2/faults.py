"""Produce deterministic, causal single-factor sensor perturbations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from common import atomic_json, atomic_npz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source_manifest = (args.capture / "manifest.json").read_bytes()
    manifest = json.loads(source_manifest)
    records = []
    for episode in manifest["episodes"]:
        trace = json.loads((args.capture / episode["trace"]).read_text())["trace"]
        sample_time = np.array([row["time_s"] for row in trace])
        gyro = np.array([row["imu_gyro_b_rad_s"] for row in trace])
        accelerometer = np.array([row["imu_acceleration_b_m_s2"] for row in trace])
        q = np.array([row["joint_position_rad"] for row in trace])
        dq = np.array([row["joint_velocity_rad_s"] for row in trace])
        with np.load(args.capture / episode["capture"], allow_pickle=False) as data:
            frame_time = data["time_s"]
        camera_keep = np.arange(len(frame_time)) % 5 != 4
        delay = .12
        delay_index = np.searchsorted(sample_time, sample_time - delay + 1e-10, side="right") - 1
        valid = delay_index >= 0
        default = {"observer_time_s": sample_time, "feedback_source_time_s": sample_time,
                   "feedback_valid": np.ones(len(gyro), dtype=bool), "gyro_rad_s": gyro,
                   "accelerometer_m_s2": accelerometer, "joint_position_rad": q, "joint_velocity_rad_s": dq,
                   "camera_source_index": np.arange(len(frame_time)), "camera_capture_time_s": frame_time}
        bias = default | {"gyro_rad_s": gyro + [0., 0., .08]}
        delayed = default | {"feedback_source_time_s": np.where(valid, sample_time[delay_index], -1.),
                             "feedback_valid": valid}
        for key in ("gyro_rad_s", "accelerometer_m_s2", "joint_position_rad", "joint_velocity_rad_s"):
            delayed[key] = np.where(valid[:, None], default[key][delay_index], 0.)
        camera_drop = default | {"camera_source_index": np.flatnonzero(camera_keep),
                                 "camera_capture_time_s": frame_time[camera_keep]}
        for kind, stream in (("gyro-bias", bias), ("feedback-delay", delayed), ("rgb-drop", camera_drop)):
            relative = f"{episode['id']}-{kind}.npz"
            atomic_npz(args.output / relative, **stream)
            records.append({"episode": episode["id"], "fault": kind, "stream": relative,
                            "rgb_source": episode["capture"], "kept_frames": len(stream["camera_source_index"]),
                            "valid_feedback_samples": int(stream["feedback_valid"].sum())})
    atomic_json(args.output / "manifest.json", {"source_sha256": hashlib.sha256(source_manifest).hexdigest(),
                "settings": {"gyro_z_bias_rad_s": .08, "feedback_delay_s": .12, "drop_every_nth_rgb": 5},
                "invalid_feedback_source_time_s": -1, "episodes": records})


if __name__ == "__main__":
    main()
