"""Validate a matched G1 replay and make a contact sheet for review."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from common import atomic_json

CONDITIONS = ("stand", "walk", "turn")


def review(directory):
    metadata = json.loads((directory / "g1-motion.json").read_text())
    source = metadata["human_source"]
    fx, fy = np.diag(metadata["intrinsics"])[:2]
    cx, cy = np.asarray(metadata["intrinsics"])[:2, 2]
    comparison = None
    rows, findings = [], {}
    for condition in CONDITIONS:
        trace = metadata["traces"][condition]
        if any(row["reset"] for row in trace):
            raise ValueError(f"{condition}: G1 reset partway through the replay")
        with np.load(directory / f"g1-{condition}.npz", allow_pickle=False) as archive:
            frames, times, joints, camera = (archive[key] for key in
                                            ("rgb", "time_s", "human_joints_w_m", "camera_pose_w_xyzw"))
        if (frames.shape != (42, 240, 320, 3) or frames.dtype != np.uint8 or len(times) != 42
                or np.any(np.diff(times) <= 0) or np.array_equal(frames[0], frames[-1])):
            raise ValueError(f"{condition}: invalid or static camera recording")
        if comparison is None:
            comparison = times, joints
        elif not all(np.array_equal(a, b) for a, b in zip(comparison, (times, joints), strict=True)):
            raise ValueError(f"{condition}: human trajectory is different from the first recording")
        relative = joints - camera[:, None, :3]
        axes = Rotation.from_quat(camera[:, 3:]).inv().as_matrix()
        coords = np.einsum("tij,tkj->tki", axes, relative)
        depth = coords[:, :, 0]
        x = cx - fx * coords[:, :, 1] / depth
        y = cy - fy * coords[:, :, 2] / depth
        visible = (depth > 0) & (x >= 0) & (x < 320) & (y >= 0) & (y < 240)
        if np.mean(visible) < .6:
            raise ValueError(f"{condition}: fewer than 60% of body joints project inside the frame on average")
        midpoint = (source["onset"] + source["duration"] / 2
                    if source["onset"] is not None else np.median(times))
        times_to_review = [0, midpoint, times[-1]]
        indices = [int(np.argmin(np.abs(times - result))) for result in times_to_review]
        row = Image.new("RGB", (960, 260), "#151921")
        label = ImageDraw.Draw(row)
        for col, index in enumerate(indices):
            x_coord = 320 * col
            row.paste(Image.fromarray(frames[index]), (x_coord, 20))
            label.text((x_coord + 6, 3), f"{condition} | {times[index]:.2f} s", fill="white")
        rows.append(row)
        findings[condition] = {"frames": len(times), "mean_in_frame_joint_fraction": float(visible.mean()),
                               "median_sample_interval_s": float(np.median(np.diff(times)))}
    sheet = Image.new("RGB", (960, 260 * len(rows)))
    for i, row in enumerate(rows):
        sheet.paste(row, (0, 260 * i))
    sheet.save(directory / "review.jpg", quality=90)
    atomic_json(directory / "review.json", {"source": source["id"], "conditions": findings,
                                          "matched_world_joints_and_timestamps": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    review(args.directory)


if __name__ == "__main__":
    main()
