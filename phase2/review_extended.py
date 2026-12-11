"""Verify synchronized extended scenarios and quantify geometric occlusion."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from common import atomic_json
from phase2.scenarios import EXTENDED, room


def box_occlusion(origin, target, center, size):
    delta = target - origin[:, None, :]
    low = np.asarray(center) - np.asarray(size) / 2
    high = np.asarray(center) + np.asarray(size) / 2
    parallel = np.abs(delta) < 1e-9
    safe_delta = np.where(parallel, 1., delta)
    entry = (low - origin[:, None, :]) / safe_delta
    exit = (high - origin[:, None, :]) / safe_delta
    inside = (origin[:, None, :] >= low) & (origin[:, None, :] <= high)
    near = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(entry, exit))
    far = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(entry, exit))
    first, last = near.max(axis=-1), far.min(axis=-1)
    return (first < .999) & (last > 0) & (first <= last)


def report(root, sample):
    comparisons = {}
    sources = {}
    sheet_order = [(name, "walk") for name in EXTENDED]
    sheet = Image.new("RGB", (960, 260 * len(sheet_order)), "#171c25")
    draw = ImageDraw.Draw(sheet)
    for family, count in (("walker", 9), ("table", 6), ("floor", 6), ("challenge", 3)):
        run_name = f"extended-{family}"
        if family in ("floor", "challenge"):
            run_name += "-v2"
        directory = root / run_name
        index = json.loads((directory / "manifest.json").read_text())
        if len(index["episodes"]) != count:
            raise ValueError(f"Unexpected episode count: {family}")
        if family == "challenge" and index["grip"] != "lower":
            raise ValueError("Challenge must use the lower-grip setting")
        for item in index["episodes"]:
            trace = json.loads((directory / item["trace"]).read_text())
            name = trace["motion"]
            condition = item["id"].rsplit("-", 1)[-1]
            with np.load(directory / item["capture"], allow_pickle=False) as payload:
                rgb, time, camera, joints, walker = (payload[key] for key in
                    ("rgb", "time_s", "camera_pose_w_xyzw", "human_joints_w_m", "walker_world_position_yaw"))
            if (rgb.shape != (60, 240, 320, 3) or not np.allclose(np.diff(time), .06)
                    or any(row["reset"] for row in trace["trace"]) or not np.isfinite(joints).all()):
                raise ValueError(f"Incomplete synchronized capture: {item['id']}")
            first = sources.setdefault(name, (time, joints, walker))
            if not all(np.array_equal(a, b) for a, b in zip(first, (time, joints, walker), strict=True)):
                raise ValueError(f"Matched human or walker motion changed: {item['id']}")
            world = joints - camera[:, None, :3]
            axes = Rotation.from_quat(camera[:, 3:]).inv().as_matrix()
            forward, left, up = np.einsum("tij,tkj->itk", axes, world)
            intrinsics = np.asarray(trace["intrinsics"])
            with np.errstate(divide="ignore", invalid="ignore"):
                x = intrinsics[0, 2] - intrinsics[0, 0] * left / forward
                y = intrinsics[1, 2] - intrinsics[1, 1] * up / forward
            in_frame = (forward > 0) & (x >= 0) & (x < 320) & (y >= 0) & (y < 240)
            blocked = np.zeros_like(in_frame)
            for center, size, _ in room(name).values():
                blocked |= box_occlusion(camera[:, :3], joints, center, size)
            occlusion = float((in_frame & blocked).mean())
            if family == "challenge" and not .04 <= occlusion <= .60:
                raise ValueError(f"Combined challenge is not partially occluded: {item['id']} {occlusion:.1%}")
            comparisons[item["id"]] = {
                "split": EXTENDED[name].get("split", "integration-only"), "grip": index["grip"],
                "source_id": trace["human_source_id"], "camera_rate_hz": 1 / float(np.median(np.diff(time))),
                "frames": len(rgb), "in_frame_joint_fraction": float(in_frame.mean()),
                "oracle_static_occlusion_fraction": occlusion,
                "mean_camera_to_pelvis_m": float(np.linalg.norm(world[:, 0], axis=1).mean()),
                "label": EXTENDED[name],
            }
            if condition == "walk":
                row = sheet_order.index((name, condition))
                for col, at in enumerate((.02, 1.98, 3.42)):
                    i = int(np.argmin(np.abs(time - at)))
                    sheet.paste(Image.fromarray(rgb[i]), (320 * col, 260 * row + 20))
                    draw.text((320 * col + 6, 260 * row + 3), f"{name} | {time[i]:.2f} s", fill="white")
    floor, lying = sources["already_on_floor"][1], sources["intentional_lie"][1]
    if not np.allclose(floor[-1], lying[-1], atol=.001) or not np.allclose(floor[0], floor[-1]):
        raise ValueError("Matching floor-state control failed")
    sample.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sample, quality=84)
    return {"episodes": comparisons, "independent_authored_source_ids": len(sources),
            "floor_end_pose_matched": True,
            "occlusion_note": "Static fixture intersections with projected joint rays. Ground-truth diagnostic only."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sample", type=Path)
    args = parser.parse_args()
    atomic_json(args.output, report(args.root, args.sample))


if __name__ == "__main__":
    main()
