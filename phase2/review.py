"""Validate Phase 2 captures and export compact review material."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from common import atomic_json


def read(path):
    return json.loads(path.read_text())


def contact_review(directory):
    index = read(directory / "manifest.json")
    audit = read(directory / "audit.json")
    result = {"grip": index["grip"], "foot_and_floor_shape_materials": audit["foot_and_world_shapes"],
              "episodes": {}}
    for episode in index["episodes"]:
        data = read(directory / episode["trace"])
        trace = data["trace"]
        loaded = np.array([x["foot_normal_load_n"] for x in trace])
        foot_speed = np.array([x["foot_horizontal_speed_m_s"] for x in trace])
        measured_speed = np.linalg.norm([x["velocity_b_m_s"][:2] for x in trace], axis=1)
        loaded_speed = foot_speed[loaded > 20]
        if not len(loaded_speed):
            raise ValueError(f"No foot loads in {episode['id']}")
        confirmation = next((event for event in data["events"] if event["event"] == "measured_stop"), None)
        request = next((event for event in data["events"] if event["event"] == "commanded_stop_requested"), None)
        result["episodes"][episode["id"]] = {
            "events": data["events"], "stop_path_length_m": data["stop_path_length_m"],
            "stop_latency_s": confirmation["time_s"] - request["time_s"] if confirmation and request else None,
            "maximum_base_planar_speed_m_s": float(measured_speed.max()),
            "maximum_loaded_ankle_proxy_speed_m_s": float(loaded_speed.max()),
            "mean_loaded_ankle_proxy_speed_m_s": float(loaded_speed.mean()),
            "median_total_normal_load_n": float(np.median(loaded.sum(axis=1))),
            "maximum_joint_effort_limits_reached": max(row["saturated_joints"] for row in trace),
            "robot_termination": any(row["reset"] for row in trace),
        }
    return result


def compare_urdf(audit, urdf):
    joints = {joint.get("name"): joint.find("limit") for joint in ET.parse(urdf).getroot().findall("joint")
              if joint.get("type") != "fixed"}
    authored = set(audit["joint_order"])
    common = {}
    for name in sorted(authored & joints.keys()):
        attr = joints[name].attrib if joints[name] is not None else {}
        common[name] = {"official_urdf": {key: float(value) for key, value in attr.items()},
                        "newton": audit["joint_comparison"][name]}
    return {"reference_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
            "reference_joint_count": len(joints), "runtime_joint_count": len(authored),
            "reference_only": sorted(joints.keys() - authored), "runtime_only": sorted(authored - joints.keys()),
            "common": common}


def armchair_review(directory, samples, settings):
    manifest = read(directory / "manifest.json")
    if len(manifest["episodes"]) != 9:
        raise ValueError("Expected nine armchair clips")
    humans, robots, results = {}, {}, {}
    sheet = Image.new("RGB", (320 * 4, 265 * 9), "#161a22")
    for index, episode in enumerate(manifest["episodes"]):
        metadata = read(directory / episode["trace"])
        motion = metadata["motion"]
        condition = episode["id"].rsplit("-", 1)[-1]
        with np.load(directory / episode["capture"], allow_pickle=False) as data:
            rgb, time_s, camera, joints = (data[key] for key in ("rgb", "time_s", "camera_pose_w_xyzw", "human_joints_w_m"))
        if (len(rgb) != 60 or rgb.shape[1:] != (240, 320, 3) or not np.allclose(np.diff(time_s), .06)
                or np.array_equal(rgb[0], rgb[-1]) or any(x["reset"] for x in metadata["trace"])):
            raise ValueError(f"Invalid synchronized recording: {episode['id']}")
        matched = humans.setdefault(motion, (time_s, joints))
        if not np.array_equal(matched[0], time_s) or not np.array_equal(matched[1], joints):
            raise ValueError(f"Human replay differs across conditions: {episode['id']}")
        baseline = robots.setdefault(condition, camera)
        position_difference = np.linalg.norm(baseline[:, :3] - camera[:, :3], axis=1)
        norm = np.linalg.norm(baseline[:, 3:], axis=1) * np.linalg.norm(camera[:, 3:], axis=1)
        angle_difference = 2 * np.arccos(np.clip(np.abs((baseline[:, 3:] * camera[:, 3:]).sum(axis=1)) / norm, 0, 1))
        exact_match = bool(position_difference.max() <= .001 and angle_difference.max() <= .002)
        vector = joints - camera[:, None, :3]
        transform = Rotation.from_quat(camera[:, 3:]).inv().as_matrix()
        forward, left, up = np.einsum("tij,tkj->itk", transform, vector)
        calibration = np.asarray(metadata["intrinsics"])
        x = calibration[0, 2] - calibration[0, 0] * left / forward
        y = calibration[1, 2] - calibration[1, 1] * up / forward
        visible = (forward > 0) & (x >= 0) & (x < 320) & (y >= 0) & (y < 240)
        events = metadata["onset_rest"]
        results[episode["id"]] = {"frames": len(rgb), "camera_rate_hz": 1 / float(np.median(np.diff(time_s))),
            "in_frame_joint_fraction_mean": float(visible.mean()),
            "in_frame_joint_fraction_minimum": float(visible.mean(axis=1).min()),
            "mean_camera_to_pelvis_m": float(np.linalg.norm(vector[:, 0], axis=1).mean()),
            "fixed_camera_gate_passed": exact_match,
            "camera_position_delta_between_actions_m": float(position_difference.max()),
            "camera_orientation_delta_between_actions_rad": float(angle_difference.max()),
            "maximum_human_center_error_m": metadata["human_placement_error_m"]}
        if float(visible.mean()) < .80:
            raise ValueError(f"Poor framing for {episode['id']}: {visible.mean():.1%}")
        for column, t in enumerate([.02, events["onset_s"], (events["onset_s"] + events["rest_s"]) / 2, 2.72]):
            frame = int(np.argmin(np.abs(time_s - t)))
            x0, y0 = 320 * column, 265 * index
            sheet.paste(Image.fromarray(rgb[frame]), (x0, y0 + 24))
            ImageDraw.Draw(sheet).text((x0 + 6, y0 + 4), f"{episode['id']} | {time_s[frame]:.2f} s", fill="white")
        if episode["id"] == "sideways_fall-walk":
            frames = [Image.fromarray(image) for image in rgb]
            frames[0].save(samples / "armchair-fall-walk.gif", save_all=True, append_images=frames[1:],
                           duration=round(1000 * float(np.median(np.diff(time_s)))), loop=0, optimize=True)
    sheet.save(samples / "armchair-nine-clip-review.jpg", quality=83)
    return {"source_type": "synthetic authored kinematic motion", "seed": settings["seed"],
            "comparisons": results, "geometry": read(directory / "geometry.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--reference-urdf", type=Path, required=True)
    parser.add_argument("--armchair", default="armchair-v2")
    parser.add_argument("--output", type=Path, default=Path("phase2/results"))
    parser.add_argument("--samples", type=Path, default=Path("phase2/samples"))
    args = parser.parse_args()
    args.samples.mkdir(parents=True, exist_ok=True)
    audit = read(args.runs / "contact-nominal" / "audit.json")
    audit["official_29dof_comparison"] = compare_urdf(audit, args.reference_urdf)
    atomic_json(args.output / "g1-audit.json", audit)
    atomic_json(args.output / "contact-stops.json", {key: contact_review(args.runs / f"contact-{key}")
                                                    for key in ("nominal", "lower")})
    settings = read(args.runs / args.armchair / "manifest.json")["settings"]
    atomic_json(args.output / "armchair-review.json", armchair_review(args.runs / args.armchair, args.samples, settings))


if __name__ == "__main__":
    main()
