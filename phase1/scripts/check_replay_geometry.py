"""Check procedural body capsules against the same furniture in both renderers."""
import argparse
from pathlib import Path

import numpy as np

from common import atomic_json, read_config
from scene import PARTS, ROOM_FIXTURES, SEAT_TOP, human_pose

GEOMETRY_TOLERANCE_M = .001


def capsule_clearance(starts, ends, radii, center, size):
    """Compute signed clearance between each capsule and a static axis-aligned box."""
    low = np.asarray(center) - np.asarray(size) / 2
    high = np.asarray(center) + np.asarray(size) / 2
    direction = ends - starts
    parallel = np.abs(direction) < 1e-12
    numerators = np.stack((low - starts, high - starts), axis=-2)
    crossings = np.divide(numerators, direction[..., None, :], out=np.zeros_like(numerators),
                          where=~parallel[..., None, :])
    crossings = crossings.reshape(*direction.shape[:-1], 6)
    bounds = np.sort(np.concatenate([np.zeros_like(crossings[..., :1]),
                                     np.clip(crossings, 0, 1),
                                     np.ones_like(crossings[..., :1])], axis=-1), axis=-1)
    pos = starts[..., None, :]
    delta = direction[..., None, :]
    lower, upper = bounds[..., :-1], bounds[..., 1:]
    midpoint = pos + delta * ((lower + upper) / 2)[..., None]
    below, above = midpoint < low, midpoint > high
    residual = np.where(below, pos - low, np.where(above, pos - high, 0))
    slope = np.where(below | above, delta, 0)
    speed_sq = np.sum(slope**2, axis=-1)
    nearest = np.divide(-np.sum(slope * residual, axis=-1), speed_sq,
                        out=lower.copy(), where=speed_sq > 0)
    nearest = np.clip(nearest, lower, upper)
    points = pos + delta * nearest[..., None]
    error = points - np.clip(points, low, high)
    return np.min(np.linalg.norm(error, axis=-1), axis=-1) - radii


def check_clip(clip, end_s, fixed_stature=False):
    stature = 1. if fixed_stature else clip["stature"]
    samples = np.linspace(0, end_s, int(np.ceil(end_s * 200)) + 1)
    boundaries = [clip[key] for key in ("onset", "rest") if clip[key] is not None]
    timestamps = np.unique(np.r_[samples, boundaries])
    poses = [human_pose(clip["activity"], t, clip["onset"] or 0., clip["duration"],
                        clip["placement"], stature) for t in timestamps]
    starts = np.stack([[pose[part[0]] for part in PARTS.values()] for pose in poses])
    ends = np.stack([[pose[part[1]] for part in PARTS.values()] for pose in poses])
    radii = np.array([part[2] for part in PARTS.values()])
    clearances = {}
    for fixture, (center, size, _) in ROOM_FIXTURES.items():
        clearance = capsule_clearance(starts, ends, radii, center, size)
        clearances[fixture] = float(clearance.min())
        sit = clip["activity"] == "quick_sit"
        tolerance = GEOMETRY_TOLERANCE_M if sit and fixture == "chair_seat" else 0.
        if clearance.min() < -tolerance:
            frame, part = np.unravel_index(np.argmin(clearance), clearance.shape)
            raise ValueError(f"{clip['id']}: {list(PARTS)[part]} overlaps {fixture} by "
                             f"{-clearance[frame, part]:.3f} m at {timestamps[frame]:.3f} s")
    floor = np.minimum(starts[..., 2], ends[..., 2]) - radii
    if floor.min() < -GEOMETRY_TOLERANCE_M:
        raise ValueError(f"{clip['id']}: body capsule penetrates the floor")
    result = {"clip_id": clip["id"], "pose_samples": len(timestamps), "minimum_floor_clearance_m": float(floor.min()),
              "minimum_fixture_clearance_m": clearances}
    if clip["activity"] == "quick_sit":
        rest = poses[np.searchsorted(timestamps, clip["rest"])]
        seat_gap = float(rest["lower_torso"][2] - PARTS["torso"][2] - SEAT_TOP)
        feet = np.stack([[pose[f"{side}_foot"] for side in ("left", "right")] for pose in poses])
        foot_drift = float(np.max(np.linalg.norm(feet - feet[0], axis=-1)))
        if abs(seat_gap) > GEOMETRY_TOLERANCE_M or foot_drift > GEOMETRY_TOLERANCE_M:
            raise ValueError(f"{clip['id']}: seat gap {seat_gap:.4f} m, foot drift {foot_drift:.4f} m")
        result.update(seated_support_gap_m=seat_gap, planted_foot_drift_m=foot_drift)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from collect import source_clips

    config = read_config()
    clips = list(source_clips(config))
    end_s = (config["frames"] - 1) / config["fps"]
    results = {backend: [check_clip(clip, end_s, fixed_stature=fixed) for clip in clips]
               for backend, fixed in (("mujoco", False), ("newton", True))}
    atomic_json(args.output, results)
    print(f"Validated {len(clips)} sources for each backend at 200 Hz")


if __name__ == "__main__":
    main()
