"""Original kinematic armchair transfer motions and geometric preflight."""
import numpy as np

from scripts.check_replay_geometry import capsule_clearance

CHAIR_X = 3.35
SEAT_TOP = .44
FURNITURE = {
    "seat": ((CHAIR_X, -.04, .39), (.72, .48, .10), (.29, .41, .44)),
    "back": ((CHAIR_X, -.30, .74), (.72, .08, .80), (.29, .41, .44)),
    "left_arm": ((CHAIR_X - .42, .03, .60), (.12, .60, .14), (.35, .48, .50)),
    "right_arm": ((CHAIR_X + .42, .03, .60), (.12, .60, .14), (.35, .48, .50)),
    "wall": ((6., 0., 1.5), (.14, 8., 3.), (.64, .69, .65)),
    "side_wall": ((2., 3.6, 1.5), (8., .14, 3.), (.56, .65, .72)),
}
for side, x in (("left", -.29), ("right", .29)):
    for end, y in (("front", .15), ("rear", -.23)):
        FURNITURE[f"leg_{side}_{end}"] = ((CHAIR_X + x, y, .17), (.08, .08, .34), (.25, .34, .37))


def face_observer(point):
    x, y, z = point
    return np.array([CHAIR_X - y, x - CHAIR_X, z])


# A quarter-turn keeps fixture bounds axis aligned and makes the lateral fall visible.
FURNITURE = {name: (tuple(face_observer(position)), (size[1], size[0], size[2]), color)
             if name in ("seat", "back", "left_arm", "right_arm") or name.startswith("leg_") else (position, size, color)
             for name, (position, size, color) in FURNITURE.items()}
PARTS = {
    "torso": ("lower_torso", "shoulders", .14, .35, (.16, .46, .68)),
    "head": ("neck", "head", .105, .14, (.66, .49, .37)),
}
for side in ("left", "right"):
    PARTS.update({
        f"{side}_arm": (f"{side}_shoulder", f"{side}_hand", .055, .49, (.16, .46, .68)),
        f"{side}_thigh": (f"{side}_hip", f"{side}_knee", .068, .44, (.26, .30, .38)),
        f"{side}_shin": (f"{side}_knee", f"{side}_foot", .058, .40, (.26, .30, .38)),
    })
TRAJECTORIES = {
    "normal_rise": {"onset_s": .65, "rest_s": 2.13, "activity": "normal_rise"},
    "controlled_return": {"onset_s": .65, "rest_s": 2.22, "activity": "controlled_return"},
    "sideways_fall": {"onset_s": 1.45, "rest_s": 2.49, "activity": "fall_observed"},
}


def step(t, start, end):
    u = np.clip((t - start) / (end - start), 0, 1)
    return u * u * (3 - 2 * u)


def knee_between(hip, foot):
    delta = foot - hip
    distance = np.linalg.norm(delta)
    axis = delta / distance
    forward = np.array([0., 1., 0.])
    bend = forward - np.dot(forward, axis) * axis
    bend /= np.linalg.norm(bend)
    along = (.44**2 - .40**2 + distance**2) / (2 * distance)
    reach = .44**2 - along**2
    if reach < 0:
        raise ValueError(f"Unreachable ankle target at distance {distance:.3f} m")
    return hip + along * axis + np.sqrt(reach) * bend


def pose(name, t):
    move = step(t, .65, 2.13)
    if name != "normal_rise":
        move = .70 * step(t, .65, 1.45)
    if name == "controlled_return":
        move *= 1 - step(t, 1.48, 2.22)
    fall = step(t, 1.45, 2.49) if name == "sideways_fall" else 0.
    advance = step(t, 1.45, 1.93) if name == "sideways_fall" else 0.
    roll = np.pi / 2 * fall
    hip = np.array([CHAIR_X + .63 * fall, .14 + .41 * move + .31 * advance,
                    (.52 + .345 * move) * (1 - fall) + .153 * fall])
    forward_lean = .35 * np.sin(np.pi * move) * (1 - fall)
    upright = np.array([np.sin(roll), np.sin(forward_lean) * np.cos(roll),
                        np.cos(forward_lean) * np.cos(roll)])
    lateral = np.array([np.cos(roll / 2), 0., -np.sin(roll / 2)])
    shoulder = hip + .41 * upright
    result = {"hips": hip, "lower_torso": hip + .06 * upright, "shoulders": shoulder,
              "neck": shoulder + .08 * upright, "head": shoulder + .22 * upright}
    for side, sign in (("left", -1), ("right", 1)):
        pelvis = hip + sign * .12 * lateral
        arm = shoulder + sign * .175 * np.array([np.cos(.30 * roll), 0., -np.sin(.30 * roll)])
        ankle = np.array([CHAIR_X + sign * .12 + (.39 if sign > 0 else .20) * advance,
                          .65 + .26 * advance, .058])
        if fall:
            ankle = ankle * (1 - fall) + fall * np.array([CHAIR_X - .01, .75 + .19 * sign, .070])
        knee = knee_between(pelvis, ankle)
        reach = np.array([sign * (.03 + .20 * fall), .21 + .12 * fall, -.47 + .50 * fall])
        hand = arm + .49 * reach / np.linalg.norm(reach)
        result.update({f"{side}_hip": pelvis, f"{side}_knee": knee, f"{side}_foot": ankle,
                       f"{side}_shoulder": arm, f"{side}_hand": hand})
    return {key: face_observer(value) for key, value in result.items()}


def preflight(name, duration):
    times = np.unique(np.r_[np.linspace(0, duration, int(np.ceil(duration * 200)) + 1),
                            TRAJECTORIES[name]["onset_s"], TRAJECTORIES[name]["rest_s"]])
    poses = [pose(name, t) for t in times]
    a = np.stack([[p[part[0]] for part in PARTS.values()] for p in poses])
    b = np.stack([[p[part[1]] for part in PARTS.values()] for p in poses])
    radii = np.array([part[2] for part in PARTS.values()])
    check = {"samples": len(times), "minimum_clearance_m": {}}
    for fixture, (center, size, _) in FURNITURE.items():
        margins = capsule_clearance(a, b, radii, center, size)
        frame, part = np.unravel_index(np.argmin(margins), margins.shape)
        gap = float(margins[frame, part])
        check["minimum_clearance_m"][fixture] = gap
        if gap < -.001:
            raise ValueError(f"{name}: {list(PARTS)[part]} overlaps {fixture} by {-gap:.4f} m at {times[frame]:.3f}s")
    floor = np.minimum(a[..., 2], b[..., 2]) - radii
    check["minimum_clearance_m"]["floor"] = float(floor.min())
    if floor.min() < -.001:
        frame, part = np.unravel_index(np.argmin(floor), floor.shape)
        raise ValueError(f"{name}: {list(PARTS)[part]} penetrates floor by {-floor[frame, part]:.3f} m at {times[frame]:.3f}s")
    if name != "sideways_fall":
        for side in ("left", "right"):
            feet = np.stack([p[f"{side}_foot"] for p in poses])
            if not np.array_equal(feet, np.repeat(feet[:1], len(feet), axis=0)):
                raise ValueError(f"{name}: planted foot moved")
    return check
