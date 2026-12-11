"""Authored walker, reach and floor-state extensions to the Phase 2 pilot."""
import numpy as np

from phase2.armchair import CHAIR_X, PARTS, face_observer, knee_between, step
from scripts.check_replay_geometry import capsule_clearance

EXTENDED = {
    "walker_turn": {"onset_s": .8, "rest_s": 2.32, "activity": "walker_turn", "room": "walker"},
    "walker_recovery": {"onset_s": 1.5, "rest_s": 2.85, "activity": "protective_step", "room": "walker"},
    "walker_recovery_challenge": {"onset_s": 1.68, "rest_s": 3.15, "activity": "protective_step",
                                   "room": "challenge", "split": "held-out-integration"},
    "walker_fall": {"onset_s": 1.65, "rest_s": 2.65, "activity": "fall_observed", "room": "walker"},
    "reach_recover": {"onset_s": .85, "rest_s": 2.85, "activity": "reach_and_recover", "room": "table"},
    "reach_fall": {"onset_s": 1.65, "rest_s": 2.65, "activity": "fall_observed", "room": "table"},
    "already_on_floor": {"onset_s": None, "rest_s": 0., "activity": "person_on_floor_cause_unknown", "room": "floor"},
    "intentional_lie": {"onset_s": .85, "rest_s": 3.17, "activity": "intentional_lying_down", "room": "floor"},
}
WALLS = {"back_wall": ((6., 0., 1.5), (.14, 8., 3.), (.64, .69, .65)),
         "side_wall": ((2., 3.6, 1.5), (8., .14, 3.), (.56, .65, .72))}
TABLE = {"table_top": ((2.91, .56, .73), (.55, .50, .08), (.45, .35, .28))}
for i, x in enumerate((2.69, 3.13)):
    for j, y in enumerate((.75, .37)):
        TABLE[f"table_leg_{i}{j}"] = ((x, y, .345), (.06, .06, .69), (.45, .35, .28))


def room(name):
    kind = EXTENDED[name]["room"]
    if kind == "challenge":
        return WALLS | {"partition": ((2.04, -.24, .60), (.10, .24, 1.2), (.42, .46, .49))}
    return WALLS | (TABLE if kind == "table" else {})


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def walker(name, t):
    if EXTENDED[name]["room"] not in ("walker", "challenge"):
        return {}
    time = min(t, 1.65) if name == "walker_fall" else t
    challenge = name == "walker_recovery_challenge"
    progress = step(time, .96 if challenge else .8, 2.52 if challenge else 2.32)
    yaw = (.31 if challenge else .42) * progress
    center = np.array([CHAIR_X, .11 * progress, 0.])
    rot = rotation(yaw)
    props = {}
    for side, sign in (("left", -1), ("right", 1)):
        # Open rear frame, two uprights per side plus grip rails.
        for end, y in (("rear", .28), ("front", .76)):
            props[f"{side}_{end}_upright"] = (center + rot @ np.array([sign*.29, y, .405]), (.045, .045, .81), yaw)
        props[f"{side}_handle"] = (center + rot @ np.array([sign*.29, .47, .815]), (.056, .40, .055), yaw)
    props["front_bar"] = (center + rot @ np.array([0., .76, .67]), (.58, .045, .045), yaw)
    return props


def points(name, t):
    walker_props = walker(name, t)
    is_walker = bool(walker_props)
    fall = step(t, 1.65, 2.65) if name in ("walker_fall", "reach_fall") else 0.
    if name == "walker_fall":
        fall = step(t, 1.82, 2.65)
    floor_action = name in ("intentional_lie", "already_on_floor")
    if name == "intentional_lie":
        fall = step(t, 1.70, 3.17)
    crouch = step(t, .85, 1.68) * (1 - fall) if name == "intentional_lie" else 0.
    if name == "already_on_floor":
        fall = 1.
    recover = step(t, .85, 1.65) * (1 - step(t, 1.8, 2.85))
    yaw = walker_props["front_bar"][2] if is_walker else 0.
    rot = rotation(yaw)
    center = walker_props["front_bar"][0] - rot @ np.array([0., .76, .67]) if is_walker else np.array([CHAIR_X, 0., 0.])
    step_out = {
        "walker_recovery": step(t, 1.49, 1.82),
        "walker_recovery_challenge": step(t, 1.68, 2.06),
    }.get(name, 0.)
    lean = .08 if is_walker else (.68 * crouch if floor_action else .60 * recover)
    roll = fall * (np.pi / 2)
    root = np.array([-.56 * fall - .11 * recover * step_out, -.32 * fall + .10 * crouch,
                     (.835 - .377 * crouch) * (1 - fall) + .153 * fall])
    up = np.array([-np.sin(roll), np.sin(lean) * np.cos(roll), np.cos(lean) * np.cos(roll)])
    shoulder = root + .41 * up
    result = {"hips": root, "lower_torso": root + .06 * up, "shoulders": shoulder,
              "neck": shoulder + .08 * up, "head": shoulder + .22 * up}
    for side, sign in (("left", -1), ("right", 1)):
        hip = root + sign * .12 * np.array([np.cos(roll/2), 0., np.sin(roll/2)])
        arm_shift = sign * .175 * np.array([np.cos(.30 * roll), 0., np.sin(.30 * roll)])
        arm = shoulder + arm_shift
        ankle = np.array([sign*.12 - (.19 if sign < 0 else 0.) * step_out,
                          -.08 - .33 * fall + .11 * sign * fall, .058 + .012 * fall])
        knee = knee_between(hip, ankle)
        if is_walker:
            # Match the authored arm length to the contact point directly above the hand grip.
            z = .815 + .055 / 2 + .055
            x = sign * .29
            y = arm[1] + np.sqrt(max(0., .49 ** 2 - (arm[2] - z)**2 - (arm[0] - x)**2))
            grip = np.array([x, y, z])
            release = step(t, 1.65, 1.80) if name == "walker_fall" else 0.
            protect = step(t, 1.91, 2.28)
            free = (1 - protect) * np.array([0., 0., .49]) + protect * np.array([-.34, -.23, .10])
            reach = (1 - release) * (grip - arm) + release * free
        elif floor_action:
            reach = ((1 - fall) * np.array([sign * .08 * crouch, .16 + .22 * crouch, -.46])
                     + fall * np.array([-.23, -.10, .08]))
        else:
            reach = (1 - fall) * np.array([sign*.16*recover, .16 + .21*recover, -.46 + .20*recover]) + fall * np.array([-.34, -.23, .10])
        hand = arm + .49 * reach / np.linalg.norm(reach)
        result.update({f"{side}_hip": hip, f"{side}_knee": knee, f"{side}_foot": ankle,
                       f"{side}_shoulder": arm, f"{side}_hand": hand})
    return {name: face_observer(center + rot @ value) for name, value in result.items()}


def world_walker(name, t):
    return {key: (face_observer(center), size, yaw + np.pi / 2)
            for key, (center, size, yaw) in walker(name, t).items()}


def preflight_extended(name, duration):
    times = np.linspace(0, duration, int(np.ceil(duration * 200)) + 1)
    poses = [points(name, t) for t in times]
    starts = np.stack([[p[a] for a, _, _, _, _ in PARTS.values()] for p in poses])
    ends = np.stack([[p[b] for _, b, _, _, _ in PARTS.values()] for p in poses])
    radii = np.array([r for _, _, r, _, _ in PARTS.values()])
    floor = float((np.minimum(starts[..., 2], ends[..., 2]) - radii).min())
    if floor < -.001:
        raise ValueError(f"{name}: floor penetration {floor:.4f} m")
    gaps = {}
    for fixture, (center, size, _) in room(name).items():
        clearance = float(capsule_clearance(starts, ends, radii, center, size).min())
        gaps[fixture] = clearance
        if clearance < -.001:
            raise ValueError(f"{name}: {fixture} penetration {clearance:.4f} m")
    if EXTENDED[name]["room"] in ("walker", "challenge"):
        geometry = [world_walker(name, t) for t in times]
        for key in geometry[0]:
            centers = np.array([g[key][0] for g in geometry])
            matrices = np.array([rotation(g[key][2]) for g in geometry])
            a = np.einsum("tpi,tij->tpj", starts - centers[:, None], matrices)
            b = np.einsum("tpi,tij->tpj", ends - centers[:, None], matrices)
            size = geometry[0][key][1]
            margins = capsule_clearance(a, b, radii, [0., 0., 0.], size)
            minimum = float(margins.min())
            gaps[key] = minimum
            if minimum < -.001:
                frame, part = np.unravel_index(np.argmin(margins), margins.shape)
                raise ValueError(f"{name}: {list(PARTS)[part]} overlaps {key} by {-minimum:.4f} m at {times[frame]:.3f} s")
            if key.endswith("_handle"):
                side = key.split("_")[0]
                hands = np.array([p[f"{side}_hand"] for p in poses])
                local = np.einsum("ti,tij->tj", hands - centers, matrices)
                held = times <= 1.65 if name == "walker_fall" else np.ones(len(times), dtype=bool)
                if np.any(np.abs(local[held, 1]) > size[1] / 2) or np.any(np.abs(local[held, 0]) > size[0] / 2):
                    raise ValueError(f"{name}: {side} hand missed the grip surface")
                gap = local[held, 2] - size[2] / 2 - .055
                if np.max(np.abs(gap)) > .001:
                    raise ValueError(f"{name}: {side} hand vertical grip error {np.max(np.abs(gap)):.4f} m")
    return {"samples": len(times), "minimum_floor_clearance_m": floor, "minimum_fixture_clearances_m": gaps}
