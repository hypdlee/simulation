"""Frame-timed procedural stand-ins rendered with an offscreen MuJoCo camera."""
import math

import mujoco
import numpy as np

SEAT_X, SEAT_Y, SEAT_TOP = 3.2, 1.30, .40
SIT_START_Y = 1.68
ROOM_FIXTURES = {
    "back_wall": ((6., 0., 1.45), (.14, 8., 2.9), (.65, .70, .68)),
    "side_wall": ((2., 3.6, 1.45), (8., .14, 2.9), (.58, .65, .73)),
    "chair_seat": ((SEAT_X, SEAT_Y, SEAT_TOP - .05), (.58, .36, .10), (.44, .28, .18)),
    "chair_leg": ((SEAT_X, SEAT_Y, .15), (.12, .12, .30), (.44, .28, .18)),
    "chair_back": ((SEAT_X, SEAT_Y - .20, .61), (.58, .06, .52), (.44, .28, .18)),
    "cabinet": ((4.5, -1.6, .40), (.70, .86, .80), (.32, .42, .53)),
}

PARTS = {
    "torso": ("lower_torso", "shoulders", .14, .35, ".18 .53 .74 1"),
    "head": ("neck", "head", .105, .14, ".73 .53 .39 1"),
}
for side in ("left", "right"):
    PARTS.update({
        f"{side}_arm": (f"{side}_shoulder", f"{side}_hand", .055, .53, ".18 .53 .74 1"),
        f"{side}_thigh": (f"{side}_hip", f"{side}_knee", .077, .44, ".27 .31 .43 1"),
        f"{side}_shin": (f"{side}_knee", f"{side}_foot", .060, .40, ".27 .31 .43 1"),
    })


def scene(config, shade):
    bodies = "".join(
        f'<body name="{name}" mocap="true" pos="0 0 1">'
        f'<geom name="{name}_geom" type="capsule" group="1" size="{radius} {length / 2}" rgba="{color}"/>'
        '</body>'
        for name, (_, _, radius, length, color) in PARTS.items()
    )
    fixtures = "".join(
        f'<geom name="{name}" type="box" pos="{" ".join(map(str, position))}" '
        f'size="{" ".join(str(value / 2) for value in size)}" '
        f'rgba="{" ".join(map(str, (shade, *color[1:]) if name == "back_wall" else color))} 1"/>'
        for name, (position, size, color) in ROOM_FIXTURES.items()
    )
    xml = f"""<mujoco>
    <visual><global offwidth="{config['width']}" offheight="{config['height']}"/></visual>
    <asset><texture name="tiles" type="2d" builtin="checker"
             rgb1=".44 .45 .47" rgb2=".58 .59 .61" width="128" height="128"/>
           <material name="floor" texture="tiles" texrepeat="8 8" texuniform="true"/></asset>
    <worldbody>
      <light pos="2 -2 4" dir="0 .3 -1"/>
      <geom type="plane" size="8 8 .1" material="floor"/>
      {fixtures}
      <body name="observer" mocap="true" pos="0 0 1.3">
        <camera name="rgb" fovy="{config['fovy']}" xyaxes="0 -1 0 0 0 1"/>
      </body>
      {bodies}
    </worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    return model, mujoco.MjData(model)


def smooth(time):
    time = np.clip(time, 0, 1)
    return time * time * (3 - 2 * time)


def human_pose(activity, t, onset, duration, placement, stature):
    progress = smooth((t - onset) / duration)
    stride = math.sin(8 * (t - onset)) if activity == "walk" and t >= onset else 0
    travel = max(0, t - onset) * .45 if activity == "walk" else 0
    sit = progress if activity == "quick_sit" else 0
    lean = 0.
    if activity == "bend":
        lean = .98 * progress
    if activity in ("fall", "lie_down", "on_floor"):
        lean = math.pi / 2 * (1 if activity == "on_floor" else progress)
    down = math.sin(lean) if activity in ("fall", "lie_down", "on_floor") else 0
    hips = np.array([0., travel, .90 - .795 * down])
    if activity == "quick_sit":
        hips[1:] = [-.27 * sit, .87 - .39 * sit]
    up = np.array([0, math.sin(lean), math.cos(lean)])
    shoulders = hips + .41 * up
    points = {"hips": hips, "lower_torso": hips + .06 * up, "shoulders": shoulders, "neck": shoulders + .08 * up,
              "head": shoulders + .22 * up}
    for side, sign in (("left", 1), ("right", -1)):
        width = np.array([sign * .12, 0, 0])
        hip = hips + width
        shoulder = shoulders + 1.45 * width
        thigh_angle = -lean * down + sign * .39 * stride
        shin_angle = -lean * down - sign * .27 * stride
        knee = hip + .44 * np.array([0, math.sin(thigh_angle), -math.cos(thigh_angle)])
        foot = knee + .40 * np.array([0, math.sin(shin_angle), -math.cos(shin_angle)])
        if activity == "quick_sit":
            # Keep the ankle fixed and solve the two fixed-length leg segments in the sagittal plane.
            foot = np.array([hip[0], .15, .06])
            direction = foot[1:] - hip[1:]
            distance = np.linalg.norm(direction)
            direction /= distance
            along = (.44**2 - .40**2 + distance**2) / (2 * distance)
            outward = np.sqrt(.44**2 - along**2)
            knee[1:] = hip[1:] + along * direction + outward * np.array([-direction[1], direction[0]])
        arm = np.array([sign * .035, -.45 * math.sin(lean) - .16 * sign * stride + .22 * sit,
                                    -.52 * math.cos(lean) + .19 * sit])
        hand = shoulder + .53 * arm / np.linalg.norm(arm)
        points.update({f"{side}_hip": hip, f"{side}_knee": knee, f"{side}_foot": foot,
                       f"{side}_shoulder": shoulder, f"{side}_hand": hand})
    for name, point in points.items():
        points[name] = stature * point + placement
    # Lift all parts together if a capsule would penetrate the ground.
    lift = max(0, max(radius - min(points[a][2], points[b][2])
                      for a, b, radius, _, _ in PARTS.values()))
    return {name: point + [0, 0, lift] for name, point in points.items()}


def set_pose(model, data, points):
    for name, (start, end, _, _, _) in PARTS.items():
        index = model.body(name).mocapid[0]
        first, last = points[start], points[end]
        axis = last - first
        axis /= np.linalg.norm(axis)
        quaternion = np.array([1 + axis[2], -axis[1], axis[0], 0.])
        norm = np.linalg.norm(quaternion)
        data.mocap_quat[index] = quaternion / norm if norm > 1e-8 else [0, 1, 0, 0]
        data.mocap_pos[index] = (first + last) / 2
        model.geom(name + "_geom").size[1] = np.linalg.norm(last - first) / 2


def observer_pose(condition, timestamp):
    if condition == "walk":
        return [0.33 * timestamp, .06 * math.sin(6 * timestamp),
                1.28 + .04 * math.sin(11 * timestamp)], .035 * math.sin(6 * timestamp)
    if condition == "turn":
        return [0, 0, 1.28], .27 * math.sin(2.1 * timestamp)
    return [0, 0, 1.28], 0.
