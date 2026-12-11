"""Room and kinematic replay scene objects for the Newton G1 pilot."""
import numpy as np
import torch

import isaaclab.sim as sim
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg

from scene import PARTS, ROOM_FIXTURES, human_pose


def room(scene):
    for name, (position, size, color) in ROOM_FIXTURES.items():
        setattr(scene, name, AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            init_state=AssetBaseCfg.InitialStateCfg(pos=position),
            spawn=sim.CuboidCfg(size=size, visual_material=sim.PreviewSurfaceCfg(diffuse_color=color)),
        ))


def human(scene, clip):
    stature = clip["stature"]
    for name, (_, _, radius, length, color) in PARTS.items():
        rgba = tuple(float(component) for component in color.split())
        setattr(scene, f"human_{name}", RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Human_{name}",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., -3.)),
            spawn=sim.CapsuleCfg(
                radius=radius, height=length * stature,
                rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
                mass_props=sim.MassPropertiesCfg(mass=1.),
                collision_props=sim.CollisionPropertiesCfg(collision_enabled=False),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=rgba[:3]),
            ),
        ))


def replay(assets, clip, timestamp):
    points = human_pose(clip["activity"], timestamp, clip["onset"] or 0, clip["duration"],
                        np.asarray(clip["placement"]), clip["stature"])
    expected = []
    for name, asset in assets.items():
        first, last = (points[joint] for joint in PARTS[name][:2])
        axis = last - first
        axis /= np.linalg.norm(axis)
        rotation = np.array([-axis[1], axis[0], 0., 1. + axis[2]])
        norm = np.linalg.norm(rotation)
        rotation = rotation / norm if norm > 1e-8 else np.array([1., 0., 0., 0.])
        midpoint = (first + last) / 2
        pose = torch.tensor([np.concatenate((midpoint, rotation)).tolist()], device="cuda:0")
        asset.write_root_link_pose_to_sim_index(root_pose=pose)
        expected.append(midpoint)
    return np.stack(list(points.values())), np.stack(expected)
