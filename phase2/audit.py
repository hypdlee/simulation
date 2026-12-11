"""Record authored USD physics and the effective Newton model on the same asset."""
import hashlib
from importlib.metadata import version
import math

import numpy as np
from pxr import Usd, UsdPhysics


def safe(value):
    if hasattr(value, "numpy"):
        value = value.numpy().tolist()
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def usd_audit(path):
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"Could not open pinned USD {path}")
    joints, links, colliders = {}, {}, {}
    keys = ("lowerLimit", "upperLimit", "maxForce", "maxJointVelocity", "stiffness",
            "damping", "mass", "centerOfMass", "diagonalInertia", "principalAxes", "collisionEnabled")
    for prim in stage.Traverse():
        attrs = {}
        for attribute in prim.GetAttributes():
            if attribute.HasAuthoredValueOpinion() and attribute.GetName().rsplit(":", 1)[-1] in keys:
                value = attribute.Get()
                attrs[attribute.GetName()] = value if isinstance(value, (int, float, str)) else str(value)
        path_name = str(prim.GetPath())
        if prim.IsA(UsdPhysics.Joint):
            joints[prim.GetName()] = {"path": path_name, "type": prim.GetTypeName(), "attributes": attrs}
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            links[prim.GetName()] = {"path": path_name, "attributes": attrs}
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders[path_name] = {"type": prim.GetTypeName(), "attributes": attrs}
    return {"joints": joints, "links": links, "colliders": colliders}


def runtime_audit(robot, model, cfg, asset, checkpoint, foot_indices):
    data = robot.data
    tensors = {name: safe(getattr(data, name).torch[0].cpu()) for name in
               ("joint_pos_limits", "joint_vel_limits", "joint_effort_limits", "body_mass", "body_inertia")}
    usd = usd_audit(asset)
    joint_limits = {}
    for index, name in enumerate(robot.joint_names):
        spec = usd["joints"].get(name, {}).get("attributes", {})
        authored = [spec.get("physics:lowerLimit"), spec.get("physics:upperLimit")]
        radians = np.deg2rad(authored).tolist() if all(isinstance(x, (int, float)) for x in authored) else None
        actual = tensors["joint_pos_limits"][index]
        joint_limits[name] = {
            "usd_position_rad": radians, "newton_position_rad": actual,
            "matches_usd": bool(np.allclose(radians, actual, atol=1e-4)) if radians is not None else None,
            "newton_velocity_rad_s": tensors["joint_vel_limits"][index],
            "newton_effort_nm": tensors["joint_effort_limits"][index],
            "locked_runtime_range": actual[0] is not None and actual[0] == actual[1],
        }
    shapes = []
    for i, (label, body) in enumerate(zip(model.shape_label, model.shape_body.numpy(), strict=True)):
        if body in foot_indices or body < 0:
            shapes.append({"path": label, "body_index": int(body), "flags": int(model.shape_flags.numpy()[i]),
                           "mu": float(model.shape_material_mu.numpy()[i]),
                           "contact_stiffness": float(model.shape_material_ke.numpy()[i]),
                           "contact_damping": float(model.shape_material_kd.numpy()[i])})
    return {
        "variant_status": "Phase 1 integration asset. Purchased hardware and compatible 29-DoF checkpoint unverified.",
        "asset_url": cfg.scene.robot.spawn.usd_path, "asset_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
        "controller_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "versions": {p: version(p) for p in ("isaaclab", "newton", "mujoco-warp", "torch", "rsl-rl-lib")},
        "physics_dt_s": cfg.sim.dt, "control_period_s": cfg.sim.dt * cfg.decimation,
        "solver": str(cfg.sim.physics.solver_cfg), "joint_order": robot.joint_names, "body_order": robot.body_names,
        "usd": usd, "runtime": tensors, "joint_comparison": joint_limits, "foot_and_world_shapes": shapes,
        "actuator_groups": {name: str(actuator.cfg) for name, actuator in robot.actuators.items()},
        "action_scale": str(cfg.actions.joint_pos.scale),
        "requested_floor_material": str(cfg.scene.terrain.physics_material),
        "requested_foot_material_event": str(cfg.events.physics_material),
        "mass_randomization_event": str(cfg.events.add_base_mass),
    }
