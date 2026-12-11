"""Bounded Newton audit, robot stopping probes and matched armchair capture."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
import isaaclab.sim as sim
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import CameraCfg, ImuCfg
from isaaclab.utils.dict import to_dict
from isaaclab.utils.math import quat_apply
from isaaclab_newton.physics.newton_manager import NewtonManager
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from importlib.metadata import version
from rsl_rl.runners import OnPolicyRunner

from common import atomic_json, atomic_npz
from scripts.g1_motion import readings
from phase2.armchair import FURNITURE, PARTS, TRAJECTORIES, pose, preflight
from phase2.audit import runtime_audit
from phase2.incident import CameraIncident, Incident
from phase2.scenarios import EXTENDED, points as extended_pose, preflight_extended, room as extended_room, world_walker

TORSO = "{ENV_REGEX_NS}/Robot/torso_link"


def setup(cfg, settings, humans, extended_example=None):
    cfg.seed = settings["seed"]
    cfg.events.reset_base.params.update(pose_range={}, velocity_range={})
    cfg.observations.policy.enable_corruption = False
    cfg.commands.base_velocity.heading_command = False
    cfg.commands.base_velocity.rel_standing_envs = 0.
    cfg.commands.base_velocity.ranges.heading = None
    cfg.scene.phase2_imu = ImuCfg(prim_path=TORSO)
    h, w = settings["camera_hw"]
    cfg.scene.phase2_camera = CameraCfg(
        prim_path=f"{TORSO}/Phase2Camera", width=w, height=h, data_types=["rgb"],
        offset=CameraCfg.OffsetCfg(pos=tuple(settings["camera_offset_m"]), convention="world"),
        spawn=sim.PinholeCameraCfg(focal_length=11., horizontal_aperture=20.955, clipping_range=(.05, 25.)),
        renderer_cfg=NewtonWarpRendererCfg(),
    )
    if not humans:
        return
    fixtures = extended_room(extended_example) if extended_example else FURNITURE
    for name, (position, size, color) in fixtures.items():
        setattr(cfg.scene, name, AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}", init_state=AssetBaseCfg.InitialStateCfg(pos=position),
            spawn=sim.CuboidCfg(size=size, visual_material=sim.PreviewSurfaceCfg(diffuse_color=color)),
        ))
    for name, (_, _, radius, length, color) in PARTS.items():
        setattr(cfg.scene, f"human_{name}", RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Human_{name}", init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., -3.)),
            spawn=sim.CapsuleCfg(radius=radius, height=length,
                rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
                mass_props=sim.MassPropertiesCfg(mass=1.),
                collision_props=sim.CollisionPropertiesCfg(collision_enabled=False),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=color)),
        ))

    if extended_example:
        for name, (position, size, _) in world_walker(extended_example, 0.).items():
            setattr(cfg.scene, f"prop_{name}", RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Walker_{name}",
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(position)),
                spawn=sim.CuboidCfg(size=size,
                    rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    mass_props=sim.MassPropertiesCfg(mass=.2),
                    collision_props=sim.CollisionPropertiesCfg(collision_enabled=False),
                    visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.22, .34, .36))),
            ))


def set_walker(scene, placement):
    for key, (position, _, yaw) in placement.items():
        rotation = [0., 0., np.sin(yaw / 2), np.cos(yaw / 2)]
        target = torch.tensor([[*position, *rotation]], device="cuda:0", dtype=torch.float32)
        scene[f"prop_{key}"].write_root_link_pose_to_sim_index(root_pose=target)


def set_human(assets, points):
    expected = []
    for name, (a, b, _, _, _) in PARTS.items():
        delta = points[b] - points[a]
        axis = delta / np.linalg.norm(delta)
        rotation = np.array([-axis[1], axis[0], 0., 1 + axis[2]])
        norm = np.linalg.norm(rotation)
        rotation = rotation / norm if norm > 1e-8 else np.array([1., 0., 0., 0.])
        midpoint = (points[a] + points[b]) / 2
        expected.append(midpoint)
        target = torch.tensor([[*midpoint, *rotation]], device="cuda:0", dtype=torch.float32)
        assets[name].write_root_link_pose_to_sim_index(root_pose=target)
    return np.asarray(expected)


def camera_frame(camera, robot, torso_index, offset):
    rotation = robot.data.body_link_quat_w.torch[:, torso_index]
    position = robot.data.body_link_pos_w.torch[:, torso_index] + quat_apply(rotation, offset)
    camera.set_world_poses(position, rotation, convention="world")
    camera.update(0., force_recompute=True)
    if not torch.allclose(camera.data.pos_w.torch, position, atol=.0001):
        raise RuntimeError("Camera lost the assigned torso pose")
    return (camera.data.output["rgb"].torch[0].cpu().numpy().copy(),
            torch.cat((camera.data.pos_w.torch[0], camera.data.quat_w_world.torch[0])).cpu().tolist())


def episode(env, policy, settings, name, command, human_name=None, request_at=None, incident=None, brake_ramp_s=0., hold_stance=False, live_view=False):
    scene = env.unwrapped.scene
    robot, imu, camera = scene["robot"], scene["phase2_imu"], scene["phase2_camera"]
    contact = scene["contact_forces"]
    assets = {name: scene[f"human_{name}"] for name in PARTS} if human_name else {}
    torso_index = robot.body_names.index("torso_link")
    feet = [robot.body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
    sensor_feet = [contact.body_names.index(robot.body_names[i]) for i in feet]
    offset = torch.tensor([settings["camera_offset_m"]], device="cuda:0")
    command_term = env.unwrapped.command_manager.get_term("base_velocity")
    for key, value in zip(("lin_vel_x", "lin_vel_y", "ang_vel_z"), command, strict=True):
        setattr(command_term.cfg.ranges, key, (value, value))
    env.seed(settings["seed"])
    obs, _ = env.reset()
    dt = env.unwrapped.step_dt
    if live_view:
        if human_name:
            set_human(assets, pose(human_name, 0.))
            env.unwrapped.sim.forward()
        print("Viser preview ready. Simulation starts in 15 wall-clock seconds.", flush=True)
        viewer_wait(env, 15.)
    wall_start = time.monotonic()
    frames, stamps, poses, people, trace, events = [], [], [], [], [], []
    request_index, settled_index, dwell = None, None, 0
    zero_command_index = None
    held_action = None
    max_error = 0.
    walker_poses = []
    walker_names = []
    separation_proxy = []
    with torch.inference_mode():
        for index in range(round(settings["episode_s"] / dt)):
            elapsed = (index + 1) * dt
            if request_at is not None and index * dt + 1e-8 >= request_at and request_index is None:
                request_index = index
                events.append({"event": "commanded_stop_requested", "time_s": index * dt,
                               "brake_ramp_s": brake_ramp_s})
            if request_at is not None and request_index is not None:
                remaining = max(0., 1. - (index - request_index) * dt / brake_ramp_s) if brake_ramp_s else 0.
                if remaining <= 1e-8:
                    command_term.command.zero_()
                    if zero_command_index is None:
                        zero_command_index = index
                        events.append({"event": "zero_velocity_command", "time_s": index * dt})
                else:
                    command_term.command[0] = torch.as_tensor(command, dtype=torch.float32, device="cuda:0") * remaining
            if human_name:
                if human_name in EXTENDED:
                    points = extended_pose(human_name, elapsed)
                    placement = world_walker(human_name, elapsed)
                    set_walker(scene, placement)
                else:
                    points = pose(human_name, elapsed)
                    placement = {}
                expected = set_human(assets, points)
            action = policy(obs) if held_action is None else held_action
            obs, _, done, _ = env.step(action)
            row = readings(robot.data, imu.data)
            normal = contact.data.net_normal_forces_w.torch[0, sensor_feet, 2].cpu().numpy()
            foot_speed = robot.data.body_link_lin_vel_w.torch[0, feet, :2].norm(dim=1).cpu().numpy()
            torque = robot.data.applied_torque.torch[0].cpu().numpy()
            limit = robot.data.joint_effort_limits.torch[0].cpu().numpy()
            saturation = np.isfinite(limit) & (limit > 0) & (np.abs(torque) >= .99 * limit)
            row.update(time_s=elapsed, command=command_term.command[0].cpu().tolist(),
                       reset=bool(done[0]), foot_normal_load_n=normal.tolist(),
                       foot_horizontal_speed_m_s=foot_speed.tolist(),
                       foot_loaded_speed_m_s=np.where(normal > 20, foot_speed, 0.).tolist(),
                       applied_torque_report_nm=torque.tolist(), saturated_joints=int(saturation.sum()))
            trace.append(row)
            if (hold_stance and zero_command_index is not None and index >= zero_command_index
                    and held_action is None and not bool(done[0]) and normal.min() > 20.
                    and row["position_w_m"][2] > .55
                    and np.linalg.norm(row["orientation_w_xyzw"][:2]) < .14
                    and np.linalg.norm(row["velocity_b_m_s"][:2]) < .12
                    and abs(row["angular_velocity_b_rad_s"][2]) < .18):
                held_action = action.clone()
                events.append({"event": "double_support_action_held", "time_s": elapsed})
            if incident:
                robot_centers = robot.data.body_link_pos_w.torch[0].cpu().numpy()
                separation_proxy.append(float(np.linalg.norm(robot_centers[:, None, :] - expected[None, :, :], axis=2).min()))
                speed = float(np.linalg.norm(row["velocity_b_m_s"][:2]))
                imu_valid = np.isfinite([*row["imu_gyro_b_rad_s"], *row["imu_acceleration_b_m_s2"]]).all()
                if request_index is None and incident.consider(elapsed, speed, imu_valid):
                    request_index = zero_command_index = index + 1
                    command_term.command.zero_()
                    events.append({"event": "commanded_stop_requested", "time_s": elapsed})
                    incident.add("stop_requested", elapsed, state="confirmation_pending")
            if bool(done[0]):
                events.append({"event": "simulator_termination", "time_s": elapsed})
                break
            if zero_command_index is not None and index >= zero_command_index and settled_index is None:
                linear = float(np.linalg.norm(row["velocity_b_m_s"][:2]))
                yaw = abs(row["angular_velocity_b_rad_s"][2])
                valid = np.isfinite([*row["imu_gyro_b_rad_s"], *row["imu_acceleration_b_m_s2"]]).all()
                tilt = 2 * np.arcsin(min(1., np.linalg.norm(row["orientation_w_xyzw"][:2])))
                stable = valid and row["position_w_m"][2] > .5 and tilt < .35 and normal.sum() > 20.
                dwell = dwell + 1 if stable and linear <= settings["stop_planar_m_s"] and yaw <= settings["stop_yaw_rad_s"] else 0
                if dwell * dt + 1e-8 >= settings["stop_dwell_s"]:
                    settled_index = index
                    events.append({"event": "measured_stop", "time_s": elapsed, "planar_m_s": linear,
                                   "absolute_yaw_rad_s": yaw, "tilt_rad": float(tilt)})
            if index % settings["camera_step_stride"] == 0:
                rgb, transform = camera_frame(camera, robot, torso_index, offset)
                frames.append(rgb)
                if isinstance(incident, CameraIncident) and request_index is None and incident.image(rgb, elapsed):
                    request_index = zero_command_index = index + 1
                    command_term.command.zero_()
                    events.append({"event": "commanded_stop_requested", "time_s": elapsed})
                    incident.add("stop_requested", elapsed, state="confirmation_pending")
                poses.append(transform)
                stamps.append(elapsed)
                if human_name:
                    observed = np.stack([item.data.root_pos_w.torch[0].cpu().numpy() for item in assets.values()])
                    max_error = max(max_error, float(np.max(np.abs(observed - expected))))
                    people.append(list(points.values()))
                    if placement:
                        walker_names = list(placement)
                        rendered_proxy = np.stack([scene[f"prop_{key}"].data.root_pos_w.torch[0].cpu().numpy()
                                                   for key in walker_names])
                        expected_proxy = np.stack([placement[key][0] for key in walker_names])
                        if np.max(np.abs(rendered_proxy - expected_proxy)) > .001:
                            raise RuntimeError("Walker root placement drifted against the scripted hand contacts")
                        walker_poses.append([[*placement[key][0], placement[key][2]] for key in walker_names])
            if live_view:
                time.sleep(max(0., wall_start + elapsed - time.monotonic()))
    if max_error > .001:
        raise RuntimeError(f"{name}: kinematic placement error {max_error:.4f} m")
    if incident:
        if settled_index is not None:
            incident.add("measured_stop_confirmed", trace[settled_index]["time_s"], state="confirmed")
        elif request_index is not None:
            incident.add("stop_unconfirmed", trace[-1]["time_s"], state="unconfirmed")
    if request_index is not None and settled_index is None:
        events.append({"event": "stop_unconfirmed", "time_s": trace[-1]["time_s"]})
    distance = None
    if request_index is not None and request_index < len(trace):
        first = max(0, request_index - 1)
        final = len(trace) if settled_index is None else settled_index + 1
        positions = [sample["position_w_m"][:2] for sample in trace[first:final]]
        distance = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    if incident:
        incident.add("trial_metrics", trace[-1]["time_s"], stop_path_length_m=distance,
                     minimum_link_to_human_capsule_center_proxy_m=min(separation_proxy))
    source_family = EXTENDED[human_name]["room"] if human_name in EXTENDED else "armchair"
    summary = {"id": name, "motion": human_name, "human_source_id": f"authored-{source_family}-{human_name}" if human_name else None,
               "split": "integration-only", "command": command, "human_placement_error_m": max_error,
               "simulated_dt_s": dt, "events": events, "stop_path_length_m": distance,
               "intrinsics": camera.data.intrinsic_matrices.torch[0].cpu().tolist(), "trace": trace}
    capture = {"rgb": np.stack(frames), "time_s": stamps, "camera_pose_w_xyzw": poses,
               "human_joints_w_m": people, "walker_part_names": np.array(walker_names, dtype=str),
               "walker_world_position_yaw": walker_poses}
    return summary, capture


def viewer_wait(env, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        env.unwrapped.sim.render()
        time.sleep(.10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("contact", "armchair", "incident", "extended"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--asset-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--grip", choices=("nominal", "lower"), default="nominal")
    parser.add_argument("--motion", choices=TRAJECTORIES, help="Use one armchair source in a fresh environment")
    parser.add_argument("--fixed-reference", type=Path, help="Kinematically rerender measured robot traces")
    parser.add_argument("--brake-ramp-s", type=float, default=0.)
    parser.add_argument("--hold-stance", action="store_true", help="Probe a fixed target after stable double support")
    parser.add_argument("--room", choices=("walker", "table", "floor", "challenge"))
    parser.add_argument("--recognizer-config", type=Path, help="Use a live RGB event rule in incident mode")
    parser.add_argument("--viewer-port", type=int, help="Serve this incident in Isaac Lab Viser on remote loopback")
    args = parser.parse_args()
    if args.viewer_port is not None and (args.mode != "incident" or not 1024 <= args.viewer_port <= 65535):
        parser.error("--viewer-port requires incident mode and an unprivileged TCP port")
    if args.recognizer_config and args.mode != "incident":
        parser.error("--recognizer-config requires incident mode")
    if args.brake_ramp_s < 0 or ((args.brake_ramp_s or args.hold_stance) and args.mode != "contact"):
        parser.error("Brake-ramp and stance-hold controls are only available for contact probes")
    if (args.mode == "extended") != bool(args.room):
        parser.error("--room is required and only allowed for extended mode")
    if args.fixed_reference and args.mode != "armchair":
        parser.error("--fixed-reference requires armchair mode")
    if args.motion and args.mode != "armchair":
        parser.error("--motion requires armchair mode")
    settings = json.loads(Path(__file__).with_name("configs").joinpath("pilot.json").read_text())
    for key, path in (("asset", args.asset_file), ("controller", args.checkpoint)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != settings[f"{key}_sha256"]:
            raise ValueError(f"{key} SHA-256 does not match Phase 2 pin: {path}")
    recognizer = json.loads(args.recognizer_config.read_text()) if args.recognizer_config else None
    if recognizer and (recognizer.get("excluded_source") != "authored-armchair-sideways_fall"
                       or not 0 < recognizer.get("gate", 0) < 1):
        raise ValueError("Live replay requires a transition gate calibrated without the sideways-fall source")
    humans = args.mode != "contact"
    extension = [name for name, spec in EXTENDED.items() if spec["room"] == args.room]
    args.output.mkdir(parents=True, exist_ok=True)
    identity_path = args.output / "identity.json"
    code_paths = sorted(Path(__file__).parent.glob("*.py"))
    code_sha = hashlib.sha256()
    for path in code_paths:
        code_sha.update(path.read_bytes())
    identity = {"mode": args.mode, "grip": args.grip, "motion": args.motion, "brake_ramp_s": args.brake_ramp_s, "hold_stance": args.hold_stance,
                "fixed_reference": str(args.fixed_reference.resolve()) if args.fixed_reference else None, "room": args.room,
                "settings": settings, "code_sha256": code_sha.hexdigest(), "recognizer_config": recognizer, "viewer_port": args.viewer_port}
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("Run identity changed. Use a fresh output directory.")
    elif list(args.output.glob("*.npz")):
        raise ValueError("Existing captures predate the resume identity. Use a fresh output directory.")
    else:
        atomic_json(identity_path, identity)
    if humans:
        check = preflight_extended if extension else preflight
        checks = {motion: check(motion, settings["episode_s"]) for motion in (extension or TRAJECTORIES)}
        atomic_json(args.output / "geometry.json", checks)
    cfg = parse_env_cfg(settings["task"], device="cuda:0", num_envs=1, overrides=("physics=newton_mjwarp",))
    if cfg.scene.robot.spawn.usd_path != settings["asset_url"]:
        raise ValueError("Installed task points at a different G1 asset")
    cfg.scene.robot.spawn.usd_path = str(args.asset_file.resolve())
    setup(cfg, settings, humans, extension[0] if extension else None)
    if args.viewer_port is not None:
        from isaaclab_visualizers.viser import ViserVisualizerCfg

        cfg.sim.visualizer_cfgs = [ViserVisualizerCfg(
            port=args.viewer_port, bind_address="127.0.0.1", display_address="localhost",
            share=False, open_browser=False, eye=(3.6, -4.2, 2.3), lookat=(1.8, 0., .65),
        )]
    grip = settings["floor_grip"][args.grip]
    cfg.scene.terrain.physics_material.static_friction = grip
    cfg.scene.terrain.physics_material.dynamic_friction = grip
    agent = load_cfg_from_registry(settings["task"], "rsl_rl_cfg_entry_point")
    agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
    env = RslRlVecEnvWrapper(gym.make(settings["task"], cfg=cfg), clip_actions=agent.clip_actions)
    try:
        runner = OnPolicyRunner(env, to_dict(agent), log_dir=None, device="cuda:0")
        runner.load(str(args.checkpoint), map_location="cuda:0")
        policy = runner.get_inference_policy(device="cuda:0")
        robot = env.unwrapped.scene["robot"]
        feet = [robot.body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
        audit = runtime_audit(robot, NewtonManager.get_model(), cfg, args.asset_file, args.checkpoint, feet)
        audit["asset_url"] = settings["asset_url"]
        audit["asset_loaded_from_verified_file"] = True
        audit["camera"] = {"link": TORSO, "offset_m": settings["camera_offset_m"], "resolution_hw": settings["camera_hw"],
                           "sampling_hz": 1 / (env.unwrapped.step_dt * settings["camera_step_stride"]),
                           "assumption": "Phase 1 derived virtual frame, wider focal length selected for armchair framing"}
        audit["imu"] = {"link": TORSO, "convention": "local torso body frame; simulated sensor"}
        atomic_json(args.output / "audit.json", audit)
        if args.mode == "incident":
            specs = [(policy_name, settings["commands"]["walk"], "sideways_fall", None)
                     for policy_name in (("rgb_event",) if recognizer else ("conservative", "state_gated"))]
        elif humans:
            specs = [(f"{motion}-{condition}", command, motion, None)
                     for motion in (extension or ([args.motion] if args.motion else TRAJECTORIES))
                     for condition, command in settings["commands"].items()]
        else:
            specs = [("stand", settings["commands"]["stand"], None, None)] + [
                (f"{condition}-stop-{offset}", settings["commands"][condition], None, offset)
                for condition in ("walk", "turn") for offset in settings["stop_request_s"]]
        manifest = []
        for name, command, human, stop in specs:
            trace_path = args.output / f"{name}.json"
            capture_path = args.output / f"{name}.npz"
            if not (trace_path.is_file() and capture_path.is_file()):
                incident = None
                if args.mode == "incident":
                    path = args.output / f"{name}-incident.json"
                    incident = CameraIncident(path, recognizer["gate"]) if recognizer else Incident(path, name)
                if args.fixed_reference:
                    from phase2.fixed import render_fixed
                    condition = name.rsplit("-", 1)[1]
                    summary, capture = render_fixed(env, cfg, settings, args.fixed_reference, condition,
                                                    human, pose, PARTS, set_human)
                    summary["id"] = name
                else:
                    summary, capture = episode(env, policy, settings, name, command, human, stop, incident, args.brake_ramp_s, args.hold_stance, args.viewer_port is not None)
                summary["floor_grip"] = args.grip
                summary["onset_rest"] = (TRAJECTORIES | EXTENDED).get(human)
                if human in EXTENDED:
                    summary["split"] = EXTENDED[human].get("split", "integration-only")
                    summary["source_type"] = "original synthetic authored kinematic motion"
                    summary["external_source_license"] = None
                atomic_npz(capture_path, **capture)
                atomic_json(trace_path, summary)
                print(f"{name}: {len(capture['rgb'])} frames, events {summary['events']}", flush=True)
            manifest.append({"id": name, "trace": trace_path.name, "capture": capture_path.name})
        atomic_json(args.output / "manifest.json", {"mode": args.mode, "grip": args.grip, "settings": settings, "episodes": manifest})
        if args.viewer_port is not None:
            print("Episode finished. Keeping the viewer open for 45 seconds.", flush=True)
            viewer_wait(env, 45.)
    finally:
        env.close()


if __name__ == "__main__":
    main()
