"""Record three bounded G1 locomotion traces using the published Newton policy."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab.sim as sim
from isaaclab.sensors import CameraCfg, ImuCfg
from isaaclab.utils.dict import to_dict
from isaaclab.utils.math import quat_apply
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg
import isaaclab_tasks  # Registers Gym tasks.
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

from collect import source_clips
from common import atomic_json, atomic_npz, read_config
from scene import PARTS
from scripts.g1_room import human, replay, room
from scripts.check_replay_geometry import check_clip

CONDITIONS = {"stand": (0., 0., 0.), "walk": (.35, 0., 0.), "turn": (0., 0., .25)}
LINK = "{ENV_REGEX_NS}/Robot/torso_link"
OFFSET_M = (.23, 0., .08)


def readings(robot, imu):
    return {name: getattr(data, field).torch[0].cpu().tolist() for name, data, field in (
        ("position_w_m", robot, "root_pos_w"),
        ("orientation_w_xyzw", robot, "root_quat_w"),
        ("velocity_b_m_s", robot, "root_lin_vel_b"),
        ("angular_velocity_b_rad_s", robot, "root_ang_vel_b"),
        ("joint_position_rad", robot, "joint_pos"),
        ("joint_velocity_rad_s", robot, "joint_vel"),
        ("imu_acceleration_b_m_s2", imu, "lin_acc_b"),
        ("imu_gyro_b_rad_s", imu, "ang_vel_b"),
    )}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--clip", help="Procedural source ID from pilot.json, such as bend-validation")
    selector.add_argument("--all-clips", action="store_true")
    parser.add_argument("--response-model", type=Path, help="Run live fall inference and stop the walking G1")
    parser.add_argument("--threshold", type=float, default=.5)
    args = parser.parse_args()
    if args.response_model and (args.clip is None or not 0 < args.threshold < 1):
        parser.error("Response requires --clip and a probability threshold between 0 and 1")
    if args.response_model:
        from scripts.g1_stop import G1Stop
    clips = {clip["id"]: clip for clip in source_clips(read_config())}
    if args.clip is not None and args.clip not in clips:
        parser.error(f"Unknown source ID: {args.clip}")
    selected = list(clips.values()) if args.all_clips else [clips.get(args.clip)]
    # Keep capsule dimensions fixed across clips sharing one Newton scene.
    selected = [dict(clip, stature=1.) if clip is not None else None for clip in selected]
    has_human = selected[0] is not None
    if has_human:
        for clip in selected:
            check_clip(clip, 4.4 if args.response_model else 2.5, fixed_stature=True)
    geometry_revision = hashlib.sha256(
        Path("scene.py").read_bytes() + Path("collect.py").read_bytes()
        + Path("scripts/g1_room.py").read_bytes() + Path(__file__).read_bytes()
    ).hexdigest()
    controller_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    task = "Isaac-Velocity-Flat-G1"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=1, overrides=("physics=newton_mjwarp",))
    cfg.seed = 231
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    room(cfg.scene)
    if has_human:
        human(cfg.scene, selected[0])
    cfg.observations.policy.enable_corruption = False
    cfg.commands.base_velocity.heading_command = False
    cfg.commands.base_velocity.ranges.heading = None
    cfg.commands.base_velocity.rel_standing_envs = 0.
    cfg.scene.phase1_camera = CameraCfg(
        prim_path=f"{LINK}/Phase1Camera", width=320, height=240, data_types=["rgb"],
        offset=CameraCfg.OffsetCfg(pos=OFFSET_M, convention="world"),
        spawn=sim.PinholeCameraCfg(focal_length=10., horizontal_aperture=20.955, clipping_range=(.05, 30.)),
        renderer_cfg=NewtonWarpRendererCfg(),
    )
    cfg.scene.phase1_imu = ImuCfg(prim_path=LINK)
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
    env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
    try:
        runner = OnPolicyRunner(env, to_dict(agent), log_dir=None, device="cuda:0")
        runner.load(str(args.checkpoint), map_location="cuda:0")
        policy = runner.get_inference_policy(device="cuda:0")
        scene = env.unwrapped.scene
        robot, imu, camera = scene["robot"], scene["phase1_imu"], scene["phase1_camera"]
        assets = {name: scene[f"human_{name}"] for name in PARTS} if has_human else {}
        torso = robot.body_names.index("torso_link")
        offset = torch.tensor([OFFSET_M], device="cuda:0")
        command_term = env.unwrapped.command_manager.get_term("base_velocity")
        args.output.mkdir(parents=True, exist_ok=True)
        for clip in selected:
            output = args.output / clip["id"] if args.all_clips else args.output
            output.mkdir(parents=True, exist_ok=True)
            metadata_path = output / "g1-motion.json"
            if args.all_clips and metadata_path.exists():
                existing = json.loads(metadata_path.read_text())
                if (existing.get("geometry_revision") == geometry_revision
                        and existing.get("controller_sha256") == controller_sha
                        and existing.get("human_source") == clip
                        and all((output / f"g1-{name}.npz").is_file() for name in CONDITIONS)):
                    continue
                raise ValueError(f"Existing capture is incomplete or from a different revision: {output}")
            print(f"Collecting {clip['id'] if clip is not None else 'locomotion-only'}", flush=True)
            runs = {}
            paired = None
            max_pose_error = {}
            conditions = {"walk": CONDITIONS["walk"]} if args.response_model else CONDITIONS
            response = G1Stop(args.response_model, output, args.threshold) if args.response_model else None
            with torch.inference_mode():
                for name, command in conditions.items():
                    for field, target in zip(("lin_vel_x", "lin_vel_y", "ang_vel_z"), command, strict=True):
                        setattr(command_term.cfg.ranges, field, (target, target))
                    env.seed(cfg.seed)
                    obs, _ = env.reset()
                    trace, frames, frame_times = [], [], []
                    camera_poses, human_joints, human_pose_errors = [], [], []
                    for step in range(220 if response else 125):
                        elapsed = (step + 1) * env.unwrapped.step_dt
                        if clip is not None:
                            joints, expected = replay(assets, clip, elapsed)
                        obs, _, done, _ = env.step(policy(obs))
                        if bool(done[0]):
                            raise RuntimeError(f"{name} G1 terminated at {elapsed:.2f} s")
                        sample = dict(time_s=elapsed, command=command_term.command[0].cpu().tolist(),
                                      reset=bool(done[0]), **readings(robot.data, imu.data))
                        trace.append(sample)
                        if response:
                            response.measure(sample)
                        if step % 3 == 0:
                            # The USD hierarchy alone does not track the live Newton body pose.
                            torso_position = robot.data.body_link_pos_w.torch[:, torso]
                            torso_orientation = robot.data.body_link_quat_w.torch[:, torso]
                            position = torso_position + quat_apply(torso_orientation, offset)
                            camera.set_world_poses(position, torso_orientation, convention="world")
                            camera.update(0., force_recompute=True)
                            frames.append(camera.data.output["rgb"].torch[0].cpu().numpy().copy())
                            frame_times.append(elapsed)
                            if response and response.observe(frames, sample, camera.data.intrinsic_matrices.torch[0].cpu().numpy()):
                                command_term.command[0].zero_()
                            camera_poses.append(torch.cat((camera.data.pos_w.torch[0],
                                                           camera.data.quat_w_world.torch[0])).cpu().tolist())
                            if not torch.allclose(camera.data.pos_w.torch, position, atol=1e-4):
                                raise RuntimeError("Camera did not follow the Newton torso pose")
                            if clip is not None:
                                observed = np.stack([asset.data.root_pos_w.torch[0].cpu().numpy()
                                                     for asset in assets.values()])
                                human_pose_errors.append(float(np.max(np.abs(observed - expected))))
                                human_joints.append(joints)
                    if human_pose_errors and max(human_pose_errors) > .01:
                        raise RuntimeError(f"{name} human placement drift: {max(human_pose_errors):.3f} m")
                    rgb = np.stack(frames)
                    joints = np.asarray(human_joints)
                    if (rgb.shape != (len(frame_times) if response else 42, 240, 320, 3)
                            or rgb.dtype != np.uint8):
                        raise RuntimeError(f"{name} produced unexpected RGB shape or dtype: {rgb.shape}, {rgb.dtype}")
                    if paired is None:
                        paired = frame_times, joints
                    elif frame_times != paired[0] or not np.array_equal(joints, paired[1]):
                        raise RuntimeError(f"{name} did not reproduce the matched timestamps and joints")
                    atomic_npz(output / f"g1-{name}.npz", rgb=rgb,
                               time_s=frame_times, camera_pose_w_xyzw=camera_poses,
                               human_joints_w_m=joints)
                    max_pose_error[name] = max(human_pose_errors, default=0.)
                    runs[name] = trace
                    if response:
                        response.finish(frames)
                    print(f"{name}: {len(trace)} telemetry samples, {len(frames)} frames", flush=True)
            metadata = {"task": task, "seed": cfg.seed, "camera_link": LINK,
                        "human_source": clip, "geometry_revision": geometry_revision,
                        "camera_offset_m": OFFSET_M,
                        "asset": cfg.scene.robot.spawn.usd_path, "joint_names": robot.joint_names,
                        "controller_sha256": controller_sha, "maximum_replay_position_error_m": max_pose_error,
                        "intrinsics": camera.data.intrinsic_matrices.torch[0].cpu().tolist(), "traces": runs}
            atomic_json(metadata_path, metadata)
        if args.all_clips:
            manifest = {
                "schema": 1, "geometry_revision": geometry_revision, "controller_sha256": controller_sha,
                "episodes": [{"clip_id": clip["id"], "split": clip["split"], "condition": condition,
                              "rgb": f"{clip['id']}/g1-{condition}.npz",
                              "telemetry": f"{clip['id']}/g1-motion.json"}
                             for clip in selected for condition in CONDITIONS],
            }
            atomic_json(args.output / "manifest.json", manifest)
    finally:
        env.close()


if __name__ == "__main__":
    main()
