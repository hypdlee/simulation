"""Verify the registered G1 flat-ground task and record passive joint/root telemetry."""
import json
import os
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab_tasks  # Registers Gym tasks.
from isaaclab_tasks.utils import parse_env_cfg


def main():
    task = "Isaac-Velocity-Flat-G1"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=1, overrides=("physics=newton_mjwarp",))
    cfg.seed = 231
    ranges = cfg.commands.base_velocity.ranges
    model = {"task": task, "asset": cfg.scene.robot.spawn.usd_path,
             "command_ranges": {key: getattr(ranges, key) for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z")}}
    print(json.dumps(model), flush=True)
    # Passive spawn check. Zero residual action holds the asset's default joint targets.
    ranges.lin_vel_x = ranges.lin_vel_y = ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands.base_velocity.heading_command = False
    env = gym.make(task, cfg=cfg)
    try:
        env.reset()
        robot = env.unwrapped.scene["robot"]
        model["joint_names"] = robot.joint_names
        model["body_names"] = robot.body_names
        samples = []
        for index in range(16):
            actions = torch.zeros(env.action_space.shape, device="cuda:0")
            env.step(actions)
            samples.append({
                "time_s": (index + 1) * env.unwrapped.step_dt,
                "joint_pos_rad": robot.data.joint_pos.torch[0].tolist(),
                "joint_vel_rad_s": robot.data.joint_vel.torch[0].tolist(),
                "root_pos_w_m": robot.data.root_pos_w.torch[0].tolist(),
                "root_lin_vel_w_m_s": robot.data.root_lin_vel_w.torch[0].tolist(),
                "root_ang_vel_w_rad_s": robot.data.root_ang_vel_w.torch[0].tolist(),
            })
        model["samples"] = samples
        temporary = Path("runs/newton/g1-spawn.tmp")
        temporary.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
        os.replace(temporary, "runs/newton/g1-spawn.json")
        print(f"Saved {len(samples)} observations from {len(robot.joint_names)} joints", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
