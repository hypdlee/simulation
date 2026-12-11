"""Save and validate a small RGB or depth recording from Isaac Lab 3.0."""
import argparse
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # Registers Gym tasks.
from isaaclab_tasks.utils import parse_env_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=("rgb", "depth"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    task = "Isaac-Cartpole-Camera-Direct"
    overrides = ("physics=newton_mjwarp", "renderer=newton_renderer", f"presets={args.modality}")
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=1, overrides=overrides)
    cfg.seed = 231
    started = time.monotonic()
    env = gym.make(task, cfg=cfg)
    try:
        env.reset()
        camera = env.unwrapped.scene["tiled_camera"]
        frames, timestamps = [], []
        for step in range(24):
            action = torch.full(env.action_space.shape, 0.45, device="cuda:0")
            env.step(action)
            if step % 4 == 0:
                output = camera.data.output
                key = args.modality
                if key == "depth" and key not in output:
                    key = "distance_to_image_plane"
                frames.append(output[key].torch[0].detach().cpu().numpy().copy())
                timestamps.append((step + 1) * env.unwrapped.step_dt)
        frames = np.stack(frames)
        if frames.shape[:3] != (6, 96, 96) or np.array_equal(frames[0], frames[-1]):
            raise RuntimeError(f"Unexpected or unchanging {args.modality} frames {frames.shape}")
        if args.modality == "depth":
            finite = frames[frames > 0]
            if (not np.isfinite(frames).all() or np.any(frames < 0)
                    or not np.all(np.any(frames > 0, axis=(1, 2, 3)))):
                raise RuntimeError("Expected zero ray misses and positive finite surfaces in each frame")
        else:
            finite = frames.reshape(-1)
            if frames.ndim != 4 or frames.shape[-1] != 3:
                raise RuntimeError(f"Unexpected RGB channel layout {frames.shape}")
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output / f"{args.modality}.npz", frames=frames, time_s=timestamps)
        summary = {"task": task, "overrides": overrides, "output_key": key,
                   "shape": frames.shape, "dtype": str(frames.dtype), "time_s": timestamps,
                   "positive_surface_fraction": float(finite.size / frames.size) if args.modality == "depth" else None,
                   "depth_semantics": "meters along the camera forward axis; zero marks a ray miss"
                   if args.modality == "depth" else None,
                   "min": float(finite.min()), "max": float(finite.max()),
                   "elapsed_s": time.monotonic() - started}
        (args.output / f"{args.modality}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary))
    finally:
        env.close()


if __name__ == "__main__":
    main()
