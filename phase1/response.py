"""Replay a model-triggered stop of the scripted observer and a local test alert."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from collect import record
from common import atomic_file, atomic_json
from recognize import open_checkpoint, window
from scene import observer_pose

THRESHOLD = .5
DEBOUNCE = 2
BRAKE_SECONDS = .30
MAX_LINEAR_SPEED = .03
MAX_YAW_SPEED = .03


def recognition(data, model, config, method):
    first = (config["window"] - 1) * config["history_stride"]
    for index in range(first, len(data["time_s"])):
        probability = model.predict_proba(window(data, index, config, method)[None])[0]
        best = int(probability.argmax())
        yield index, {"activity": str(model.classes_[best]), "confidence": float(probability[best]),
                      "fall_probability": float(probability[list(model.classes_).index("fall")]),
                      "entropy_nats": float(-np.sum(probability * np.log(np.maximum(probability, 1e-15))))}


def trigger(data, model, config, method):
    streak = 0
    for index, observation in recognition(data, model, config, method):
        streak = streak + 1 if observation["fall_probability"] >= THRESHOLD else 0
        if streak == DEBOUNCE:
            return index
    raise RuntimeError("The fall probability did not trigger the configured response")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clip", default="fall-test")
    parser.add_argument("--condition", default="walk")
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    config = manifest["config"]
    state = open_checkpoint(args.checkpoint)
    if (state["dataset_id"], state["config"]) != (manifest["dataset_id"], config):
        raise ValueError("Checkpoint and dataset differ")
    model, method = state["model"], state["method"]
    clip = next(clip for clip in manifest["clips"] if clip["id"] == args.clip)
    episode = next(item for item in manifest["episodes"]
                   if item["clip_id"] == args.clip and item["condition"] == args.condition)
    with np.load(args.dataset / episode["file"], allow_pickle=False) as source:
        original = dict(source)
    request = trigger(original, model, config, method)
    requested_at = original["time_s"][request]

    def brake(condition, t):
        dt = float(np.clip(t - requested_at, 0, BRAKE_SECONDS))
        effective_time = min(t, requested_at) + dt - dt ** 2 / (2 * BRAKE_SECONDS)
        return observer_pose(condition, effective_time)

    data = record(config, clip, args.condition, observer=brake)
    if not np.array_equal(data["rgb"][:request + 1], original["rgb"][:request + 1]):
        raise RuntimeError("Replay diverged before the stop request")
    if trigger(data, model, config, method) != request:
        raise RuntimeError("Replay did not reproduce the original stop request")
    events, trace = [], {}
    status = "monitoring"
    for index, observation in recognition(data, model, config, method):
        timestamp = data["time_s"][index]
        linear = float(np.linalg.norm(data["scripted_velocity_world_m_s"][index]))
        yaw = abs(float(data["gyro_z_rad_s"][index]))
        if index == request:
            status = "stop_requested"
            events.append({"event": "stop_request", "time_s": timestamp, **observation})
            events.append({"event": "test_alert_delivered", "time_s": timestamp,
                           "delivery": "local file", "stop_state": status, **observation})
        if (index > request and status == "stop_requested"
                and linear <= MAX_LINEAR_SPEED and yaw <= MAX_YAW_SPEED):
            status = "stop_confirmed"
            events.append({"event": "measured_stop", "time_s": timestamp,
                           "linear_speed_m_s": linear, "yaw_speed_rad_s": yaw})
            events.append({"event": "test_alert_updated", "time_s": timestamp,
                           "delivery": "local file", "stop_state": status})
        trace[index] = {"time_s": timestamp, "stop_state": status, "linear_speed_m_s": linear,
                        "yaw_speed_rad_s": yaw, **observation}
    if status != "stop_confirmed":
        raise RuntimeError("The replay ended before a measured stop")
    frames = []
    for index, rgb in enumerate(data["rgb"]):
        image = Image.fromarray(rgb)
        info = trace.get(index)
        label = "Collecting observation history" if info is None else (
            f"{info['activity']} {info['confidence']:.0%} | {info['stop_state']}")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 20), fill="#181820")
        draw.text((5, 4), label, fill="white")
        frames.append(image)
    with atomic_file(args.output / "replay.gif") as handle:
        frames[0].save(handle, format="GIF", save_all=True, append_images=frames[1:],
                       duration=round(1000 / config["fps"]), loop=0)
    atomic_json(args.output / "trace.json", {"dataset_id": manifest["dataset_id"],
                "condition": args.condition, "clip": args.clip, "method": method,
                "threshold": THRESHOLD, "debounce_frames": DEBOUNCE, "trace": list(trace.values())})
    atomic_json(args.output / "alert.json", {"delivery": "local file", "test": True, "events": events})
    print(json.dumps(events, indent=2))


if __name__ == "__main__":
    main()
