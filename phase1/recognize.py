"""Train and evaluate causal temporal activity baselines on fixed source splits."""
import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier

from common import atomic_file, atomic_json

METHODS = ("vision", "rotation", "feedback")
CLASSES = np.array(sorted(("standing", "walk", "quick_sit", "bend", "fall", "lie_down", "on_floor")))


def rotate(image, angle, intrinsics):
    sine, cosine = np.sin(angle), np.cos(angle)
    rotation = np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
    matrix = intrinsics @ rotation @ np.linalg.inv(intrinsics)
    matrix /= matrix[2, 2]
    return image.transform(image.size, Image.Transform.PERSPECTIVE, matrix.ravel()[:8],
                           resample=Image.Resampling.BILINEAR, fillcolor=127)


def window(data, end, config, method, feedback_delay=0):
    start = end - (config["window"] - 1) * config["history_stride"]
    indices = np.arange(start, end + 1, config["history_stride"])
    gyro = data["gyro_z_rad_s"]
    # Delta to the current image, integrated only over observations received by end.
    yaw = np.cumsum(gyro[:end + 1] / config["fps"]) if method == "rotation" else None
    images = []
    for index in indices:
        image = Image.fromarray(data["rgb"][index]).convert("L")
        if yaw is not None:
            image = rotate(image, yaw[index] - yaw[end], data["intrinsics"])
        images.append(np.asarray(image.resize(config["thumbnail"], Image.Resampling.BOX)))
    feedback = np.zeros((len(indices), config.get("feedback_channels", 4)), dtype=np.float32)
    if method == "feedback":
        lookup = np.maximum(0, indices - feedback_delay)
        if "robot_feedback" in data:
            feedback[:] = data["robot_feedback"][lookup]
        else:
            feedback[:, 0] = data["gyro_z_rad_s"][lookup]
            feedback[:, 1:] = data["scripted_acceleration_world_m_s2"][lookup] / 10
    pixels = np.asarray(images, dtype=np.float32) / 255
    pixels -= pixels.mean(axis=(1, 2), keepdims=True)
    return np.concatenate((pixels.ravel(), feedback.ravel()))


def load_dataset(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    clips = {clip["id"]: clip for clip in manifest["clips"]}
    for item in manifest["episodes"]:
        with np.load(directory / item["file"], allow_pickle=False) as data:
            yield item, clips[item["clip_id"]], dict(data)


def build_examples(directory, config, method, split, ablation=None):
    stride = config["training_stride"] if split == "train" else 1
    first = (config["window"] - 1) * config["history_stride"]
    samples, truth, rows, elapsed = [], [], [], []
    for item, clip, data in load_dataset(directory):
        if clip["split"] != split:
            continue
        delay = round(config["fps"] / 2) if ablation == "delayed" else 0
        for index in range(first, len(data["time_s"]), stride):
            t = data["time_s"][index]
            expected = clip["activity"] if clip["onset"] is None or t >= clip["onset"] else "standing"
            started = time.perf_counter()
            samples.append(window(data, index, config, method, delay))
            elapsed.append(time.perf_counter() - started)
            truth.append(expected)
            rows.append({"clip_id": clip["id"], "condition": item["condition"], "time_s": t,
                         "onset_s": clip["onset"], "expected": expected,
                         "in_frame_joint_fraction": data["in_frame_joint_fraction"][index],
                         "environment_occluded_joint_fraction": (data["environment_occluded_joint_fraction"][index]
                                                                if "environment_occluded_joint_fraction" in data else None),
                         "distance_m": data["distance_m"][index]})
    return np.asarray(samples), np.asarray(truth), rows, np.asarray(elapsed)


def report(model, examples):
    x, y, rows, preprocessing = examples
    started = time.perf_counter()
    p = model.predict_proba(x)
    forward_ms = 1000 * (time.perf_counter() - started) / len(x)
    predicted = model.classes_[p.argmax(axis=1)]
    for row, label, probabilities in zip(rows, predicted, p, strict=True):
        row.update(predicted=label, confidence=float(probabilities.max()),
                   entropy_nats=float(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-15)))),
                   fall_probability=float(probabilities[np.flatnonzero(model.classes_ == "fall")[0]]))

    def metrics(mask):
        result = classification_report(y[mask], predicted[mask], labels=CLASSES,
                                       output_dict=True, zero_division=0)
        matrix = confusion_matrix(y[mask], predicted[mask], labels=CLASSES)
        return {"macro_f1": result["macro avg"]["f1-score"],
                "per_class": {label: result[label] for label in CLASSES},
                "confusion_matrix": matrix.tolist()}

    delays = {}
    for row in rows:
        if row["expected"] == "fall":
            key = row["clip_id"] + "/" + row["condition"]
            delays.setdefault(key, None)
            if row["predicted"] == "fall" and delays[key] is None:
                delays[key] = row["time_s"] - row["onset_s"]
    conditions = np.array([row["condition"] for row in rows])
    return {"all": metrics(np.ones(len(y), dtype=bool)),
            "by_condition": {condition: metrics(conditions == condition)
                             for condition in sorted(set(conditions))},
            "fall_delays_s": delays, "missed_falls": sum(value is None for value in delays.values()),
            "mean_entropy_nats": float(np.mean([row["entropy_nats"] for row in rows])),
            "preprocess_median_ms": float(np.median(preprocessing) * 1000),
            "batch_forward_ms_per_window": forward_ms,
            "errors": [row for row in rows if row["expected"] != row["predicted"]],
            "continuous_ordinary_exposure_hours": None}


def open_checkpoint(path):
    # Only load checkpoints produced by this project from a trusted run directory.
    with path.open("rb") as handle:
        return pickle.load(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=20, help="Target total epochs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    config = manifest["config"]
    results = {"dataset_id": manifest["dataset_id"], "config": config,
               "class_order": CLASSES.tolist(), "methods": {}}
    splits = ("validation",) if args.validation_only else ("validation", "test")
    for method in METHODS:
        checkpoint = args.output / f"{method}.pkl"
        previous = args.output / f"{method}.previous.pkl"
        model = MLPClassifier(hidden_layer_sizes=(32,), activation="tanh", batch_size=32,
                              learning_rate_init=.002, random_state=np.random.RandomState(config["seed"]))
        epoch = 0
        if args.resume:
            state = open_checkpoint(checkpoint)
            if (state["dataset_id"], state["method"], state["config"]) != (manifest["dataset_id"], method, config):
                raise ValueError(f"Checkpoint does not match dataset or method: {checkpoint}")
            model, epoch = state["model"], state["epoch"]
            if args.epochs < epoch:
                parser.error("Target epoch precedes checkpoint")
        elif checkpoint.exists():
            parser.error(f"{checkpoint} exists. Use --resume or a fresh output directory.")
        x, y, _, _ = build_examples(args.dataset, config, method, "train")
        for step in range(epoch + 1, args.epochs + 1):
            model.partial_fit(x, y, classes=CLASSES)
            if checkpoint.exists():
                old = checkpoint.read_bytes()
                with atomic_file(previous) as handle:
                    handle.write(old)
            with atomic_file(checkpoint) as handle:
                pickle.dump(dict(model=model, epoch=step, config=config, method=method,
                                 dataset_id=manifest["dataset_id"]), handle)
        print(f"{method}: epochs {epoch} -> {args.epochs}, optimizer steps {model._optimizer.t}", flush=True)
        results["methods"][method] = {
            split: report(model, build_examples(args.dataset, config, method, split))
            for split in splits
        }
        if method == "feedback":
            results["methods"]["feedback_delayed"] = {
                split: report(model, build_examples(args.dataset, config, method, split, "delayed"))
                for split in splits}
    name = "validation.json" if args.validation_only else "results.json"
    atomic_json(args.output / name, results)


if __name__ == "__main__":
    main()
