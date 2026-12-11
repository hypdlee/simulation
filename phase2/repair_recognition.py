"""Simulation-only RGB person-track baseline with held-out-source evaluation."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import binary_opening, label
from sklearn.ensemble import RandomForestClassifier

from common import atomic_json
from phase2.evaluate_transfer import LABELS, score, target


def person_shape(image):
    """Measure the blue avatar clothing in rendered RGB without scene labels or world poses."""
    red, green, blue = image.astype(np.int16).transpose(2, 0, 1)
    candidate = (blue - red > 34) & (blue - green > 12) & (green - red > 12)
    components, n = label(binary_opening(candidate))
    if not n:
        return None
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    largest = sizes.argmax()
    if sizes[largest] < 30:
        return None
    y, x = np.where(components == largest)
    left, right = np.percentile(x, (5, 95))
    top, bottom = np.percentile(y, (5, 95))
    width, height = max(1., right - left), max(1., bottom - top)
    covariance = np.cov(x, y)
    angle = .5 * np.arctan2(2 * covariance[0, 1], covariance[0, 0] - covariance[1, 1])
    return np.array([x.mean() / image.shape[1], y.mean() / image.shape[0],
                     np.log(width / height), np.log(width * height),
                     np.cos(2 * angle), np.sin(2 * angle)])


def observations(rgb, gyro):
    # Work entirely from past RGB and optional onboard gyro. Preserve a missing-evidence state.
    first = None
    latest = None
    started = time.perf_counter()
    samples = []
    rows = []
    for i, frame in enumerate(rgb):
        shape = person_shape(frame)
        if shape is not None:
            first = shape if first is None else first
            latest = shape
        samples.append(latest)
        if i < 14:
            continue
        before = [samples[i - lag] for lag in (2, 4, 8, 14)]
        elapsed = (time.perf_counter() - started) * 1000
        if shape is None or any(value is None for value in before):
            rows.append((i, None, None, elapsed))
        else:
            # Differences capture a quick downward transition as well as the resulting orientation.
            history = np.concatenate([shape - value for value in before])
            sample = np.r_[shape, first, shape - first, history]
            gyro_history = np.r_[gyro[i], gyro[i-4:i+1].mean(axis=0), gyro[i-14:i+1].mean(axis=0)]
            rows.append((i, sample, gyro_history, elapsed))
        started = time.perf_counter()
    return rows


def load(directories, fault=None):
    result = []
    for directory in directories:
        manifest = json.loads((directory / "manifest.json").read_text())
        for entry in manifest["episodes"]:
            meta = json.loads((directory / entry["trace"]).read_text())
            with np.load(directory / entry["capture"], allow_pickle=False) as data:
                rgb, times = data["rgb"], data["time_s"]
            raw = meta["trace"]
            trace_times = np.array([sample["time_s"] for sample in raw])
            indices = np.searchsorted(trace_times, times)
            gyro = np.array([raw[index]["imu_gyro_b_rad_s"] for index in indices])
            if fault == "gyro_bias":
                gyro[:, 2] += .08
            if fault == "gyro_delay":
                gyro = gyro[np.maximum(0, np.arange(len(gyro)) - 2)]
            for i, features, sensors, preprocessing in observations(rgb, gyro):
                result.append({"episode": entry["id"], "source_id": meta["human_source_id"],
                               "condition": entry["id"].rsplit("-", 1)[1], "time_s": float(times[i]),
                               "expected": target(meta["onset_rest"], times[i]),
                               "onset_s": meta["onset_rest"]["onset_s"], "features": features,
                               "sensors": sensors, "processing_ms": preprocessing})
    return result


def train_predict(train, test, feedback):
    """Fit with one authored source held out; all its views remain together."""
    def vector(row):
        return np.r_[row["features"], row["sensors"]] if feedback else row["features"]

    available = [row for row in train if row["features"] is not None]
    y = [row["expected"] for row in available]
    # A floor pose can be recognized on first sight without inferring a fall.
    floor_prior = LABELS[2] not in y
    classifier = RandomForestClassifier(n_estimators=120, max_depth=9, min_samples_leaf=5,
                                        random_state=231, class_weight="balanced", n_jobs=1)
    classifier.fit([vector(row) for row in available], y)
    tested = [row for row in test if row["features"] is not None]
    started = time.perf_counter()
    probabilities = classifier.predict_proba([vector(row) for row in tested]) if tested else []
    inference_ms = (time.perf_counter() - started) * 1000 / max(1, len(tested))
    iterator = iter(probabilities)
    rows = []
    for row in test:
        features = row["features"]
        if features is None:
            chosen, confidence = "unclear", 0.
        else:
            scores = next(iterator)
            initial_is_horizontal = features[8] > .30 and features[10] > .45
            currently_horizontal = features[2] > .30 and features[4] > .45
            chosen = str(classifier.classes_[scores.argmax()])
            confidence = float(scores.max())
            if floor_prior and initial_is_horizontal and currently_horizontal:
                chosen, confidence = LABELS[2], None
        rows.append({**{key: value for key, value in row.items() if key not in ("features", "sensors")},
                     "prediction": chosen, "confidence": confidence,
                     "processing_ms": row["processing_ms"] + inference_ms})
    return rows


def floor_pose(features, offset=0):
    return features[offset + 2] > .30 and features[offset + 4] > .45


def event_label(shape, initial, vertical_change, gate):
    if shape is None or initial is None or vertical_change is None:
        return "unclear"
    if floor_pose(initial):
        return LABELS[2] if floor_pose(shape) else LABELS[0]
    return LABELS[1] if shape[1] > .50 and vertical_change >= gate else LABELS[0]


def event_predict(train, test):
    """Calibrate a downward-transition gate on benign training windows and latch the event."""

    def transition(features):
        # Element 31 is the normalized vertical-centroid change over eight frames (0.48 s).
        return features[31] if features[1] > .50 and not floor_pose(features, 6) else 0.

    benign = [transition(row["features"]) for row in train
              if row["features"] is not None and row["expected"] != LABELS[1]]
    gate = max(.10, max(benign, default=0.)) + .006
    detected = set()
    rows = []
    for row in test:
        features = row["features"]
        if row["episode"] in detected:
            chosen = LABELS[1]
        elif features is None:
            chosen = "unclear"
        else:
            chosen = event_label(features[:6], features[6:12], features[31], gate)
            if chosen == LABELS[1]:
                detected.add(row["episode"])
        rows.append({**{k: v for k, v in row.items() if k not in ("features", "sensors")},
                     "prediction": chosen, "confidence": None,
                     "development_gate": gate})
    return rows


def assess(rows):
    value = score(rows)
    value["unclear_windows"] = sum(row["prediction"] == "unclear" for row in rows)
    value["window_count"] = len(rows)
    value["unclear_by_expected"] = {label: sum(row["prediction"] == "unclear" and row["expected"] == label
                                               for row in rows) for label in LABELS}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stress", type=Path, required=True)
    parser.add_argument("capture", type=Path, nargs="+")
    args = parser.parse_args()
    rows = load(args.capture)
    stress = load([args.stress])
    faults = {name: load([args.stress], name) for name in ("gyro_bias", "gyro_delay")}
    sources = sorted({row["source_id"] for row in rows})
    if set(sources) & {row["source_id"] for row in stress}:
        raise ValueError("Challenge source leaked into training")
    report = {"protocol": "Exploratory development on inspected simulator captures, with thresholds or weights fit leave-one-authored-source-out and all camera views kept together. Combined challenge never fit.",
              "feature_scope": "Color-specific synthetic RGB track. No simulation poses, timing labels, or contact used as model input.",
              "sources": sources, "methods": {}}
    for name, feedback in (("rgb_track", False), ("rgb_track_with_gyro", True)):
        predicted = []
        for held_out in sources:
            train = [row for row in rows if row["source_id"] != held_out]
            test = [row for row in rows if row["source_id"] == held_out]
            predicted.extend(train_predict(train, test, feedback))
        report["methods"][name] = {"out_of_source": assess(predicted),
            "by_condition": {condition: assess([row for row in predicted if row["condition"] == condition])
                             for condition in ("stand", "walk", "turn")},
            "combined_challenge": assess(train_predict(rows, stress, feedback)),
            "challenge_faults": {key: assess(train_predict(rows, variant, feedback))
                                 for key, variant in faults.items()} if feedback else {}}
    events = []
    for held_out in sources:
        train = [row for row in rows if row["source_id"] != held_out]
        test = [row for row in rows if row["source_id"] == held_out]
        events.extend(event_predict(train, test))
    event_report = assess(events)
    event_report.pop("mean_confidence")  # The rule does not estimate probabilities.
    report["methods"]["rgb_latched_event"] = {
        "out_of_source": event_report,
        "gate_by_excluded_source": {source: next(row["development_gate"] for row in events
                                                if row["source_id"] == source) for source in sources},
        "combined_challenge": assess(event_predict(rows, stress)),
    }
    report["methods"]["rgb_latched_event"]["combined_challenge"].pop("mean_confidence")
    atomic_json(args.output, report)


if __name__ == "__main__":
    main()
