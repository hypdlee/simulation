"""Evaluate frozen Phase 1 recognizers on new Phase 2 scenarios without fitting."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from common import atomic_json
from recognize import METHODS, open_checkpoint, window
from scripts.prepare_g1_dataset import make_episode

LABELS = ("ordinary", "fall_observed", "person_on_floor_cause_unknown")


def collapse(label):
    return {"fall": LABELS[1], "on_floor": LABELS[2]}.get(label, LABELS[0])


def target(metadata, timestamp):
    activity = metadata["activity"]
    if activity == LABELS[2]:
        return activity
    if activity == LABELS[1] and timestamp >= metadata["onset_s"]:
        return activity
    return LABELS[0]


def score(rows):
    actual = [row["expected"] for row in rows]
    predicted = [row["prediction"] for row in rows]
    metrics = classification_report(actual, predicted, labels=LABELS, zero_division=0, output_dict=True)
    delays = {}
    for row in rows:
        if row["expected"] == LABELS[1]:
            delays.setdefault(row["episode"], None)
            if row["prediction"] == LABELS[1] and delays[row["episode"]] is None:
                delays[row["episode"]] = row["time_s"] - row["onset_s"]
    confidences = [row["confidence"] for row in rows if row["confidence"] is not None]
    return {"macro_f1": metrics["macro avg"]["f1-score"] if set(actual) == set(LABELS) else None,
            "fall_predictions_on_nonthreat_windows": sum(a != LABELS[1] and b == LABELS[1]
                                                         for a, b in zip(actual, predicted, strict=True)),
            "nonfall_windows": sum(label != LABELS[1] for label in actual),
            "per_class": {label: metrics[label] for label in LABELS},
            "confusion_matrix": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
            "missed_fall_renders": sum(value is None for value in delays.values()), "fall_delay_s": delays,
            "mean_confidence": float(np.mean(confidences)) if confidences else None,
            "median_processing_ms": float(np.median([row["processing_ms"] for row in rows])),
            "independent_authored_source_ids": len({row["source_id"] for row in rows}),
            "errors": [row for row in rows if row["prediction"] != row["expected"]][:12]}


def load_examples(directories):
    for directory in directories:
        manifest = json.loads((directory / "manifest.json").read_text())
        for entry in manifest["episodes"]:
            trace = json.loads((directory / entry["trace"]).read_text())
            with np.load(directory / entry["capture"], allow_pickle=False) as raw:
                data = make_episode(raw, trace["trace"], np.asarray(trace["intrinsics"]))
            yield entry["id"], trace, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("captures", type=Path, nargs="+")
    args = parser.parse_args()
    examples = list(load_examples(args.captures))
    if len({name for name, _, _ in examples}) != len(examples):
        raise ValueError("Evaluation capture IDs must be unique")
    result = {"protocol": "Frozen Phase 1 models. No Phase 2 training or threshold tuning.",
              "label_order": LABELS, "false_alarms_per_hour": None, "methods": {}}
    for method in (*METHODS, "feedback_delayed"):
        base = "feedback" if method == "feedback_delayed" else method
        state = open_checkpoint(args.checkpoints / f"{base}.pkl")
        config, model = state["config"], state["model"]
        result["checkpoint_dataset_id"] = state["dataset_id"]
        delay = round(config["fps"] / 2) if method == "feedback_delayed" else 0
        earliest = (config["window"] - 1) * config["history_stride"]
        rows = []
        for name, trace, data in examples:
            metadata = trace["onset_rest"]
            for index in range(earliest, len(data["time_s"])):
                t = float(data["time_s"][index])
                started = time.perf_counter()
                features = window(data, index, config, base, delay)
                probability = model.predict_proba(features[None])[0]
                elapsed = (time.perf_counter() - started) * 1000
                collapsed = {label: 0. for label in LABELS}
                for klass, value in zip(model.classes_, probability, strict=True):
                    collapsed[collapse(klass)] += float(value)
                top = max(collapsed, key=collapsed.get)
                rows.append({"episode": name, "source_id": trace["human_source_id"], "time_s": t,
                             "condition": name.rsplit("-", 1)[1], "split": metadata.get("split", "integration-only"),
                             "onset_s": metadata["onset_s"], "expected": target(metadata, t),
                             "prediction": top, "confidence": float(collapsed[top]), "processing_ms": elapsed})
        result["methods"][method] = {
            "integration": score([row for row in rows if row["split"] != "held-out-integration"]),
            "by_condition": {condition: score([row for row in rows if row["condition"] == condition
                                               and row["split"] != "held-out-integration"])
                             for condition in ("stand", "walk", "turn")},
            "combined_challenge": score([row for row in rows if row["split"] == "held-out-integration"]),
        }
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()
