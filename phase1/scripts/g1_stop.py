"""Causal activity inference and local simulated stop reporting."""
import numpy as np
from PIL import Image, ImageDraw

from common import atomic_file, atomic_json
from recognize import open_checkpoint, window
from scripts.prepare_g1_dataset import feedback_values


class G1Stop:
    linear_limit = .10
    angular_limit = .18
    dwell_samples = 10

    def __init__(self, checkpoint, directory, threshold):
        state = open_checkpoint(checkpoint)
        self.model, self.config, self.method = state["model"], state["config"], state["method"]
        if self.config.get("feedback_channels") != 80 or self.method != "feedback":
            raise ValueError("The G1 response requires a measured-feedback checkpoint")
        self.directory = directory
        self.threshold = threshold
        self.observations = []
        self.feedback = []
        self.events = []
        self.probabilities = []
        self.streak = 0
        self.dwell = 0
        self.status = "monitoring"
        self.alert = {"test": True, "delivery": "local JSON file", "dataset_id": state["dataset_id"],
                      "fall_probability_threshold": threshold, "trigger_frames": 2,
                      "maximum_planar_speed_m_s": self.linear_limit,
                      "maximum_angular_speed_rad_s": self.angular_limit,
                      "stop_dwell_samples": self.dwell_samples, "events": self.events}

    def save_alert(self):
        atomic_json(self.directory / "alert.json", self.alert)

    def observe(self, frames, sample, intrinsics):
        self.feedback.append(feedback_values([sample])[0])
        index = len(frames) - 1
        first = (self.config["window"] - 1) * self.config["history_stride"]
        if index < first:
            self.observations.append({"stop_state": self.status})
            return False
        feedback = np.asarray(self.feedback)
        data = {"rgb": frames, "robot_feedback": feedback, "gyro_z_rad_s": feedback[:, 2],
                "intrinsics": intrinsics}
        features = window(data, index, self.config, self.method)[None, :]
        scores = self.model.predict_proba(features)[0]
        fall_probability = float(scores[np.where(self.model.classes_ == "fall")[0][0]])
        self.probabilities.append(fall_probability)
        activity = str(self.model.classes_[scores.argmax()])
        observation = {"time_s": sample["time_s"], "activity": activity,
                       "confidence": float(scores.max()), "fall_probability": fall_probability}
        request = False
        if self.status == "monitoring":
            self.streak = self.streak + 1 if fall_probability >= self.threshold else 0
            if self.streak == 2:
                request = True
                self.status = "stop_requested"
                evidence = dict(observation, stop_state=self.status)
                self.events.extend([dict(event="stop_request", **evidence),
                                    dict(event="test_alert_delivered", **evidence)])
                self.save_alert()
        self.observations.append(dict(observation, stop_state=self.status))
        return request

    def measure(self, sample):
        if self.status != "stop_requested":
            return
        linear = float(np.linalg.norm(sample["velocity_b_m_s"][:2]))
        angular = float(np.linalg.norm(sample["angular_velocity_b_rad_s"]))
        stationary = linear <= self.linear_limit and angular <= self.angular_limit
        self.dwell = self.dwell + 1 if stationary else 0
        if self.dwell == self.dwell_samples:
            self.status = "stop_confirmed"
            evidence = {"time_s": sample["time_s"], "planar_speed_m_s": linear,
                        "angular_speed_rad_s": angular, "stop_state": self.status}
            self.events.extend([dict(event="measured_stop", **evidence),
                                dict(event="test_alert_updated", **evidence)])
            self.save_alert()

    def finish(self, frames):
        self.alert["final_state"] = self.status
        self.alert["maximum_fall_probability"] = max(self.probabilities, default=0.)
        self.save_alert()
        atomic_json(self.directory / "recognition.json", self.observations)
        images = []
        for frame, observation in zip(frames, self.observations, strict=True):
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, image.width, 20), fill="#181820")
            score = observation.get("fall_probability")
            label = f"Fall probability {score:.0%}" if score is not None else "Collecting history"
            draw.text((6, 4), f"{label} | {observation['stop_state']}", fill="white")
            images.append(image)
        with atomic_file(self.directory / "replay.gif") as output:
            images[0].save(output, format="GIF", save_all=True, append_images=images[1:],
                           duration=round(1000 / self.config["fps"]), loop=0)
