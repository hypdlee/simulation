"""Local incident sink for explicitly injected observation scripts."""
from common import atomic_json


class Incident:
    def __init__(self, path, policy):
        self.path = path
        self.policy = policy
        self.events = []
        self.observed_count = 0

    def add(self, event, time_s, **fields):
        self.events.append(dict(event=event, time_s=time_s, **fields))
        atomic_json(self.path, {"observer": "scripted integration input", "policy": self.policy,
                                "events": self.events})

    def consider(self, time_s, speed_m_s, sensors_valid):
        # A deliberately uncertain cue followed by independent scripted corroboration.
        expected = (1.90, 2.02)
        if self.observed_count == len(expected) or time_s + 1e-8 < expected[self.observed_count]:
            return False
        confidence = (.60, .91)[self.observed_count]
        self.observed_count += 1
        qualifies = self.policy == "conservative" or (sensors_valid and confidence >= .85 and speed_m_s >= .04)
        self.add("observation", time_s, activity="possible_fall", confidence=confidence,
                 robot_planar_speed_m_s=speed_m_s, sensors_valid=bool(sensors_valid),
                 decision="request_stop" if qualifies else "await_corroboration")
        return qualifies


class CameraIncident(Incident):
    """Issue local stop requests from the causal, simulation-specific RGB event rule."""

    def __init__(self, path, gate):
        super().__init__(path, "rgb_event_conservative")
        self.gate = gate
        self.history = []
        self.latest = None
        self.initial = None
        self.latched = False

    def add(self, event, time_s, **fields):
        self.events.append(dict(event=event, time_s=time_s, **fields))
        atomic_json(self.path, {"observer": "live RGB color-track event rule", "policy": self.policy,
                                "vertical_transition_gate": self.gate, "events": self.events})

    def consider(self, time_s, speed_m_s, sensors_valid):
        # Live visual decisions are only made when the corresponding image arrives.
        return False

    def image(self, frame, time_s):
        from phase2.repair_recognition import LABELS, event_label, person_shape

        if self.latched:
            return False
        shape = person_shape(frame)
        if shape is not None:
            self.latest = shape
            if self.initial is None:
                self.initial = shape
        self.history.append(self.latest)
        i = len(self.history) - 1
        if i < 14:
            return False
        previous = self.history[i - 8]
        change = None if shape is None or previous is None else shape[1] - previous[1]
        activity = event_label(shape, self.initial, change, self.gate)
        if activity == LABELS[1]:
            self.latched = True
            self.add("observation", time_s, activity=activity, decision="request_stop", confidence=None)
        return self.latched
