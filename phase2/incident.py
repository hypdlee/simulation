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
