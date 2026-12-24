"""Track independent feedback clocks. Ticks are compared only within their source."""

import math


def positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


class FeedbackClock:
    def __init__(self, max_age):
        self.max_age = positive(max_age, "feedback_max_age_s")
        self.previous = {}
        self.updated = {}
        self.advanced = set()

    def check(self, stamps, now):
        for key, value in stamps.items():
            if key not in self.previous:
                self.updated[key] = now
            elif value < self.previous[key]:
                raise RuntimeError(f"{key} timestamp moved backwards")
            elif now - self.updated[key] > self.max_age:
                raise RuntimeError(f"{key} feedback gap exceeds {self.max_age:g}s")
            elif value > self.previous[key]:
                self.updated[key] = now
                self.advanced.add(key)
            self.previous[key] = value
        return self.advanced.issuperset(stamps)


def filter_events(events, advanced, gravity, active):
    """Real robot has no reset button. Retain E1's start and tilt checks."""
    if active and -gravity[2] < 0.5:
        return {"damp"}
    if "damp" in events:
        return {"damp"} if active else set()
    if not advanced or -gravity[2] < math.cos(math.pi / 6):
        return set()
    return events & {"stand", "start"}
