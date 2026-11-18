"""Anonymous prediction aggregation.

Uncertain observations are deliberately excluded from attentive/inattentive
rates and are reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

PREDICTIONS = {"Attentive", "Inattentive", "Uncertain"}


@dataclass(frozen=True)
class Aggregate:
    attentive: int
    inattentive: int
    uncertain: int
    detected: int

    @property
    def valid_predictions(self) -> int:
        return self.attentive + self.inattentive

    @property
    def attentive_rate(self) -> float | None:
        if not self.valid_predictions:
            return None
        return 100 * self.attentive / self.valid_predictions

    @property
    def inattentive_rate(self) -> float | None:
        if not self.valid_predictions:
            return None
        return 100 * self.inattentive / self.valid_predictions

    @property
    def coverage(self) -> float | None:
        if not self.detected:
            return None
        return 100 * self.valid_predictions / self.detected


def aggregate_predictions(records: Iterable[Mapping[str, object]]) -> Aggregate:
    """Aggregate prediction records without treating uncertainty as distraction."""

    counts = {"Attentive": 0, "Inattentive": 0, "Uncertain": 0}
    detected = 0
    for record in records:
        prediction = str(record.get("prediction", ""))
        if prediction not in PREDICTIONS:
            raise ValueError(f"Unsupported prediction class: {prediction!r}")
        counts[prediction] += 1
        detected += 1
    return Aggregate(
        attentive=counts["Attentive"],
        inattentive=counts["Inattentive"],
        uncertain=counts["Uncertain"],
        detected=detected,
    )
