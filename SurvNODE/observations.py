"""Column mappings for common survival and multistate observation formats."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class _Intervals:
    rows: np.ndarray  # Positions of the baseline or entry-visit covariates.
    start: np.ndarray
    stop: np.ndarray
    origin: np.ndarray
    destination: np.ndarray
    event: np.ndarray | None  # Panel observations have no exact-event indicator.


def _column(frame, name):
    if name not in frame.columns:
        raise ValueError(f"Missing column {name!r}")
    return frame[name]


def _times(frame, name):
    values = _column(frame, name)
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        raise ValueError(f"Time column {name!r} must contain numeric elapsed times")
    times = values.to_numpy(dtype=np.float64, na_value=np.nan)
    if not (np.isfinite(times) & (times >= 0)).all():
        raise ValueError(f"Time column {name!r} must be finite and nonnegative")
    return times


def _event(frame, name):
    values = _column(frame, name)
    if not values.isin([0, 1]).all():
        raise ValueError(f"Event column {name!r} must contain only 0/1 or booleans")
    return values.to_numpy(dtype=bool)


def _spells(frame, start, stop, origin, destination, event):
    begin = np.zeros(len(frame)) if start is None else _times(frame, start)
    end = _times(frame, stop)
    if (end < begin).any():
        raise ValueError("A spell ends before its entry time")
    dest = np.where(event, destination, origin)
    if pd.isna(origin).any() or pd.isna(dest).any():
        raise ValueError("Every origin and observed destination needs a state label")
    return _Intervals(np.arange(len(frame)), begin, end, origin, dest, event)


@dataclass(frozen=True)
class Survival:
    """One row per individual. Optional entry and exit use the same time origin."""

    time: str = "time"
    event: str = "event"
    entry: str | None = None

    def _intervals(self, frame):
        origin = np.full(len(frame), "alive", dtype=object)
        return _spells(frame, self.entry, self.time, origin, "dead", _event(frame, self.event))


@dataclass(frozen=True)
class CompetingRisks:
    """One row per individual with an event cause or an explicit censoring code."""

    time: str = "time"
    cause: str = "cause"
    censored: str | int = 0
    entry: str | None = None

    def _intervals(self, frame):
        cause = _column(frame, self.cause)
        if cause.isna().any():
            raise ValueError(f"Missing cause in {self.cause!r}. Supply an explicit censoring code")
        origin = np.full(len(frame), "event_free", dtype=object)
        return _spells(
            frame,
            self.entry,
            self.time,
            origin,
            cause.to_numpy(dtype=object),
            cause.ne(self.censored).to_numpy(dtype=bool),
        )


@dataclass(frozen=True)
class Spells:
    """One row per uninterrupted spell. A censored destination may be missing."""

    start: str = "start"
    stop: str = "stop"
    origin: str = "from"
    destination: str = "to"
    event: str = "event"
    subject: str | None = None

    def _intervals(self, frame):
        rows = _spells(
            frame,
            self.start,
            self.stop,
            _column(frame, self.origin).to_numpy(object),
            _column(frame, self.destination).to_numpy(object),
            _event(frame, self.event),
        )
        if self.subject is not None:
            subjects = _column(frame, self.subject)
            if subjects.isna().any():
                raise ValueError("A spell has a missing subject ID")
            ordered = pd.DataFrame(
                {"id": subjects.to_numpy(), "start": rows.start, "stop": rows.stop}
            ).sort_values("start", kind="stable")
            previous = ordered.groupby("id", sort=False)["stop"].shift()
            if (ordered["start"] < previous).any():
                raise ValueError("Overlapping spells for a subject. Supply one row per spell")
        return rows


@dataclass(frozen=True)
class Visits:
    """Panel states at visits. Each consecutive pair uses its entry visit's features."""

    subject: str = "id"
    time: str = "time"
    state: str = "state"

    def _intervals(self, frame):
        subjects = _column(frame, self.subject)
        states = _column(frame, self.state)
        if subjects.isna().any() or states.isna().any():
            raise ValueError("Visits require a subject ID and observed state on every row")
        times = _times(frame, self.time)
        visits = pd.DataFrame(
            {"subject": subjects.to_numpy(), "time": times, "position": np.arange(len(frame))}
        )
        if visits.duplicated(["subject", "time"]).any():
            raise ValueError("A subject has multiple visits at the same time")
        ordered = visits.sort_values("time", kind="stable")
        previous = ordered.groupby("subject", sort=False)["position"].shift()
        paired = previous.notna()
        left = previous[paired].to_numpy(dtype=int)
        right = ordered.loc[paired, "position"].to_numpy()
        if not len(left):
            raise ValueError("Panel data require at least one subject with two visits")
        labels = states.to_numpy(dtype=object)
        return _Intervals(left, times[left], times[right], labels[left], labels[right], None)
