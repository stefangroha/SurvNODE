"""Fit finite-state models from pandas tables and predict labelled state probabilities."""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .models import MultiStateModel
from .observations import CompetingRisks, Spells, Survival, Visits, _column

__all__ = ["CompetingRisks", "MultiStateEstimator", "Spells", "Survival", "Visits"]


def _check_frame(frame):
    if not isinstance(frame, pd.DataFrame) or len(frame) == 0:
        raise ValueError("Supply a nonempty pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("DataFrame column names must be unique")


def _numeric(series):
    if pd.api.types.is_complex_dtype(series):
        raise ValueError(f"Feature {series.name!r} must contain real-valued numbers")
    try:
        values = series.to_numpy(dtype=np.float64, na_value=np.nan)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Expected numeric values in feature {series.name!r}") from error
    if np.isinf(values).any():
        raise ValueError(f"Infinite value in feature {series.name!r}")
    return values


@dataclass(frozen=True)
class _Numeric:
    median: float
    mean: float
    scale: float

    def transform(self, series):
        x = _numeric(series)
        return ((np.where(np.isnan(x), self.median, x) - self.mean) / self.scale)[:, None]


@dataclass(frozen=True)
class _Categorical:
    levels: pd.Index

    def transform(self, series):
        codes = pd.Categorical(series, categories=self.levels).codes
        unseen = (codes < 0) & series.notna().to_numpy()
        if unseen.any():
            raise ValueError(
                f"Unseen category {series.iloc[np.flatnonzero(unseen)[0]]!r} "
                f"in feature {series.name!r}"
            )
        values = np.zeros((len(series), len(self.levels) + 1))
        values[np.arange(len(series)), codes] = 1  # -1 is the final, missing-value column.
        return values


def _fit_features(frame, names):
    transforms = {}
    for name in names:
        series = _column(frame, name)
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            x = _numeric(series)
            if np.isnan(x).all():
                raise ValueError(f"No observed numeric values in feature {name!r}")
            median = np.nanmedian(x)
            x = np.where(np.isnan(x), median, x)
            transforms[name] = _Numeric(median, x.mean(), x.std() or 1.0)
        elif pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_timedelta64_dtype(
            series
        ):
            raise ValueError(f"Convert feature {name!r} to elapsed time or a category")
        else:
            transforms[name] = _Categorical(pd.Index(series.dropna().unique()))
    return transforms


def _features(frame, transforms):
    if not transforms:
        return np.ones((len(frame), 1))
    return np.concatenate(
        [transform.transform(_column(frame, name)) for name, transform in transforms.items()],
        axis=1,
    )


def _graph(transitions, observations, intervals):
    if transitions is None:
        if isinstance(observations, Survival):
            transitions = [("alive", "dead")]
        elif isinstance(observations, CompetingRisks):
            causes = pd.unique(intervals.destination[intervals.event])
            transitions = [("event_free", cause) for cause in causes]
        else:
            raise ValueError("Specify transitions for a multistate spell or visit table")
    edges = list(transitions)
    if not edges:
        raise ValueError("Specify at least one transition, including when every row is censored")
    if any(isinstance(edge, str) or len(edge) != 2 for edge in edges):
        raise ValueError("Each transition must be a (source, destination) pair")
    labels = pd.Index(list(dict.fromkeys(state for edge in edges for state in edge)), name="state")
    if labels.hasnans:
        raise ValueError("State labels must be present")
    graph = np.zeros((len(labels), len(labels)), dtype=bool)
    for source, dest in edges:
        if source == dest:
            raise ValueError(f"Self-transition {source!r} is not a jump")
        graph[labels.get_loc(source), labels.get_loc(dest)] = True
    if isinstance(observations, (Survival, CompetingRisks)):
        initial = "alive" if isinstance(observations, Survival) else "event_free"
        if any(source != initial for source, _ in edges):
            raise ValueError(
                f"All transitions for this observation format must start in {initial!r}"
            )
        if isinstance(observations, Survival) and set(labels) != {"alive", "dead"}:
            raise ValueError("Survival uses the states 'alive' and 'dead'")
    return labels, graph


def _state_codes(labels, values):
    codes = labels.get_indexer(values)
    if (codes < 0).any():
        raise ValueError(f"Unknown state {values[np.flatnonzero(codes < 0)[0]]!r} in the data")
    return codes


def _batch(frame, intervals, labels, graph, transforms, scale, device):
    origin = _state_codes(labels, intervals.origin)
    destination = _state_codes(labels, intervals.destination)
    if intervals.event is None:
        reachable = graph | np.eye(len(labels), dtype=bool)
        for k in range(len(labels)):
            reachable |= reachable[:, k, None] & reachable[k, None, :]
        valid = reachable[origin, destination]
    else:
        valid = ~intervals.event | graph[origin, destination]
    if not valid.all():
        i = np.flatnonzero(~valid)[0]
        raise ValueError(
            f"Impossible transition {labels[origin[i]]!r} -> {labels[destination[i]]!r} "
            f"at input row {frame.index[intervals.rows[i]]!r}"
        )
    arrays = [
        _features(frame.iloc[intervals.rows], transforms),
        intervals.start / scale,
        intervals.stop / scale,
        origin,
        destination,
    ]
    if intervals.event is not None:
        arrays.append(intervals.event)
    return tuple(torch.as_tensor(array, device=device) for array in arrays)


class MultiStateEstimator:
    """DataFrame interface to deterministic SurvNODE.

    Supply feature column names and, for general multistate data, allowed
    (source, destination) pairs. Numeric and categorical encodings, the state
    order and the time scale are fitted on the training table.
    """

    def __init__(
        self, *, features=(), transitions=None, hidden_sizes=(32, 32), memory_size=8, device="cpu"
    ):
        self.features = (features,) if isinstance(features, str) else tuple(features)
        if len(set(self.features)) != len(self.features):
            raise ValueError("Feature column names must be unique")
        self.transitions = None if transitions is None else tuple(transitions)
        self.hidden_sizes = tuple(hidden_sizes)
        self.memory_size = memory_size
        self.device = torch.device(device)

    def fit(self, frame, observations=None, *, epochs=30, batch_size=128, lr=1e-3, seed=0):
        """Fit from scratch with minibatch Adam. The default table has time and event columns."""
        _check_frame(frame)
        if observations is None:
            observations = Survival()
        if not isinstance(observations, (Survival, CompetingRisks, Spells, Visits)):
            raise TypeError("Use Survival, CompetingRisks, Spells or Visits as the column mapping")
        if not all(isinstance(n, int) and n > 0 for n in (epochs, batch_size)):
            raise ValueError("epochs and batch_size must be positive integers")
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be finite and positive")
        intervals = observations._intervals(frame)
        labels, graph = _graph(self.transitions, observations, intervals)
        scale = float(intervals.stop.max()) or 1.0
        transforms = _fit_features(frame.iloc[intervals.rows], self.features)
        batch = _batch(frame, intervals, labels, graph, transforms, scale, self.device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = MultiStateModel.from_graph(
                graph,
                batch[0].shape[1],
                hidden_sizes=self.hidden_sizes,
                memory_size=self.memory_size,
            ).to(device=self.device, dtype=torch.float64)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        objective = model.panel_nll if intervals.event is None else model.negative_log_likelihood
        rng = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            order = torch.randperm(len(intervals.rows), generator=rng).to(self.device)
            for idx in order.split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = objective(*(value[idx] for value in batch))
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        "Nonfinite training likelihood. Check intervals and learning rate"
                    )
                loss.backward()
                optimizer.step()
        # A failed refit leaves the previous model and its matching encodings available.
        self.model_ = model.eval()
        self.states_ = labels
        self.time_scale_ = scale
        self.observations_ = observations
        self.batch_size_ = batch_size
        self._transforms = transforms
        self._graph = graph
        return self

    def _require_fit(self):
        if not hasattr(self, "model_"):
            raise RuntimeError("Fit the estimator before using it")

    @torch.no_grad()
    def mean_nll(self, frame):
        """Evaluate the mean held-out negative log likelihood in the input time unit."""
        self._require_fit()
        _check_frame(frame)
        intervals = self.observations_._intervals(frame)
        batch = _batch(
            frame,
            intervals,
            self.states_,
            self._graph,
            self._transforms,
            self.time_scale_,
            self.device,
        )
        n = len(intervals.rows)
        objective = (
            self.model_.panel_nll
            if intervals.event is None
            else self.model_.negative_log_likelihood
        )
        total = 0.0
        for start in range(0, n, self.batch_size_):
            part = tuple(value[start : start + self.batch_size_] for value in batch)
            total += objective(*part).item() * len(part[0])
        correction = (
            0.0 if intervals.event is None else intervals.event.mean() * math.log(self.time_scale_)
        )
        return float(total / n + correction)

    @torch.no_grad()
    def predict_proba(self, frame, times, *, initial_state=None):
        """State probabilities from time zero. Rows are indexed by (time, input index)."""
        self._require_fit()
        _check_frame(frame)
        if initial_state is None:
            if isinstance(self.observations_, Survival):
                initial_state = "alive"
            elif isinstance(self.observations_, CompetingRisks):
                initial_state = "event_free"
            else:
                raise ValueError("Specify the initial_state for multistate prediction")
        origin = _state_codes(self.states_, [initial_state])[0]
        times = np.asarray(times, dtype=np.float64)
        if times.ndim != 1 or not len(times) or not (np.isfinite(times) & (times >= 0)).all():
            raise ValueError("Supply a vector of finite nonnegative prediction times")
        scaled = torch.as_tensor(times / self.time_scale_, device=self.device)
        curves = []
        for start in range(0, len(frame), self.batch_size_):
            x = _features(frame.iloc[start : start + self.batch_size_], self._transforms)
            matrices = self.model_.predict(torch.as_tensor(x, device=self.device), scaled)
            curves.append(matrices[:, :, origin].cpu().numpy().copy())
        values = np.concatenate(curves, axis=1)
        return pd.concat(
            [pd.DataFrame(p, index=frame.index, columns=self.states_) for p in values],
            keys=times,
            names=["time", *frame.index.names],
        )
