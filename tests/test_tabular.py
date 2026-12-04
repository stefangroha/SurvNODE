import math

import numpy as np
import pandas as pd
import pytest
import torch

from SurvNODE.tabular import CompetingRisks, MultiStateEstimator, Spells, Survival, Visits


def _estimator(**kwargs):
    return MultiStateEstimator(hidden_sizes=(4,), memory_size=2, **kwargs)


def _constant_rates(estimator, rates):
    linear = estimator.model_.odeblock.odefunc.net[-1]
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.zero_()
        linear.bias[: len(rates)] = linear.bias.new_tensor(rates).expm1().log()


def test_survival_matches_spells_with_custom_columns_and_training_encodings():
    df = pd.DataFrame(
        {
            "entry": [0.0, 2.0, 4.0],
            "days": [10.0, 4.0, 7.0],
            "died": [1, 0, 1],
            "age": pd.array([50, None, 70], dtype="Int64"),
            "arm": pd.Categorical(["a", "b", None]),
        },
        index=pd.Index([9, 3, 9], name="person"),
    )
    features = ["arm", "age"]
    survival = _estimator(features=features).fit(
        df, Survival("days", "died", "entry"), epochs=2, batch_size=2
    )
    spells = df.assign(origin="alive", destination=["dead", None, "dead"])
    exact = _estimator(features=features, transitions=[("alive", "dead")]).fit(
        spells, Spells("entry", "days", "origin", "destination", "died"), epochs=2, batch_size=2
    )
    assert survival.time_scale_ == 10
    assert survival.mean_nll(df) == pytest.approx(exact.mean_nll(spells))
    times = [4, 0, 4]
    actual = survival.predict_proba(df[["age", "arm"]], times)
    expected = exact.predict_proba(df, times, initial_state="alive")
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.index.tolist() == [(t, i) for t in times for i in df.index]
    assert actual.columns.tolist() == ["alive", "dead"]
    assert actual.index.names == ["time", "person"]
    np.testing.assert_allclose(actual.sum(axis=1), 1)
    with pytest.raises(ValueError, match="Unseen category.*arm"):
        survival.predict_proba(pd.DataFrame({"arm": ["c"], "age": [42]}), [1])


def test_likelihood_and_prediction_are_in_original_units():
    data = pd.DataFrame({"time": [4.0, 10.0], "event": [True, False]})
    estimator = _estimator().fit(data, epochs=1)
    _constant_rates(estimator, [0.8])
    raw_rate = 0.8 / 10
    expected = (raw_rate * (4 + 10) - math.log(raw_rate)) / 2
    assert estimator.mean_nll(data) == pytest.approx(expected)
    predictions = estimator.predict_proba(pd.DataFrame(index=["new"]), [0, 5, 10])
    np.testing.assert_allclose(predictions["alive"], np.exp(-raw_rate * np.array([0, 5, 10])))


def test_competing_risks_retains_cause_labels_and_censored_subjects():
    data = pd.DataFrame({"days": [8.0, 10.0, 4.0], "code": [2, 0, 1]})
    estimator = _estimator().fit(data, CompetingRisks("days", "code"), epochs=1)
    assert estimator.states_.tolist() == ["event_free", 2, 1]
    _constant_rates(estimator, [0.7, 0.3])
    curve = estimator.predict_proba(data.iloc[:1], [10]).iloc[0].to_numpy()
    np.testing.assert_allclose(curve, [np.exp(-1), 0.7 * (1 - np.exp(-1)), 0.3 * (1 - np.exp(-1))])
    assert estimator.mean_nll(data) == pytest.approx((2.2 - math.log(0.07) - math.log(0.03)) / 3)


def test_visits_pair_within_subject_and_use_entry_features():
    visits = pd.DataFrame(
        {
            "id": ["B", "A", "A", "A", "C", "B"],
            "time": [8, 2, 10, 5, 4, 0],
            "state": ["dead", "well", "dead", "ill", "well", "well"],
            "clinic": ["final", "one", "final", "two", "singleton", "one"],
        },
        index=[3] * 6,
    )
    estimator = _estimator(features="clinic", transitions=[("well", "ill"), ("ill", "dead")])
    estimator.fit(visits, Visits(), epochs=1)
    _constant_rates(estimator, [0.5, 0.8])
    q = torch.tensor([[-0.5, 0.5, 0], [0, -0.8, 0.8], [0, 0, 0]], dtype=torch.double)
    # B traverses two edges between visits. A contributes two intervals.
    expected = (
        -sum(
            torch.matrix_exp(q * dt / 10)[i, j].log()
            for dt, i, j in [(8, 0, 2), (3, 0, 1), (5, 1, 2)]
        )
        / 3
    )
    assert estimator.mean_nll(visits) == pytest.approx(expected.item())
    with pytest.raises(ValueError, match="initial_state"):
        estimator.predict_proba(visits.iloc[[1]], [1])
    with pytest.raises(ValueError, match="Unseen category"):
        estimator.predict_proba(visits.iloc[[0]], [1], initial_state="well")


def test_failed_refit_preserves_previous_model():
    data = pd.DataFrame({"time": [1.0, 3.0], "event": [1, 0]})
    estimator = _estimator().fit(data, epochs=1)
    before = estimator.predict_proba(data, [2])
    with pytest.raises(ValueError, match="0/1"):
        estimator.fit(data.assign(event=["yes", "no"]), epochs=1)
    pd.testing.assert_frame_equal(before, estimator.predict_proba(data, [2]))


def test_long_format_diagnostics():
    estimator = _estimator(transitions=[("well", "ill"), ("ill", "dead")])
    spells = pd.DataFrame(
        {
            "start": [0, 0],
            "stop": [3, 3],
            "from": ["well"] * 2,
            "to": ["ill", "dead"],
            "event": [1, 0],
            "id": [24, 24],
        }
    )
    with pytest.raises(ValueError, match="Overlapping spells"):
        estimator.fit(spells, Spells(subject="id"), epochs=1)
    with pytest.raises(ValueError, match="Impossible transition"):
        estimator.fit(spells.assign(event=1), Spells(), epochs=1)
    with pytest.raises(ValueError, match="multiple visits"):
        estimator.fit(
            pd.DataFrame({"id": [1, 1], "time": [2, 2], "state": ["well", "ill"]}), Visits()
        )


def test_all_censored_competing_risks_can_declare_unseen_causes():
    data = pd.DataFrame({"time": [2, 3], "cause": [0, 0]})
    with pytest.raises(ValueError, match="at least one transition"):
        _estimator().fit(data, CompetingRisks())
    estimator = _estimator(transitions=[("event_free", "stroke"), ("event_free", "death")])
    estimator.fit(data, CompetingRisks(), epochs=1)
    assert np.isfinite(estimator.mean_nll(data))
