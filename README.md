# SurvNODE

SurvNODE is a PyTorch package for continuous-time, finite-state survival models. Specify the allowed transitions as a directed graph and learn their intensities from covariates. The model integrates the Kolmogorov equations to predict transition probabilities, instantaneous rates and cumulative hazards. Graphs can include competing risks, intermediate states, recurrent transitions and absorbing states.

## Installation

Install from a checkout with Python 3.10 or later.

```sh
python -m pip install .
```

The distribution is named `survnode`. The Python import is case-sensitive and uses `SurvNODE`. To develop locally, run `python -m pip install -e ".[dev]"`. The original notebooks use the `notebooks` extra and refer to datasets and pretrained checkpoints outside this repository.

## Start with a DataFrame

Install the table interface with `python -m pip install ".[tabular]"`. Choose the observation format that describes what each row records, name your covariate columns, and fit. The estimator supplies the state graph for ordinary survival and competing risks. For general multistate data, supply the allowed transitions as pairs of state labels.

```python
import pandas as pd
from SurvNODE.tabular import MultiStateEstimator, Survival

patients = pd.DataFrame(
    {
        "days": [30, 65, 110, 150, 210, 300],
        "died": [1, 0, 1, 1, 0, 0],
        "age": [54, 68, 61, 43, 52, 48],
        "treatment": ["A", "B", "A", "A", "B", "B"],
    }
)
fit = MultiStateEstimator(features=["age", "treatment"]).fit(
    patients, Survival(time="days", event="died"), epochs=5
)
new_patients = pd.DataFrame({"age": [50], "treatment": ["B"]}, index=["patient-7"])
probabilities = fit.predict_proba(new_patients, times=[30, 90])
survival_at_90_days = probabilities.loc[(90, "patient-7"), "alive"]
```

| What a row records | Column mapping from `SurvNODE.tabular` | How it is used |
| --- | --- | --- |
| Follow-up time and a binary event | `Survival(time="days", event="died")` | One spell from alive, ending in death or right censoring. Optional `entry` names a delayed-entry column. |
| Follow-up time and a cause code | `CompetingRisks(time="days", cause="cause", censored=0)` | Each cause is an absorbing state reached from `"event_free"`. Optional `entry` uses the same clock as exit. |
| A known start and end of an uninterrupted spell | `Spells(start="Tstart", stop="Tstop", origin="From", destination="To", event="status", subject="id")` | One row per spell. A censored row may omit its destination value. Providing a subject column enables overlap checks. |
| A state recorded at one visit | `Visits(subject="patient", time="day", state="state")` | Sort visits within each person and fit the panel likelihood for consecutive pairs. Intermediate jumps may be unobserved. |

With columns named `time` and `event`, `fit(table)` uses `Survival()` directly. Event indicators accept booleans or 0/1, with 1 marking an observed event. For cause-coded data, declare transitions explicitly if a possible cause is absent from the training set.

For example, the same interface fits observations at irregular visits.

```python
from SurvNODE.tabular import Visits

visits = pd.DataFrame(
    {
        "patient": ["P1", "P1", "P1", "P2", "P2"],
        "day": [0, 30, 90, 0, 60],
        "state": ["well", "ill", "dead", "well", "well"],
    }
)
graph_edges = [("well", "ill"), ("ill", "well"), ("ill", "dead")]
panel_fit = MultiStateEstimator(transitions=graph_edges).fit(
    visits, Visits(subject="patient", time="day", state="state"), epochs=5
)
population = pd.DataFrame(index=["population"])
state_probabilities = panel_fit.predict_proba(population, [30, 60], initial_state="well")
```

`predict_proba` returns one column per state and rows indexed by prediction time and the original DataFrame index. The specified initial state is the state at time zero. Use `mean_nll(held_out_table)` to evaluate held-out observations with the fitted mapping and original time units. Split repeated observations by subject before fitting and evaluation.

Numeric features use training medians for missing values and training means and standard deviations for scaling. Strings, booleans and pandas categoricals are one-hot encoded with a missing-value column. Unseen prediction categories raise an error naming the feature. Mark integer category codes with `astype("category")`. Training times are scaled by the maximum training exit time. Supply elapsed numeric times in the same unit throughout.

Visits contribute the features measured at the earlier visit. The solver conditions each interval on that feature vector. Subjects with a single visit contribute no interval. For candidate-transition-expanded data, collapse each risk set to one row per actual spell before using `Spells`. The table estimator fits the deterministic model and exposes it as `model_` for direct PyTorch use.

## Fit an illness-death model with tensors

State 0 represents health, state 1 illness and state 2 death. Each training row is one uninterrupted spell in an origin state. A subject who changes state contributes another row for the next observed spell. Times use a common clock, so a row may begin after zero.

```python
import torch
from SurvNODE import MultiStateModel

graph = [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
model = MultiStateModel.from_graph(graph, n_features=2, memory_size=8)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

x = torch.tensor([[0.2, 1.0], [0.2, 1.0], [-0.5, 0.0]])
start = torch.tensor([0.0, 0.4, 0.0])
stop = torch.tensor([0.4, 0.9, 0.7])
origin = torch.tensor([0, 1, 0])
destination = torch.tensor([1, 2, 0])
event = torch.tensor([True, True, False])

optimizer.zero_grad()
loss = model.negative_log_likelihood(x, start, stop, origin, destination, event)
loss.backward()
optimizer.step()

model.eval()
times = torch.tensor([0.0, 0.5, 1.0])
curves = model.predict_trajectory(x[:1], times)
illness_probability = curves.probabilities[:, 0, 0, 1]
illness_rate = curves.generator[:, 0, 0, 1]
cumulative_illness_hazard = curves.cumulative_hazards[:, 0, 0, 1]
```

Pass one row of features per spell and use zero-based states with the likelihood methods. In the graph, 1 allows an off-diagonal transition. Zero or NaN marks an absent edge. An empty row is an absorbing state. The same constructor accepts any square graph with at least one edge. Set `direct_covariates=True` to feed the original features to the rate network alongside the encoded memory. Move the model and features together with `.to(device)` or `.double()`.

## Choose the likelihood from the observations

| What was observed | Method | Per-row contribution |
| --- | --- | --- |
| Every jump time, or a spell ending in independent right censoring | `negative_log_likelihood(x, start, stop, origin, destination, event)` | Integrated total exit rate from the origin, minus the log destination-specific rate at an observed jump |
| States at two visits, with unknown intermediate jumps | `panel_nll(x, start, stop, origin, destination)` | Negative log probability of the destination conditional on the origin |

Both methods return the mean over rows. Count each spell once, including when several outgoing edges are possible. For a censored spell, supply any valid destination index, conventionally the origin. Panel endpoints may be connected through multiple jumps. An impossible endpoint has zero model probability and infinite negative log likelihood.

For delayed entry, the exact-spell objective evolves the model up to entry and then integrates the total exit rate over the observed spell, starting the exposure integral at zero. This preserves short spells even when cumulative exposure before entry is large. Batches that start entirely at zero use a single solve for the usual fixed observation times.

On recurrent graphs, remaining in state `i` throughout a spell and occupying `i` at the next visit are different observations. The exact-spell objective integrates the outgoing intensities. The panel objective includes paths that leave and return. Use `transition_probabilities(x, start, stop)` for the differentiable batch of conditional matrices underlying the panel objective.

Calling either package model as `model(x, start, stop)` also returns these conditional matrices. With a variational model, each row uses a draw from the conditional prior.

## Predictions and variational models

`predict_trajectory(x, times)` returns probabilities, generators and cumulative hazards from one solve. Each tensor has shape `(time, batch, states, states)` and follows the requested time order, including repeated times. For variational models the three quantities share the same latent draw per row. Use `predict`, `predict_hazard` or `cumulative_hazards` when you need only one quantity.

Each probability row sums to one up to solver error. Generator rows sum to zero. Cumulative hazards contain off-diagonal integrals and a zero diagonal. For an initial distribution over states, left-multiply the transition matrix by that distribution.

```python
from SurvNODE import VariationalMultiStateModel

variational = VariationalMultiStateModel.from_graph(graph, n_features=2)
objective = variational.negative_elbo(x, start, stop, origin, destination, event)
objective.backward()

variational.eval()
draws = torch.stack([variational.predict(x[:1], times) for _ in range(32)])
mean_probability = draws.mean(dim=0)
```

The variational training objective samples initial memory from a posterior conditioned on the features, stop time and event indicator. Its KL term compares this posterior with a feature-conditioned Gaussian prior. Each row has its own latent draw. Prediction samples the prior once per row and uses that draw for the entire curve. The deterministic model uses a single encoded memory per row. Call `eval()` for prediction when using encoder dropout.

Both factories expose `hidden_sizes`, `dropout`, `rtol` and `atol`. The default Dormand–Prince solver uses the original tolerances of `1e-8`. Scale times to sensible units for the problem. The architecture evolves an inverse transition matrix as part of its neural state, which can grow rapidly over long horizons. Check sensitivity to time scaling, precision and tolerances when fitting a new dataset. Probability predictions use dense matrices with quadratic storage in the number of states.

## Reusing research models

The original constructors and loss functions are available from `SurvNODE.SurvNODE`, `SurvNODE.SurvNODE_x` and `SurvNODE.SurvNODE_variational`. These forward and loss calls keep the one-based states, candidate-edge filtering in the loss, diagonal transition probability and variant-specific regularizer used by the notebooks. The historical `predict_cumhazard` includes zero in its sorted output grid. Use `cumulative_hazards` to align results to the supplied times.

Reconstruct the original graph and network widths before calling `load_state_dict`. Old weight files omit the graph. New weight files also record the allowed edge indices. Corrected hazard predictions use the same conditioning as the solver. Encoder dropout is sampled once per solve, and the variational forward pass no longer consumes an unused prior sample. Seeded training runs can therefore differ from the research code.

## Verification

Install the development dependencies, then run the package tests and build the source distribution and wheel.

```sh
python -m pip install -e ".[dev]"
python -m pytest
python -m build
```

## Reference

Stefan Groha, Sebastian M. Schmon and Alexander Gusev. *A General Framework for Survival Analysis and Multi-State Modelling.* [arXiv:2006.04893](https://arxiv.org/abs/2006.04893)
