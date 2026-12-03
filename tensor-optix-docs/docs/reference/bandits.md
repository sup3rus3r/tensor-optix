# Contextual bandits

Guide: [Contextual bandits](../guides/contextual-bandits.md).

## Agents

All three implement `BaseAgent` (`is_on_policy` is `False`: their statistics come from every past
decision, so the loop does not roll them back on a collapse) and add:

```python
act_greedy(context)                                  # exploitation-only action
fit_logged(data: LoggedBanditData) -> self           # add logged decisions
predict_rewards(X) -> [n, K]                         # discrete; continuous: predict_rewards(X, A) -> [n]
action_probs(X, greedy=True, ...) -> [n, K]          # discrete arms
policy_sample(X, n_samples=1, greedy=True) -> [n, m, k]   # continuous actions (NeuralLinear)
decisions: int                                       # decisions learned from
```

### LinUCBAgent (`tensor_optix.algorithms.linucb`)

```python
LinUCBAgent(context_dim, n_arms, alpha=1.0, lam=1.0, fit_intercept=True, seed=None)
```

Per arm, ridge regression of reward on `z = [x, 1]`: `A_k = λI + Σ zzᵀ`, `θ_k = A_k⁻¹ b_k`.
`act`: `argmax_k θ_k·z + α √(zᵀ A_k⁻¹ z)`; `act_greedy`: `argmax_k θ_k·z`. Posteriors are recomputed
exactly (Cholesky) after each window. Hyperparameters `alpha`, `lambda`. `export_onnx(path)` exports
`context -> [K]` expected rewards. Numpy only.

### LinearTSAgent (`tensor_optix.algorithms.linear_ts`)

```python
LinearTSAgent(context_dim, n_arms, v=1.0, lam=1.0, a0=1.0, b0=1.0, fit_intercept=True, seed=None)
```

Per arm, Normal–inverse-gamma posterior: `σ² ~ IG(a0 + n/2, b0 + (Σr² − θᵀAθ)/2)`,
`θ ~ N(θ̂, v² σ² A⁻¹)`. `act` draws one `θ` per arm; `act_greedy` uses the mean.
`action_probs(X, greedy=False, n_samples=1000, seed=0)` estimates the Thompson policy's arm
probabilities from posterior draws. Hyperparameters `v`, `lambda`. Numpy only.

### TorchNeuralLinearAgent (`tensor_optix.algorithms.torch_neural_linear`)

```python
TorchNeuralLinearAgent(context_dim, n_arms=None, action_low=None, action_high=None,
                       hidden_sizes=(64, 64), v=1.0, lam=1.0, a0=1.0, b0=1.0, learning_rate=1e-3,
                       refit_every=64, train_steps=100, batch_size=64, replay_capacity=50_000,
                       n_candidates=256, cem_iters=2, device="cpu", seed=None)
```

Give `n_arms` (discrete) or finite `action_low` / `action_high` (continuous). A ReLU MLP is trained on
the replay of all decisions every `refit_every` decisions; its last hidden layer `φ` feeds a
Normal–inverse-gamma linear posterior (one per arm, or one over `φ(x, a)` for continuous actions), rebuilt
exactly after each refit. Continuous actions are chosen by candidate search plus CEM; `act_greedy` uses a
fixed candidate seed, so it is deterministic. `greedy_actions(X)` vectorises it. Full state
(`save_full_state`) includes the replay, optimizer and RNGs. `export_onnx` is available for discrete
arms. Hyperparameters `v`, `lambda`, `learning_rate`.

`make_agent("LINUCB" | "LINTS" | "NEURAL_LINEAR", env, hyperparams=..., hidden_sizes=..., device=...)`
builds them from a flat `Box` context space; unknown hyperparameter names are rejected. Agents created
without `seed` draw one from numpy's global RNG, so `np.random.seed` makes runs reproducible.

## LoggedBanditData (`tensor_optix.bandits`)

```python
LoggedBanditData(contexts, actions, rewards, propensities=None, n_actions=None,
                 action_low=None, action_high=None, propensities_estimated=False, discrete=None)
```

Validated on construction: matching lengths, finite values, integer arms in `[0, n_actions)`,
propensities `> 0` (and `<= 1` for discrete arms). Integer actions are discrete; `n_actions` is inferred
from the largest arm when not given (noted). Methods: `split(fraction, seed)`, `subset(idx)`,
`from_episode_data(episode_data, propensities=..., n_actions=...)`; properties `n`, `context_dim`,
`action_dim`.

## estimate (`tensor_optix.bandits`)

```python
estimate(policy, data, method="dr", *, reward_model=None, greedy=True, n_policy_samples=200,
         clip=None, bandwidth=None, ridge=1.0, n_boot=1000, alpha=0.05, seed=0) -> OPEResult
```

- `policy`: a bandit agent, or a callable `X -> [n, K]` probabilities / `[n]` arms (discrete) or
  `X -> [n, k]` actions (continuous).
- `method`: `ips`, `snips`, `dm`, `dr`. Weighted methods require propensities.
- `reward_model` (DM / DR): discrete `X -> [n, K]` or an object with `predict_rewards(X)`; continuous
  `(X, A) -> [n]` or `predict_rewards(X, A)`. Default: cross-fitted ridge.
- `clip`: importance-weight cap (reported). `bandwidth`: continuous kernel bandwidth (scalar or per
  dimension; default `1.06 · sd_j · n^(-1/(k+4))`).

`OPEResult`: `value`, `ci_low`, `ci_high` (bootstrap percentile, `n_boot` resamples), `std_error`,
`method`, `n`, `ess`, `max_weight`, `clipped`, `bandwidth`, `propensities_estimated`, `notes`.

## estimate_propensities

```python
estimate_propensities(data, l2=1e-3, seed=0) -> LoggedBanditData
```

A copy with cross-fitted logging-policy propensities (`propensities_estimated=True`): L2-regularised
multinomial logistic regression on `[x, 1]` for discrete arms (Newton's method), a linear-Gaussian model
for continuous actions.

## Environments (`tensor_optix.bandits.envs`)

`LinearContextualBandit(n_arms=5, dim=5, noise=0.1, problem_seed=0)`,
`NonlinearContextualBandit(n_arms=4, dim=2, noise=0.05, width=0.75, problem_seed=0)`,
`ContinuousContextualBandit(action_dim=2, dim=3, noise=0.05, problem_seed=0)`. One decision per episode;
contexts `x ~ N(0, I)`; `problem_seed` fixes the problem, `reset(seed=...)` the draws. Methods
`expected_reward(x, a)`, `optimal_action(x)`, `optimal_reward(x)`; `info` has `expected_reward`,
`optimal_reward`, `regret`.
