# Contextual bandits

A contextual bandit is the one-decision case of reinforcement learning: observe a context, choose an
action, receive a reward, and the episode is over. Recommendations, ad selection, pricing and treatment
assignment are usually this shape. There is no future to plan for, so the problem is entirely about
learning which action is best for which context while exploring as little as possible.

tensor-optix treats bandits as an RL algorithm family:

| `make_agent` name | Agent | Actions | Method |
|---|---|---|---|
| `LINUCB` | `LinUCBAgent` | discrete arms | Linear upper confidence bound (Li et al. 2010) |
| `LINTS` | `LinearTSAgent` | discrete arms | Linear Thompson sampling with a learned noise scale (Agrawal & Goyal 2013) |
| `NEURAL_LINEAR` | `TorchNeuralLinearAgent` | discrete arms or continuous actions | Neural reward model + Thompson sampling on its last layer (Riquelme et al. 2018) |

They implement `BaseAgent`, so the training loop, checkpoints, online tuning and discovery work with
them unchanged. The PPO / DQN / SAC agents also run on bandit environments and make useful baselines.

## Training online

A bandit environment is a Gymnasium environment whose episodes are a single step
(`terminated=True` after every action). `BatchPipeline` resets it after every decision.

```python
from tensor_optix import make_agent
from tensor_optix.optimizer import RLOptimizer
from tensor_optix.pipeline.batch_pipeline import BatchPipeline
from tensor_optix.bandits.envs import LinearContextualBandit

env = LinearContextualBandit(n_arms=5, dim=5)        # or your own one-step env
agent = make_agent("LINUCB", env)
opt = RLOptimizer(agent=agent, pipeline=BatchPipeline(env, agent, window_size=64), max_episodes=200)
opt.run()

agent.act(context)          # exploring action (what the deployed bandit plays)
agent.act_greedy(context)   # best action under the current estimates
```

- **`act` vs `act_greedy`.** A deployed bandit keeps exploring: LinUCB adds a confidence bonus,
  Thompson sampling draws from its posterior. `act_greedy` exploits only.
- **Each window is a batch of decisions.** The agents update after each window of decisions; use a small
  `window_size` (tens of decisions) so they learn quickly.
- **Hyperparameters** (tuned online by SPSA when an optimizer is attached): LinUCB `alpha` (exploration)
  and `lambda` (ridge prior); LinTS `v` (posterior spread; 1 is the exact posterior) and `lambda`;
  NeuralLinear `v`, `lambda`, `learning_rate`.
- **Exploration scale.** LinTS and NeuralLinear learn the noise level from the rewards (a
  Normal–inverse-gamma posterior), so their exploration adapts to the reward scale. LinUCB's `alpha` is
  in reward units; tune it or let SPSA do so.
- **Continuous actions (NeuralLinear).** The action is the maximiser of the sampled reward over
  `n_candidates` actions drawn uniformly in the bounds, refined by `cem_iters` rounds of the
  cross-entropy method. The bounds must be finite.
- **Agents learn from every step as an independent decision.** On an environment with longer episodes
  they ignore future rewards; a one-time warning says so.

## Learning from logged data

Most bandits are first built from a log of decisions some existing policy made. `LoggedBanditData` holds
it:

```python
from tensor_optix.bandits import LoggedBanditData

logs = LoggedBanditData(
    contexts=X,             # [n, d]
    actions=A,              # [n] arm indices, or [n, k] continuous actions
    rewards=R,              # [n]
    propensities=P,         # [n] probability (discrete) / density (continuous) the logging policy gave A
    n_actions=5,            # discrete: number of arms
)
train, test = logs.split(0.5, seed=0)
agent = make_agent("LINTS", env).fit_logged(train)
```

`fit_logged` adds the logged decisions to what the agent knows. The agents learn a reward model, which
does not need propensities. Evaluating a policy on logged data does.

## Evaluating a policy offline (off-policy evaluation)

Before deploying a new policy, estimate how it would have done on decisions the old policy made:

```python
from tensor_optix.bandits import estimate

r = estimate(agent, test, method="dr")      # the agent's greedy policy, on held-out logs
print(r)            # DR: 0.4123  [0.3981, 0.4270]  n=5000  ESS=1820  max w=6.2
print(r.notes)      # every assumption the number rests on
```

| Method | Needs | Character |
|---|---|---|
| `ips` | propensities | Unbiased; high variance when the policies differ |
| `snips` | propensities | Self-normalised IPS: slightly biased, much more stable |
| `dm` | a reward model | Low variance; biased if the reward model is wrong, and nothing in the data reveals it |
| `dr` (default) | both | Unbiased if either the propensities or the reward model is right; usually the best choice |

- **Use held-out logs.** Evaluate on logs the policy was not trained on (`logs.split`). A policy scored
  on its own training data looks better than it is.
- **Propensities.** They must be the logging policy's probabilities at decision time. Without them, IPS,
  SNIPS and DR refuse; DM still runs and says it is model-based. `estimate_propensities(logs)` fits a
  logging-policy model when the logs lack them; every result computed from it is flagged.
- **Diagnostics.** `ess` (effective sample size, (Σw)²/Σw²) and `max_weight` show how much the target
  policy overlaps the logging policy. When the target takes actions the logger rarely took, few logged
  decisions carry the estimate and a note says so.
- **Clipping.** `clip=` caps importance weights, reducing variance at the cost of bias toward the logging
  policy's value. The number of clipped weights is reported.
- **Stochastic policies.** `greedy=False` evaluates the agent's exploring policy: Thompson sampling's arm
  probabilities are estimated from posterior draws (`n_policy_samples`).
- **Default reward model.** For DM and DR it is cross-fitted ridge regression: per arm on `[x, 1]`
  (discrete) or on degree-2 features of `[x, a]` (continuous). Each half of the data is predicted by a
  model fitted on the other half. Pass `reward_model=` (a callable or an agent with `predict_rewards`)
  to use your own.
- **Continuous actions.** A target action never equals a logged one exactly, so weights use a Gaussian
  kernel of bandwidth h around the target action (Kallus & Zhou 2018). The estimate then describes the
  policy smoothed by the kernel: bias grows with h, variance as h shrinks. The default bandwidth is a
  Silverman-type rule per action dimension; pass `bandwidth=` to set it. The bandwidth used is reported.

## Discovery on a bandit environment

`discover(env)` recognises a contextual bandit (every random-policy episode is one decision) and:

- reports it as a finding;
- compares LinUCB, LinTS and NeuralLinear with PPO and DQN (discrete arms), or NeuralLinear with SAC,
  TD3 and PPO (continuous actions), on the same seeds and decisions;
- evaluates each trial on at least 1000 fresh decisions, because each episode is a single decision;
- prefers the simpler method when they cannot be separated (linear bandits first);
- skips the variants that need multi-step episodes (RND, recurrent policies, expression discovery).

## Synthetic environments

`tensor_optix.bandits.envs` provides problems with a known optimal policy, for testing and for checking
an approach before using real logs. Each step's `info` holds the action's expected reward, the optimal
reward and the regret.

- `LinearContextualBandit(n_arms, dim, noise)` — reward linear in the context.
- `NonlinearContextualBandit(n_arms, dim, noise, width)` — each arm rewards contexts near its own centre;
  no linear model can represent it.
- `ContinuousContextualBandit(action_dim, dim, noise)` — reward −‖a − tanh(Wx)‖².

See the [bandits reference](../reference/bandits.md) for the full API.
