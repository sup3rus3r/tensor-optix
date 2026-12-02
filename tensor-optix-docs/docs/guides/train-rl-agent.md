# Train an RL agent

This guide covers the full `RLOptimizer` path - validation, checkpointing, and callbacks - beyond what [Quickstart](../getting-started/quickstart.md) shows with the simplified `Optimizer` wrapper.

## Pipelines

A pipeline steps an environment (or data source), collects `EpisodeData`, and yields it to the agent.

```python
from tensor_optix import BatchPipeline, LivePipeline, VectorBatchPipeline
import gymnasium as gym

# Gymnasium env: steps continuously, no reset between windows
pipeline = BatchPipeline(env=gym.make("CartPole-v1"), agent=agent, window_size=200)

# External data stream: background thread with bounded queue, configurable episode boundaries
pipeline = LivePipeline(
    data_source=MyFeed(),
    agent=agent,
    episode_boundary_fn=LivePipeline.every_n_seconds(300),
)

# N parallel envs via gymnasium.vector, sync or async subprocess
pipeline = VectorBatchPipeline(
    env_fns=[lambda: gym.make("CartPole-v1")] * 8,
    agent=agent,
    window_size=200,
)
```

`VectorBatchPipeline` works with every built-in agent except `TorchRecurrentPPOAgent` (which keeps a single hidden state): PPO agents compute GAE per env and the off-policy agents build replay transitions per env. For PettingZoo environments see [Multi-agent training](multi-agent.md).

`BatchPipeline` does **not** reset the environment per window - it steps continuously and resets automatically only on `terminated`/`truncated`. `window_size` is the unit of training, not an environment episode. See [Pipelines](../reference/pipelines.md) for the full reference, including the `gym.Env` method-name collision warning (don't name an env attribute `close`, `step`, `reset`, `render`, or `seed`).

A time limit (`truncated`) is not treated as the end of the task: the pipeline keeps the observation at the cutoff and the built-in agents bootstrap the future value from it, zeroing it only on `terminated` (exceptions are listed under [Algorithms](../reference/algorithms.md#notable-implementation-details)). Environments that end only by a time limit (Pendulum, MuJoCo locomotion, anything with `max_episode_steps`) therefore keep correct value targets near the limit instead of learning that value collapses there.

`optimal_window_size(env, algorithm)` computes the formula `Optimizer` uses internally: `clip(k * mean_episode_steps, 512, 8192)`, with `k=4.0` for on-policy (PPO) and `k=1.0` for off-policy (SAC/TD3/DQN).

```python
from tensor_optix import optimal_window_size
window = optimal_window_size(env, "PPO")  # e.g. 2000 for CartPole
```

## The full loop

```python
from tensor_optix import RLOptimizer

opt = RLOptimizer(
    agent=agent,
    pipeline=pipeline,

    # Separate validation pipeline. All checkpoint and rollback decisions use val score only.
    val_pipeline=val_pipeline,
    rollback_on_degradation=True,

    # Optional external scorer run at checkpoint evaluation (e.g. held-out backtest)
    checkpoint_score_fn=lambda a: evaluate(a, held_out_env),

    # Convergence parameters (patience in episodes; defaults 32 / 160)
    dormant_threshold=100,           # episodes without new ground -> DORMANT
    min_episodes_before_dormant=50,  # never DORMANT before this episode
)

opt.run()
opt.best_snapshot   # -> PolicySnapshot: best weights + EvalMetrics + HyperparamSet
```

Loop states: `ACTIVE → COOLING → DORMANT → watchdog shutdown or policy spawn`. Every non-improving eval counts toward `COOLING`/`DORMANT` (on-policy and off-policy alike), and the eval interval backs off while the score is flat - set `backoff_factor=1.0` to evaluate every window. `rollback_on_degradation=True` restores the best checkpoint when a degradation is confirmed over `min_consecutive_degradations` evals (on-policy agents only). On shutdown the loop restores best-known weights, not the final checkpoint. See [Concepts](../getting-started/concepts.md) for why, and [Loop controller reference](../reference/core/loop_controller.md) for the full constructor and degradation-handling details.

## How the best checkpoint is chosen

The checkpoint that `run()` returns, that rollback restores and that spawned
variants copy is chosen so that one lucky score cannot win:

```python
opt = RLOptimizer(
    agent=agent,
    pipeline=pipeline,
    checkpoint_grace=10,         # default: the first 10 evaluations (cold start included) cannot win
    checkpoint_avg_window=5,     # default: compete on the mean of the last 5 checkpoint scores
)
```

The current weights are saved when the mean sets a new best and the current
score is not below the previous best. A run that ends before any checkpoint
qualifies keeps its current weights. `checkpoint_grace=0,
checkpoint_avg_window=1` restores the previous behaviour (every single score
competes, the cold start is saved first).

The best score is the maximum of many noisy measurements and therefore
optimistic (the winner's curse). Give the optimizer a holdout and report that
number instead:

```python
opt = RLOptimizer(
    agent=agent, pipeline=pipeline,
    checkpoint_score_fn=lambda a: evaluate(a, seeds=range(1000, 1010)),   # selects
    holdout_score_fn=lambda a: evaluate(a, seeds=range(5000, 5050)),      # reports, once
)
opt.run()
print(opt.holdout_score)          # how good the returned policy is
print(opt.selection_report)       # best selection score, expected luck in it, holdout gap
```

`selection_report["expected_inflation"]` estimates how much of the best
selection score is luck. `checkpoint_select="lcb"` (opt-in) ranks checkpoints
by a lower confidence bound instead of the mean, so a candidate needs a high
and consistent window to win. See
[How the best checkpoint is chosen](../reference/core/loop_controller.md#how-the-best-checkpoint-is-chosen).

## Avoiding unicorn checkpoints

A lucky episode during early, high-entropy exploration - reward concentrated
on one favorable step rather than earned consistently - is a narrow success
that a mean of scores can still rank above a broader, genuinely better
policy.

Two opt-in `RLOptimizer` parameters address this:

```python
opt = RLOptimizer(
    agent=agent,
    pipeline=pipeline,
    criteria_mode="auto",              # or "manual", or "both"
    checkpoint_confirm_window=3,       # consecutive evals needed to corroborate
)
```

- **`criteria_mode="auto"`** - zero extra code. tensor-optix measures how
  concentrated vs. distributed each episode's reward was (using the shape of
  the reward stream every episode already has), and compares that shape
  against *this run's own history* - so it never penalizes domains where
  every legitimate win is naturally concentrated (e.g. a sparse terminal
  bonus in a landing task).
- **`criteria_mode="manual"`** - for when you know exactly what "good"
  means for your task and it's more than one number. Override `criteria()`
  on your `BaseEvaluator` subclass:

  ```python
  class RobotTaskEvaluator(TFEvaluator):
      def criteria(self, episode_data, train_diagnostics) -> dict:
          info = episode_data.infos[-1]
          return {
              "reached_goal":       1.0 if info.get("success") else 0.0,
              "avoided_collision":  0.0 if info.get("collided") else 1.0,
              "within_energy_budget": min(1.0, info.get("energy_left", 0) / 10.0),
          }
  ```

  A policy that only satisfies one of these three should not out-rank one
  that satisfies all three, even if its raw reward happened to be higher.
- **`criteria_mode="both"`** combines the two (geometric mean).

`checkpoint_confirmation` (implicitly enabled whenever `criteria_mode` isn't
`"none"`) is a separate, complementary layer: it doesn't judge whether an
improvement is narrow or broad (that's what `criteria_mode` is for) - it
just requires enough evidence that an improvement isn't purely this run's
own noise, either because the measured noise is already small or because
`checkpoint_confirm_window` consecutive evals corroborate it.

Both are opt-in (`criteria_mode="none"` by default). Confirmation adds its
corroboration streak on top of the averaging lag; one of the two is usually
enough, so with `checkpoint_confirmation` consider `checkpoint_avg_window=1`. See
[BaseEvaluator](../reference/core/base_evaluator.md#measuring-good-as-more-than-one-number)
and [LoopController](../reference/core/loop_controller.md#avoiding-unicorn-checkpoints)
for the full mechanism and config surface.

## Validation pipelines

When `val_pipeline` is set, `primary_score` becomes the validation score and `EvalMetrics.generalization_gap` (train − val) becomes available. The validation pipeline's `act()` calls populate the agent's on-policy rollout cache; `LoopController` calls `agent.reset_cache()` (if the agent defines it) immediately after scoring validation, so that data is never accidentally consumed by the next training `learn()` call.

## Callbacks

```python
from tensor_optix.callbacks import RichDashboardCallback, WandbCallback, TensorBoardCallback

opt.add_callback(RichDashboardCallback())        # Rich live terminal panel
opt.add_callback(WandbCallback(project="run"))
opt.add_callback(TensorBoardCallback(log_dir="./tb"))
```

Custom callbacks subclass `LoopCallback` and override any of `on_loop_start`, `on_loop_stop`, `on_episode_end`, `on_improvement`, `on_plateau`, `on_dormant`, `on_degradation`, `on_hyperparam_update`, `on_convergence`. See [Logging and dashboards](logging-callbacks.md) and the [Callbacks reference](../reference/callbacks.md).

## Verbose mode

`verbose=True` (optionally with `verbose_log_file=...`) prints a per-eval breakdown: raw/smoothed/best score, trend slope vs. adaptive floor, loop state, and any hyperparameter changes from the active optimizer - useful when tuning convergence thresholds for a new environment.
