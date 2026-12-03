"""
Contextual bandits: logged data, off-policy evaluation and synthetic environments.

The agents live with the other RL algorithms (tensor_optix.algorithms:
LinUCBAgent, LinearTSAgent, TorchNeuralLinearAgent) and are built by
make_agent("LINUCB" | "LINTS" | "NEURAL_LINEAR", env).

    LoggedBanditData        logged (context, action, reward, propensity) decisions
    estimate(...)           off-policy value of a policy on logged data (IPS, SNIPS, DM, DR,
                            and kernel versions for continuous actions)
    estimate_propensities   logging-policy model for logs without propensities (flagged)
    envs                    LinearContextualBandit, NonlinearContextualBandit,
                            ContinuousContextualBandit (known optimal policy)
"""
from .data import LoggedBanditData
from .ope import OPEResult, estimate, estimate_propensities

__all__ = ["LoggedBanditData", "OPEResult", "estimate", "estimate_propensities"]
