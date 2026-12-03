"""
tensor_optix.factory — make_agent() auto-selection factory.

The action space type is a mathematical property that *determines* the valid
policy parameterisation.  This factory makes that mapping explicit and
enforces it:

    Discrete(n)     →  TorchPPOAgent / TFPPOAgent
                       (categorical π(a|s) = softmax(logits))
    Box(shape)      →  TorchSACAgent / TFSACAgent          [default]
                       TorchTD3Agent / TFTDDAgent           [deterministic=True]
                       TorchGaussianPPOAgent / TFGaussianPPOAgent  [algorithm="PPO"]
    MultiDiscrete   →  NotImplementedError
    Dict / Tuple    →  NotImplementedError

When neuroevo=True the policy is a NeuronGraph wrapped in GraphAgent (PPO-based).
The algorithm argument in that case influences hyperparameter defaults only.

Usage::

    import gymnasium as gym
    from tensor_optix import make_agent

    env   = gym.make("CartPole-v1")
    agent = make_agent(env)                                  # TorchPPOAgent
    agent = make_agent("PPO", env)                           # same
    agent = make_agent("PPO", env, neuroevo=True)            # GraphAgent + NeuronGraph

    env   = gym.make("LunarLanderContinuous-v3")
    agent = make_agent(env)                                  # TorchSACAgent
    agent = make_agent("SAC", env)                           # same
    agent = make_agent("SAC", env, neuroevo=True)            # GraphAgent + NeuronGraph
    agent = make_agent(env, deterministic=True)              # TorchTD3Agent
    agent = make_agent(env, framework="tf")                  # TFSACAgent

Only flat 1-D observation spaces (gym.spaces.Box with shape=(n,)) are
supported for non-neuroevo paths.  Image observations require custom
network architectures.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

from tensor_optix.core.types import HyperparamSet

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def make_agent(
    algorithm_or_env,
    env=None,
    algorithm: Optional[str] = None,
    framework: str = "torch",
    deterministic: bool = False,
    hidden_sizes: Tuple[int, ...] = (256, 256),
    hyperparams: Optional[HyperparamSet] = None,
    device: str = "auto",
    # Neuroevo options
    neuroevo: bool = False,
    neuroevo_mode: str = "policy",   # "policy" | "feature_extractor"
    graph_in: Optional[int] = None,
    graph_hidden: int = 8,
    graph_out: Optional[int] = None,
    hebbian_lr: float = 1e-3,
    hebbian_decay: float = 1e-4,
    grow_cooldown: int = 20,
):
    """
    Inspect *env* and return a fully-constructed agent with default networks.

    Parameters
    ----------
    env:
        A Gymnasium environment (or any object with ``.observation_space``
        and ``.action_space`` attributes).
    framework:
        ``"torch"`` (default) or ``"tf"``.
    deterministic:
        Only relevant for continuous (Box) action spaces.  When ``True``
        returns TD3 (deterministic policy); when ``False`` returns SAC
        (stochastic policy with entropy regularisation).
    hidden_sizes:
        Hidden layer widths for all networks.  Default: ``(256, 256)``.
    hyperparams:
        Optional :class:`HyperparamSet` override.  When ``None``, sensible
        defaults for the selected algorithm are used.
    device:
        ``"auto"``, ``"cpu"``, or ``"cuda"``.  Passed to the agent; ignored
        for the TF backend (TF manages device placement automatically).

    Returns
    -------
    BaseAgent
        A fully constructed, ready-to-train agent instance.

    Raises
    ------
    NotImplementedError
        When the action space type has no supported algorithm, or when the
        observation space is not a flat 1-D Box.
    """
    # ------------------------------------------------------------------
    # Parse positional overloading: make_agent(env) or make_agent("SAC", env)
    # ------------------------------------------------------------------
    if isinstance(algorithm_or_env, str):
        algorithm = algorithm_or_env.upper()
        if env is None:
            raise ValueError(
                "When algorithm is passed as first argument, env must be provided "
                "as the second argument: make_agent('SAC', env)"
            )
    else:
        env = algorithm_or_env
        if algorithm is not None:
            algorithm = algorithm.upper()

    obs_space = env.observation_space
    act_space = env.action_space

    try:
        from gymnasium.spaces import Box, Discrete, Dict, MultiBinary, MultiDiscrete, Tuple as GymTuple
    except ImportError:
        raise ImportError(
            "gymnasium is required for make_agent(). "
            "Install it with: pip install gymnasium"
        )

    if algorithm in BANDIT_ALGORITHMS:
        if neuroevo:
            raise ValueError(f"{algorithm} is a contextual-bandit algorithm; neuroevo=True does not apply")
        return _make_bandit(algorithm, obs_space, act_space, hidden_sizes, hyperparams, device)

    # ------------------------------------------------------------------
    # Validate observation space.
    #
    # neuroevo mode is flat-1-D-Box-only (NeuronGraph's input-neuron
    # topology is 1:1 with flattened obs scalars -- a separate, harder
    # extension, out of scope here). The standard (non-neuroevo) path
    # additionally accepts any-rank Box (e.g. images) and Dict via the
    # encoder mechanism in tensor_optix.encoders -- see _make_* builders
    # below, each of which falls back to today's exact flat-Box behavior
    # when obs_space is a flat 1-D Box (obs_encoder_factory=None path).
    # ------------------------------------------------------------------
    if neuroevo:
        if not isinstance(obs_space, Box) or len(obs_space.shape) != 1:
            raise NotImplementedError(
                f"neuroevo make_agent() only supports flat 1-D Box observation "
                f"spaces. Got: {type(obs_space).__name__} "
                f"{getattr(obs_space, 'shape', '')}. "
                f"Non-flat observations are not yet supported in neuroevo mode."
            )
    else:
        from tensor_optix.encoders.obs_encoder import encoder_output_dim
        if isinstance(obs_space, (MultiDiscrete, GymTuple, MultiBinary)):
            raise NotImplementedError(
                f"make_agent() does not support {type(obs_space).__name__} "
                f"observation spaces. Build the agent manually."
            )
        if not isinstance(obs_space, (Box, Dict)):
            raise NotImplementedError(
                f"make_agent() received an unrecognised observation space type: "
                f"{type(obs_space).__name__}. Build the agent manually."
            )
        if isinstance(obs_space, Box) and len(obs_space.shape) == 3:
            if obs_space.shape[-1] not in (1, 3, 4):
                raise NotImplementedError(
                    f"make_agent() only supports image Box observations with a "
                    f"channel count in (1, 3, 4) in the last axis (H, W, C). "
                    f"Got shape: {obs_space.shape}. Build the agent manually."
                )
        elif isinstance(obs_space, Box) and len(obs_space.shape) not in (1, 3):
            raise NotImplementedError(
                f"make_agent() only supports 1-D (flat) or 3-D (image, H,W,C) "
                f"Box observation spaces. Got shape: {obs_space.shape}. "
                f"Build the agent manually."
            )
        # encoder_output_dim() raises NotImplementedError itself for any
        # Dict containing an observation type it has no rule for (e.g. a
        # nested Dict-in-Dict, or a Box shape it doesn't recognise) --
        # calling it here surfaces that error immediately rather than
        # deep inside a builder.
        encoder_output_dim(obs_space)

    # obs_dim is only meaningful (and only used) for flat 1-D Box
    # observations -- the neuroevo path, and the non-neuroevo "auto"
    # fallback when obs_encoder_factory is None. For image/Dict spaces,
    # every builder below derives its input width from obs_space via
    # encoder_output_dim() instead.
    obs_dim = int(obs_space.shape[0]) if isinstance(obs_space, Box) and len(obs_space.shape) == 1 else None
    # None (non-flat) is only passed to builders under the non-neuroevo
    # path; builders only pass obs_space through to their encoder when it
    # isn't a flat Box (obs_space=None kwarg default), so this is safe.
    encoder_obs_space = obs_space if not (isinstance(obs_space, Box) and len(obs_space.shape) == 1) else None

    # ------------------------------------------------------------------
    # Neuroevo path — wraps a NeuronGraph in GraphAgent
    # ------------------------------------------------------------------
    if neuroevo:
        if isinstance(act_space, Discrete):
            act_dim = int(act_space.n)
            continuous = False
        elif isinstance(act_space, Box):
            if len(act_space.shape) != 1:
                raise NotImplementedError(
                    f"neuroevo make_agent() only supports 1-D continuous action spaces. "
                    f"Got shape: {act_space.shape}."
                )
            act_dim = int(act_space.shape[0])
            continuous = True
        else:
            raise NotImplementedError(
                f"neuroevo make_agent() does not support {type(act_space).__name__} action spaces."
            )
        if neuroevo_mode == "feature_extractor":
            return _make_neuroevo_feature_extractor(
                obs_dim=obs_dim,
                act_dim=act_dim,
                graph_in=graph_in or 16,
                graph_out=graph_out or 8,
                graph_hidden=graph_hidden,
                hebbian_lr=hebbian_lr,
                grow_cooldown=grow_cooldown,
                hidden_sizes=hidden_sizes,
                hyperparams=hyperparams,
                device=device,
            )
        else:
            return _make_neuroevo_agent(
                obs_dim=obs_dim,
                act_dim=act_dim,
                continuous=continuous,
                graph_in=graph_in,
                graph_hidden=graph_hidden,
                graph_out=graph_out,
                hebbian_lr=hebbian_lr,
                hebbian_decay=hebbian_decay,
                grow_cooldown=grow_cooldown,
                hyperparams=hyperparams,
                device=device,
            )

    # ------------------------------------------------------------------
    # Route by action space  (algorithm name overrides default when given)
    # ------------------------------------------------------------------
    if isinstance(act_space, Discrete):
        n_actions = int(act_space.n)
        if algorithm == "DQN":
            return _make_dqn(obs_dim, n_actions, hidden_sizes, hyperparams, device, obs_space=encoder_obs_space)
        if algorithm == "RAINBOW":
            return _make_rainbow(obs_dim, n_actions, hyperparams, device, obs_space=encoder_obs_space)
        return _make_ppo(obs_dim, n_actions, framework, hidden_sizes, hyperparams, device, obs_space=encoder_obs_space)

    elif isinstance(act_space, Box):
        if len(act_space.shape) != 1:
            raise NotImplementedError(
                f"make_agent() only supports 1-D continuous action spaces. "
                f"Got shape: {act_space.shape}."
            )
        act_dim = int(act_space.shape[0])
        if deterministic or algorithm == "TD3":
            return _make_td3(obs_dim, act_dim, framework, hidden_sizes, hyperparams, device, obs_space=encoder_obs_space)
        elif algorithm == "PPO":
            return _make_gaussian_ppo(obs_dim, act_dim, framework, hidden_sizes, hyperparams, device, obs_space=encoder_obs_space)
        else:
            return _make_sac(obs_dim, act_dim, framework, hidden_sizes, hyperparams, device, obs_space=encoder_obs_space)

    elif isinstance(act_space, MultiDiscrete):
        raise NotImplementedError(
            f"make_agent() does not support MultiDiscrete action spaces. "
            f"MultiDiscrete requires a factored policy (e.g. multi-head softmax) "
            f"which has no single correct parameterisation. Build the agent manually."
        )

    elif isinstance(act_space, (Dict, GymTuple)):
        raise NotImplementedError(
            f"make_agent() does not support {type(act_space).__name__} action spaces. "
            f"Structured action spaces require a custom policy architecture. "
            f"Build the agent manually."
        )

    elif isinstance(act_space, MultiBinary):
        raise NotImplementedError(
            f"make_agent() does not support MultiBinary action spaces. "
            f"MultiBinary requires a multi-label Bernoulli policy. "
            f"Build the agent manually."
        )

    else:
        raise NotImplementedError(
            f"make_agent() received an unrecognised action space type: "
            f"{type(act_space).__name__}. Build the agent manually."
        )


# ---------------------------------------------------------------------------
# Algorithm builders
# ---------------------------------------------------------------------------

# Contextual-bandit algorithms: one-step episodes, flat Box contexts.
BANDIT_ALGORITHMS = ("LINUCB", "LINTS", "NEURAL_LINEAR")


def _make_bandit(algorithm, obs_space, act_space, hidden_sizes, hyperparams, device):
    from gymnasium.spaces import Box, Discrete
    if not isinstance(obs_space, Box) or len(obs_space.shape) != 1:
        raise NotImplementedError(
            f"make_agent('{algorithm}') needs a flat 1-D Box context (observation) space; got "
            f"{type(obs_space).__name__} {getattr(obs_space, 'shape', '')}. Build the agent manually."
        )
    context_dim = int(obs_space.shape[0])
    if algorithm in ("LINUCB", "LINTS"):
        if not isinstance(act_space, Discrete):
            raise NotImplementedError(
                f"{algorithm} chooses among discrete arms; the action space is {type(act_space).__name__}. "
                "Use NEURAL_LINEAR for continuous actions."
            )
        if algorithm == "LINUCB":
            from tensor_optix.algorithms.linucb import LinUCBAgent
            agent = LinUCBAgent(context_dim, int(act_space.n))
        else:
            from tensor_optix.algorithms.linear_ts import LinearTSAgent
            agent = LinearTSAgent(context_dim, int(act_space.n))
    else:
        from tensor_optix.algorithms.torch_neural_linear import TorchNeuralLinearAgent
        if isinstance(act_space, Discrete):
            agent = TorchNeuralLinearAgent(context_dim, n_arms=int(act_space.n),
                                           hidden_sizes=tuple(hidden_sizes), device=device)
        elif isinstance(act_space, Box) and len(act_space.shape) == 1:
            agent = TorchNeuralLinearAgent(context_dim, action_low=act_space.low, action_high=act_space.high,
                                           hidden_sizes=tuple(hidden_sizes), device=device)
        else:
            raise NotImplementedError(
                f"NEURAL_LINEAR supports Discrete or 1-D Box actions; got {type(act_space).__name__} "
                f"{getattr(act_space, 'shape', '')}."
            )
    if hyperparams is not None:
        unknown = set(hyperparams.params) - set(agent.get_hyperparams().params)
        if unknown:
            raise ValueError(f"{algorithm} has no hyperparameters {sorted(unknown)}; "
                             f"it has {sorted(agent.get_hyperparams().params)}")
        merged = agent.get_hyperparams()
        merged.params.update(hyperparams.params)
        agent.set_hyperparams(merged)
    return agent


def _make_ppo(obs_dim, n_actions, framework, hidden_sizes, hyperparams, device, obs_space=None):
    """Build a PPO agent for discrete action spaces."""
    hp = hyperparams or HyperparamSet(params={
        "learning_rate":  3e-4,
        "clip_ratio":     0.2,
        "entropy_coef":   0.01,
        "vf_coef":        0.5,
        "gamma":          0.99,
        "gae_lambda":     0.95,
        "n_epochs":       10,
        "minibatch_size": 64,
        "max_grad_norm":  0.5,
    }, episode_id=0)

    if framework == "tf":
        return _make_ppo_tf(obs_dim, n_actions, hidden_sizes, hp, obs_space=obs_space)
    else:
        return _make_ppo_torch(obs_dim, n_actions, hidden_sizes, hp, device, obs_space=obs_space)


def _make_ppo_torch(obs_dim, n_actions, hidden_sizes, hp, device, obs_space=None):
    import torch.nn as nn
    from tensor_optix.algorithms.torch_ppo import TorchPPOAgent
    from tensor_optix.encoders.obs_encoder import EncodedHead, build_torch_encoder, encoder_output_dim
    import torch

    def _mlp(in_dim, out_dim, activation=nn.Tanh):
        layers = []
        prev = in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), activation()]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        return nn.Sequential(*layers)

    # PPO is on-policy -- no replay buffer, so both actor AND critic always
    # see raw observations directly (from act() and the cached rollout in
    # learn()). Both need their own encoder, each independently initialized
    # (no weight sharing, same as every other network pair in this file).
    if obs_space is not None:
        enc_dim = encoder_output_dim(obs_space)
        actor  = EncodedHead(build_torch_encoder(obs_space), _mlp(enc_dim, n_actions))
        critic = EncodedHead(build_torch_encoder(obs_space), _mlp(enc_dim, 1))
    else:
        actor  = _mlp(obs_dim, n_actions)
        critic = _mlp(obs_dim, 1)

    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()),
        lr=float(hp.params.get("learning_rate", 3e-4)),
    )
    return TorchPPOAgent(
        actor=actor, critic=critic, optimizer=optimizer,
        hyperparams=hp, device=device,
    )


def _make_ppo_tf(obs_dim, n_actions, hidden_sizes, hp, obs_space=None):
    import tensorflow as tf
    from tensor_optix.algorithms.tf_ppo import TFPPOAgent
    from tensor_optix.encoders.obs_encoder import encoder_output_dim
    from tensor_optix.encoders.obs_encoder_tf import build_tf_encoder

    def _mlp(in_dim, out_dim, activation="tanh"):
        layers = [tf.keras.layers.Input(shape=(in_dim,))]
        for h in hidden_sizes:
            layers.append(tf.keras.layers.Dense(h, activation=activation))
        layers.append(tf.keras.layers.Dense(out_dim))
        return tf.keras.Sequential(layers)

    if obs_space is not None:
        enc_dim = encoder_output_dim(obs_space)
        actor_encoder = build_tf_encoder(obs_space)
        actor = tf.keras.Model(
            inputs=actor_encoder.input, outputs=_mlp(enc_dim, n_actions)(actor_encoder.output)
        )
        critic_encoder = build_tf_encoder(obs_space)
        critic = tf.keras.Model(
            inputs=critic_encoder.input, outputs=_mlp(enc_dim, 1)(critic_encoder.output)
        )
    else:
        actor  = _mlp(obs_dim, n_actions)
        critic = _mlp(obs_dim, 1)

    optimizer = tf.keras.optimizers.Adam(float(hp.params.get("learning_rate", 3e-4)))
    return TFPPOAgent(
        actor=actor, critic=critic, optimizer=optimizer, hyperparams=hp,
    )


def _make_dqn(obs_dim, n_actions, hidden_sizes, hyperparams, device, obs_space=None):
    """Build a DQN agent for discrete action spaces."""
    import torch
    import torch.nn as nn
    from tensor_optix.algorithms.torch_dqn import TorchDQNAgent
    from tensor_optix.encoders.obs_encoder import EncodedHead, build_torch_encoder, encoder_output_dim

    hp = hyperparams or HyperparamSet(params={
        "learning_rate":      1e-3,
        "gamma":              0.99,
        "epsilon":            1.0,
        "epsilon_min":        0.05,
        "epsilon_decay":      0.995,
        "batch_size":         64,
        "target_update_freq": 10,
        "replay_capacity":    10_000,
    }, episode_id=0)

    def _head(in_dim):
        layers, prev = [], in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, n_actions))
        return nn.Sequential(*layers)

    # DQN has a single q_network used both for raw-obs act() calls AND for
    # the Bellman update on buffer-replayed (obs, next_obs) pairs -- there
    # is no separate actor/critic split to exploit encode-before-buffer
    # with (see tensor_optix.encoders module docstring). Instead,
    # PrioritizedReplayBuffer stores the raw (possibly non-flat)
    # observation, and q_network's own EncodedHead encoder runs on every
    # call -- fully end-to-end trainable, unlike SAC/TD3's frozen-encoder
    # replay path.
    if obs_space is not None:
        q_net = EncodedHead(build_torch_encoder(obs_space), _head(encoder_output_dim(obs_space)))
    else:
        q_net = _head(obs_dim)

    return TorchDQNAgent(
        q_network=q_net,
        n_actions=n_actions,
        optimizer=torch.optim.Adam(q_net.parameters(), lr=float(hp.params.get("learning_rate", 1e-3))),
        hyperparams=hp,
        device=device,
    )


def _make_rainbow(obs_dim, n_actions, hyperparams, device, obs_space=None):
    """Build a Rainbow DQN agent for discrete action spaces."""
    import torch
    from tensor_optix.algorithms.torch_rainbow_dqn import TorchRainbowDQNAgent, RainbowQNetwork
    from tensor_optix.encoders.obs_encoder import EncodedHead, build_torch_encoder, encoder_output_dim

    hp = hyperparams or HyperparamSet(params={
        "learning_rate":      6.25e-5,
        "gamma":              0.99,
        "batch_size":         32,
        "target_update_freq": 200,
        "replay_capacity":    100_000,
        "per_alpha":          0.5,
        "per_beta":           0.4,
        "n_step":             3,
        "v_min":              0.0,
        "v_max":              500.0,
        "n_atoms":            51,
    }, episode_id=0)
    if hyperparams is None:
        # The categorical support must cover the env's discounted returns;
        # anything outside [v_min, v_max] is clamped, so an env with negative
        # or larger returns (Acrobot, LunarLander, Atari...) cannot be learned
        # with this CartPole-shaped default.
        logger.warning(
            "make_agent('RAINBOW'): using the default value support "
            "[v_min=0, v_max=500], which only suits CartPole-like returns. "
            "Pass hyperparams with v_min/v_max covering your env's return range."
        )

    # Same single-network constraint as DQN above: the buffer stores raw
    # observations and RainbowQNetwork's dueling/noisy/distributional head
    # is wrapped behind its own encoder, trained end-to-end on every call.
    #
    # Note: TorchRainbowDQNAgent.export_onnx() builds its dummy trace input
    # from self._obs_dim as a flat tensor (torch_rainbow_dqn.py ~line 484),
    # a pre-existing flat-obs assumption in ONNX export unrelated to this
    # change (every agent's export_onnx() has the same assumption -- see
    # this feature's plan doc). ONNX export is therefore not supported for
    # non-flat observations yet; obs_dim is still passed through as the
    # encoder's output width so export_onnx() fails on a shape mismatch
    # rather than silently tracing the wrong input.
    if obs_space is not None:
        enc_dim = encoder_output_dim(obs_space)
        q_net = EncodedHead(build_torch_encoder(obs_space), RainbowQNetwork.build(enc_dim, n_actions))
        obs_dim_for_agent = enc_dim
    else:
        q_net = RainbowQNetwork.build(obs_dim, n_actions)
        obs_dim_for_agent = obs_dim

    return TorchRainbowDQNAgent(
        q_network=q_net,
        n_actions=n_actions,
        obs_dim=obs_dim_for_agent,
        optimizer=torch.optim.Adam(q_net.parameters(), lr=float(hp.params.get("learning_rate", 6.25e-5))),
        hyperparams=hp,
        device=device,
    )


def _make_sac(obs_dim, act_dim, framework, hidden_sizes, hyperparams, device, obs_space=None):
    """Build a SAC agent for continuous action spaces."""
    hp = hyperparams or HyperparamSet(params={
        "learning_rate":    3e-4,
        "gamma":            0.99,
        "tau":              0.005,
        "batch_size":       256,
        "updates_per_step": 1,
        "replay_capacity":  1_000_000,
        "per_alpha":        0.0,
        "per_beta":         0.4,
        "n_step":           1,
    }, episode_id=0)

    if framework == "tf":
        return _make_sac_tf(obs_dim, act_dim, hidden_sizes, hp, obs_space=obs_space)
    else:
        return _make_sac_torch(obs_dim, act_dim, hidden_sizes, hp, device, obs_space=obs_space)


def _make_sac_torch(obs_dim, act_dim, hidden_sizes, hp, device, obs_space=None):
    import torch
    import torch.nn as nn
    from tensor_optix.algorithms.torch_sac import TorchSACAgent
    from tensor_optix.encoders.obs_encoder import EncodedHead, build_torch_encoder, encoder_output_dim

    def _mlp(in_dim, out_dim, activation=nn.ReLU):
        layers = []
        prev = in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), activation()]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        return nn.Sequential(*layers)

    enc_dim = encoder_output_dim(obs_space) if obs_space is not None else obs_dim

    # The actor sees raw observations (from act()) and must encode them
    # itself, via EncodedHead. Critics only ever see obs_b sampled back out
    # of the replay buffer, which is already a flat, pre-encoded vector by
    # the time TorchSACAgent.learn() pushes it (see core/obs_utils.py's
    # module docstring) -- so critics stay plain MLPs on enc_dim + act_dim,
    # exactly as today, with enc_dim replacing obs_dim. No encoder runs
    # inside the critic.
    if obs_space is not None:
        actor = EncodedHead(build_torch_encoder(obs_space), _mlp(enc_dim, act_dim * 2))
    else:
        actor = _mlp(obs_dim, act_dim * 2)  # mean || log_std

    critic1 = _mlp(enc_dim + act_dim, 1)
    critic2 = _mlp(enc_dim + act_dim, 1)
    log_alpha = torch.zeros(1, requires_grad=True)
    lr = float(hp.params.get("learning_rate", 3e-4))

    return TorchSACAgent(
        actor=actor,
        critic1=critic1,
        critic2=critic2,
        action_dim=act_dim,
        actor_optimizer=torch.optim.Adam(actor.parameters(), lr=lr),
        critic_optimizer=torch.optim.Adam(
            list(critic1.parameters()) + list(critic2.parameters()), lr=lr
        ),
        alpha_optimizer=torch.optim.Adam([log_alpha], lr=lr),
        hyperparams=hp,
        device=device,
    )


def _make_sac_tf(obs_dim, act_dim, hidden_sizes, hp, obs_space=None):
    import tensorflow as tf
    from tensor_optix.algorithms.tf_sac import TFSACAgent
    from tensor_optix.encoders.obs_encoder import encoder_output_dim
    from tensor_optix.encoders.obs_encoder_tf import build_tf_encoder

    def _mlp(in_dim, out_dim, activation="relu"):
        return tf.keras.Sequential([
            tf.keras.layers.Input(shape=(in_dim,)),
            *[tf.keras.layers.Dense(h, activation=activation) for h in hidden_sizes],
            tf.keras.layers.Dense(out_dim),
        ])

    enc_dim = encoder_output_dim(obs_space) if obs_space is not None else obs_dim

    # Actor sees raw observations -> needs its own encoder, composed into
    # one Model (encoder's Input(s) in, head's output out). Critics only see
    # obs already encoded to a flat vector by the replay buffer (see
    # core/obs_utils.py) -- plain MLPs on enc_dim + act_dim, no encoder.
    #
    # actor.head_model is the standalone head-only Sequential, and
    # actor.encoder is the standalone encoder Model (same objects used to
    # build the composed actor's output tensor) -- attached so
    # TFSACAgent's _encode()/_update_step() can call either directly
    # without re-running or splitting the composed Model's graph apart at
    # call time. Mirrors EncodedHead.encoder/.head on the Torch side.
    if obs_space is not None:
        actor_encoder = build_tf_encoder(obs_space)
        head_model = _mlp(enc_dim, act_dim * 2)
        actor = tf.keras.Model(inputs=actor_encoder.input, outputs=head_model(actor_encoder.output))
        actor.head_model = head_model
        actor.encoder = actor_encoder
    else:
        actor = _mlp(obs_dim, act_dim * 2)

    critic1 = _mlp(enc_dim + act_dim, 1)
    critic2 = _mlp(enc_dim + act_dim, 1)
    lr = float(hp.params.get("learning_rate", 3e-4))

    return TFSACAgent(
        actor=actor,
        critic1=critic1,
        critic2=critic2,
        action_dim=act_dim,
        actor_optimizer=tf.keras.optimizers.Adam(lr),
        critic_optimizer=tf.keras.optimizers.Adam(lr),
        alpha_optimizer=tf.keras.optimizers.Adam(lr),
        hyperparams=hp,
    )


def _make_gaussian_ppo(obs_dim, act_dim, framework, hidden_sizes, hyperparams, device, obs_space=None):
    """Build a Gaussian PPO agent for continuous action spaces."""
    hp = hyperparams or HyperparamSet(params={
        "learning_rate":  3e-4,
        "clip_ratio":     0.2,
        "entropy_coef":   0.01,
        "vf_coef":        0.5,
        "gamma":          0.99,
        "gae_lambda":     0.95,
        "n_epochs":       10,
        "minibatch_size": 64,
        "max_grad_norm":  0.5,
    }, episode_id=0)

    if framework == "tf":
        return _make_gaussian_ppo_tf(obs_dim, act_dim, hidden_sizes, hp, obs_space=obs_space)
    else:
        return _make_gaussian_ppo_torch(obs_dim, act_dim, hidden_sizes, hp, device, obs_space=obs_space)


def _make_gaussian_ppo_torch(obs_dim, act_dim, hidden_sizes, hp, device, obs_space=None):
    import torch
    import torch.nn as nn
    from tensor_optix.algorithms.torch_ppo_continuous import TorchGaussianPPOAgent
    from tensor_optix.encoders.obs_encoder import EncodedHead, build_torch_encoder, encoder_output_dim

    def _mlp(in_dim, out_dim, activation=nn.Tanh):
        layers = []
        prev = in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), activation()]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        return nn.Sequential(*layers)

    # On-policy, same as discrete PPO: both actor and critic always see raw
    # observations, so both get their own independently-initialized encoder.
    if obs_space is not None:
        enc_dim = encoder_output_dim(obs_space)
        actor  = EncodedHead(build_torch_encoder(obs_space), _mlp(enc_dim, act_dim * 2))
        critic = EncodedHead(build_torch_encoder(obs_space), _mlp(enc_dim, 1))
    else:
        actor  = _mlp(obs_dim, act_dim * 2)  # mean || log_std
        critic = _mlp(obs_dim, 1)

    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()),
        lr=float(hp.params.get("learning_rate", 3e-4)),
    )
    return TorchGaussianPPOAgent(
        actor=actor, critic=critic, optimizer=optimizer,
        action_dim=act_dim, hyperparams=hp, device=device,
    )


def _make_gaussian_ppo_tf(obs_dim, act_dim, hidden_sizes, hp, obs_space=None):
    import tensorflow as tf
    from tensor_optix.algorithms.tf_ppo_continuous import TFGaussianPPOAgent
    from tensor_optix.encoders.obs_encoder import encoder_output_dim
    from tensor_optix.encoders.obs_encoder_tf import build_tf_encoder

    def _mlp(in_dim, out_dim, activation="tanh"):
        layers = [tf.keras.layers.Input(shape=(in_dim,))]
        for h in hidden_sizes:
            layers.append(tf.keras.layers.Dense(h, activation=activation))
        layers.append(tf.keras.layers.Dense(out_dim))
        return tf.keras.Sequential(layers)

    if obs_space is not None:
        enc_dim = encoder_output_dim(obs_space)
        actor_encoder = build_tf_encoder(obs_space)
        actor = tf.keras.Model(
            inputs=actor_encoder.input, outputs=_mlp(enc_dim, act_dim * 2)(actor_encoder.output)
        )
        critic_encoder = build_tf_encoder(obs_space)
        critic = tf.keras.Model(
            inputs=critic_encoder.input, outputs=_mlp(enc_dim, 1)(critic_encoder.output)
        )
    else:
        actor  = _mlp(obs_dim, act_dim * 2)
        critic = _mlp(obs_dim, 1)

    optimizer = tf.keras.optimizers.Adam(float(hp.params.get("learning_rate", 3e-4)))
    return TFGaussianPPOAgent(
        actor=actor, critic=critic, optimizer=optimizer,
        action_dim=act_dim, hyperparams=hp,
    )


def _make_td3(obs_dim, act_dim, framework, hidden_sizes, hyperparams, device, obs_space=None):
    """Build a TD3 agent for continuous action spaces (deterministic policy)."""
    hp = hyperparams or HyperparamSet(params={
        "learning_rate":     3e-4,
        "gamma":             0.99,
        "tau":               0.005,
        "batch_size":        256,
        "updates_per_step":  1,
        "replay_capacity":   1_000_000,
        "policy_delay":      2,
        "target_noise":      0.2,
        "target_noise_clip": 0.5,
        "per_alpha":         0.0,
        "per_beta":          0.4,
    }, episode_id=0)

    if framework == "tf":
        return _make_td3_tf(obs_dim, act_dim, hidden_sizes, hp, obs_space=obs_space)
    else:
        return _make_td3_torch(obs_dim, act_dim, hidden_sizes, hp, device, obs_space=obs_space)


def _make_td3_torch(obs_dim, act_dim, hidden_sizes, hp, device, obs_space=None):
    import torch
    import torch.nn as nn
    from tensor_optix.algorithms.torch_td3 import TorchTD3Agent
    from tensor_optix.encoders.obs_encoder import EncodedHead, build_torch_encoder, encoder_output_dim

    def _mlp(in_dim, out_dim, activation=nn.ReLU, out_activation=None):
        layers = []
        prev = in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), activation()]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        if out_activation is not None:
            layers.append(out_activation())
        return nn.Sequential(*layers)

    enc_dim = encoder_output_dim(obs_space) if obs_space is not None else obs_dim

    # Same actor/critic asymmetry as SAC (see _make_sac_torch): actor sees
    # raw observations from act() and needs its own encoder; critics only
    # ever see obs already encoded to a flat vector by the replay buffer.
    if obs_space is not None:
        actor = EncodedHead(build_torch_encoder(obs_space), _mlp(enc_dim, act_dim, out_activation=nn.Tanh))
    else:
        actor = _mlp(obs_dim, act_dim, out_activation=nn.Tanh)

    critic1 = _mlp(enc_dim + act_dim, 1)
    critic2 = _mlp(enc_dim + act_dim, 1)
    lr = float(hp.params.get("learning_rate", 3e-4))

    return TorchTD3Agent(
        actor=actor,
        critic1=critic1,
        critic2=critic2,
        action_dim=act_dim,
        actor_optimizer=torch.optim.Adam(actor.parameters(), lr=lr),
        critic_optimizer=torch.optim.Adam(
            list(critic1.parameters()) + list(critic2.parameters()), lr=lr
        ),
        hyperparams=hp,
        device=device,
    )


def _make_td3_tf(obs_dim, act_dim, hidden_sizes, hp, obs_space=None):
    import tensorflow as tf
    from tensor_optix.algorithms.tf_td3 import TFTDDAgent
    from tensor_optix.encoders.obs_encoder import encoder_output_dim
    from tensor_optix.encoders.obs_encoder_tf import build_tf_encoder

    def _mlp(in_dim, out_dim, activation="relu", out_activation=None):
        layers = [
            tf.keras.layers.Input(shape=(in_dim,)),
            *[tf.keras.layers.Dense(h, activation=activation) for h in hidden_sizes],
            tf.keras.layers.Dense(out_dim, activation=out_activation),
        ]
        return tf.keras.Sequential(layers)

    enc_dim = encoder_output_dim(obs_space) if obs_space is not None else obs_dim

    # actor.head_model/.encoder attached the same way as _make_sac_tf --
    # see that function's comment for why TFTDDAgent needs both standalone.
    if obs_space is not None:
        actor_encoder = build_tf_encoder(obs_space)
        head_model = _mlp(enc_dim, act_dim, out_activation="tanh")
        actor = tf.keras.Model(inputs=actor_encoder.input, outputs=head_model(actor_encoder.output))
        actor.head_model = head_model
        actor.encoder = actor_encoder
    else:
        actor = _mlp(obs_dim, act_dim, out_activation="tanh")

    critic1 = _mlp(enc_dim + act_dim, 1)
    critic2 = _mlp(enc_dim + act_dim, 1)
    lr = float(hp.params.get("learning_rate", 3e-4))

    return TFTDDAgent(
        actor=actor,
        critic1=critic1,
        critic2=critic2,
        action_dim=act_dim,
        actor_optimizer=tf.keras.optimizers.Adam(lr),
        critic_optimizer=tf.keras.optimizers.Adam(lr),
        hyperparams=hp,
    )


# ---------------------------------------------------------------------------
# Neuroevo builder
# ---------------------------------------------------------------------------

def _make_neuroevo_agent(
    obs_dim, act_dim, continuous,
    graph_in, graph_hidden, graph_out,
    hebbian_lr, hebbian_decay, grow_cooldown,
    hyperparams, device,
):
    """Build a GraphAgent backed by a NeuronGraph with Hebbian + TopologyController."""
    from tensor_optix.neuroevo import (
        NeuronGraph, GraphAgent, HebbianHook, TopologyController,
    )
    from tensor_optix.neuroevo.graph.neuron import TrainableGRUNeuron
    import torch

    # Input projection: cap at 16 for large obs spaces
    n_in = graph_in if graph_in is not None else min(obs_dim, 16)
    # Output: act_dim action neurons + 1 value neuron
    n_out = graph_out if graph_out is not None else act_dim + 1

    graph = NeuronGraph(dale_mode="softplus")

    # Input neurons
    in_neurons = []
    for i in range(n_in):
        nid = graph.add_neuron(role="input", cell_type="excitatory", neuron_id=f"i{i}")
        in_neurons.append(nid)

    # Hidden GRU neurons
    hidden_neurons = []
    for j in range(graph_hidden):
        gru = TrainableGRUNeuron(neuron_id=f"h{j}", cell_type="excitatory")
        nid = graph.add_neuron(role="hidden", neuron=gru)
        hidden_neurons.append(nid)

    # Output neurons
    out_neurons = []
    for k in range(n_out):
        nid = graph.add_neuron(role="output", cell_type="excitatory", neuron_id=f"o{k}")
        out_neurons.append(nid)

    # Wire input → hidden → output
    for src in in_neurons:
        for dst in hidden_neurons:
            graph.add_edge(src, dst, weight=0.1)
    for src in hidden_neurons:
        for dst in out_neurons:
            graph.add_edge(src, dst, weight=0.1)

    _hp = hyperparams or HyperparamSet(params={
        "learning_rate":  3e-4,
        "clip_ratio":     0.2,
        "entropy_coef":   0.01,
        "vf_coef":        0.5,
        "gamma":          0.99,
        "gae_lambda":     0.95,
        "n_epochs":       4,
        "minibatch_size": 64,
        "max_grad_norm":  0.5,
    }, episode_id=0)

    import torch as _torch
    _resolved_device = (
        "cuda" if (device == "auto" and _torch.cuda.is_available()) else
        ("cpu" if device == "auto" else device)
    )
    agent = GraphAgent(
        graph=graph,
        obs_dim=n_in,
        n_actions=act_dim,
        continuous=continuous,
        hyperparams=_hp,
        device=_resolved_device,
    )

    # Attach callbacks that can be used by Optimizer
    agent._neuroevo_callbacks = [
        HebbianHook(graph, hebbian_lr=hebbian_lr, weight_decay=hebbian_decay),
        TopologyController(graph, grow_cooldown=grow_cooldown),
    ]

    logger.info(
        "make_agent(neuroevo=True): obs_dim=%d → graph_in=%d, hidden=%d (GRU), out=%d, "
        "continuous=%s, dale_mode=softplus",
        obs_dim, n_in, graph_hidden, n_out, continuous,
    )
    return agent


def _make_neuroevo_feature_extractor(
    obs_dim, act_dim, graph_in, graph_out, graph_hidden,
    hebbian_lr, grow_cooldown, hidden_sizes, hyperparams, device,
):
    """
    Hybrid agent: a NeuronGraph feature extractor feeding a SAC policy.

    The graph projects obs_dim → graph_out features that are concatenated
    with the raw observation before SAC's actor/critic networks.  A fixed
    orthogonal projection compresses obs_dim → graph_in first so the graph
    always sees a manageable input regardless of env dimensionality.
    """
    import torch
    import torch.nn as nn
    import numpy as np
    from tensor_optix.neuroevo import (
        NeuronGraph, HebbianHook, TopologyController,
    )
    from tensor_optix.neuroevo.graph.neuron import TrainableGRUNeuron, TrainableLSTMNeuron
    from tensor_optix.neuroevo.neuromodulator import NeuromodulatorSignal
    from tensor_optix.core.regime_detector import RegimeDetector
    from tensor_optix.algorithms.torch_sac import TorchSACAgent
    from tensor_optix.core.types import EpisodeData as _ED

    # Fixed orthogonal projection: obs_dim → graph_in
    _proj = torch.randn(obs_dim, graph_in)
    if obs_dim >= graph_in:
        _proj, _ = torch.linalg.qr(_proj)
    else:
        _proj = _proj / (_proj.norm(dim=0, keepdim=True) + 1e-8)
    _proj_np = _proj.numpy()
    _proj_cell = {"np": _proj_np}  # mutable: load_weights() restores it

    # Build graph
    graph = NeuronGraph()
    in_ids      = [graph.add_neuron(role="input",  activation="linear")            for _ in range(graph_in)]
    sensory_ids = [graph.add_neuron(role="hidden", neuron=TrainableGRUNeuron())     for _ in range(graph_hidden)]
    memory_ids  = [graph.add_neuron(role="hidden", neuron=TrainableLSTMNeuron())    for _ in range(graph_hidden)]
    out_ids     = [graph.add_neuron(role="output", activation="tanh")               for _ in range(graph_out)]

    stride = max(1, graph_in // graph_hidden)
    for i, s in enumerate(sensory_ids):
        for j in range(i * stride, min((i + 1) * stride, graph_in)):
            graph.add_edge(in_ids[j], s, weight=0.1)
    # leftover input neurons → first sensory
    for j in range(graph_hidden * stride, graph_in):
        graph.add_edge(in_ids[j], sensory_ids[0], weight=0.1)
    for i, m in enumerate(memory_ids):
        graph.add_edge(sensory_ids[i % graph_hidden],                          m, weight=0.1, delay=1)
        graph.add_edge(sensory_ids[(i + graph_hidden // 2) % graph_hidden],    m, weight=0.1, delay=1)
    for o in out_ids:
        for m in memory_ids:
            graph.add_edge(m, o, weight=0.1)

    _device = torch.device(
        "cuda" if (device == "auto" and torch.cuda.is_available()) else
        ("cpu" if device == "auto" else device)
    )
    graph.to(_device)

    def _project(obs: np.ndarray) -> np.ndarray:
        return (obs @ _proj_cell["np"]).astype(np.float32)

    def _graph_features(obs: np.ndarray) -> np.ndarray:
        x = torch.tensor(_project(obs), device=_device)
        with torch.no_grad():
            out = graph(x)
        return out.cpu().numpy()

    def _augment(obs: np.ndarray) -> np.ndarray:
        return np.concatenate([obs, _graph_features(obs)])

    # SAC networks on augmented obs
    sac_obs_dim = obs_dim + graph_out
    hp = hyperparams or HyperparamSet(params={
        "learning_rate":    3e-4,
        "gamma":            0.99,
        "tau":              0.005,
        "batch_size":       256,
        "updates_per_step": 1,
        "replay_capacity":  1_000_000,
        "per_alpha":        0.0,
        "per_beta":         0.4,
        "n_step":           1,
    }, episode_id=0)

    def _mlp(in_dim, out_dim):
        layers, prev = [], in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        return nn.Sequential(*layers)

    actor     = _mlp(sac_obs_dim, act_dim * 2)
    critic1   = _mlp(sac_obs_dim + act_dim, 1)
    critic2   = _mlp(sac_obs_dim + act_dim, 1)
    log_alpha = torch.zeros(1, requires_grad=True)
    lr        = float(hp.params.get("learning_rate", 3e-4))

    class _NeuroSACAgent(TorchSACAgent):
        default_param_bounds = {
            "learning_rate": (1e-5, 1e-3),
            "gamma":         (0.97, 0.999),
            "tau":           (1e-3, 1e-1),
        }
        default_log_params = ["learning_rate", "tau"]

        def act(self, observation):
            aug = _augment(np.asarray(observation, dtype=np.float32))
            # The graph is recurrent (GRU/LSTM cells, delayed edges): its
            # output depends on its running state. Keep the features the
            # policy actually acted on so learn() trains on exactly those,
            # instead of re-running the graph over the window a second time
            # (different state -> different features, and the graph's state
            # would be advanced twice per env step).
            self._aug_cache.append(aug)
            return super().act(aug)

        def learn(self, episode_data):
            T = len(episode_data.rewards)
            if len(self._aug_cache) >= T:
                aug = np.array(self._aug_cache[:T], dtype=np.float32)
                del self._aug_cache[:T]
            else:
                # Window not produced by this agent's act() (e.g. offline
                # data): fall back to recomputing the features.
                self._aug_cache.clear()
                aug = np.array(
                    [_augment(np.asarray(o, dtype=np.float32)) for o in episode_data.observations],
                    dtype=np.float32,
                )
            # SAC is off-policy and never bootstraps from final_obs; running
            # the graph on it would only advance the recurrent state.
            # For the same reason truncation_obs is not carried over: the
            # features of the observation at a time-limit cutoff depend on the
            # graph state right after that step, which no longer exists here.
            # Such steps keep the terminal treatment (see truncation_successors).
            final = None
            ep = _ED(
                observations=aug,
                actions=episode_data.actions,
                rewards=episode_data.rewards,
                terminated=episode_data.terminated,
                truncated=episode_data.truncated,
                infos=episode_data.infos,
                episode_id=episode_data.episode_id,
                episode_starts=episode_data.episode_starts,
                final_obs=final,
                metadata=dict(episode_data.metadata or {}),
            )
            return super().learn(ep)

        def reset_cache(self):
            self._aug_cache.clear()

        # The SAC networks are trained on [obs, graph features]: a checkpoint
        # is only meaningful together with the graph (which evolves) and the
        # fixed random projection that produced those features.
        def save_weights(self, path):
            super().save_weights(path)
            torch.save(
                {"topology": graph.to_dict(include_weights=False), "graph": graph.state_dict(), "proj": _proj_cell["np"]},
                os.path.join(path, "neuro_graph.pt"),
            )

        def load_weights(self, path):
            super().load_weights(path)
            graph_path = os.path.join(path, "neuro_graph.pt")
            if os.path.exists(graph_path):
                state = torch.load(graph_path, map_location=_device, weights_only=False)
                graph.restore_from_dict(state["topology"])  # in place: callbacks keep their reference
                graph.to(_device)
                graph.load_state_dict(state["graph"])
                _proj_cell["np"] = np.asarray(state["proj"], dtype=np.float32)
            self._aug_cache.clear()

    agent = _NeuroSACAgent(
        actor=actor,
        critic1=critic1,
        critic2=critic2,
        action_dim=act_dim,
        actor_optimizer=torch.optim.Adam(actor.parameters(), lr=lr),
        critic_optimizer=torch.optim.Adam(
            list(critic1.parameters()) + list(critic2.parameters()), lr=lr,
        ),
        alpha_optimizer=torch.optim.Adam([log_alpha], lr=lr),
        hyperparams=hp,
        device=device,
    )

    agent._aug_cache = []

    hebbian = HebbianHook(graph, hebbian_lr=hebbian_lr)
    ctrl    = TopologyController.for_graph(graph, grow_cooldown=grow_cooldown)
    mod     = NeuromodulatorSignal(RegimeDetector(), hebbian_hook=hebbian)

    agent._neuroevo_graph     = graph
    agent._neuroevo_callbacks = [ctrl, hebbian, mod]

    logger.info(
        "make_agent(neuroevo=True, neuroevo_mode='feature_extractor'): "
        "obs_dim=%d → graph_in=%d, hidden=%d, graph_out=%d, sac_obs=%d",
        obs_dim, graph_in, graph_hidden, graph_out, sac_obs_dim,
    )
    return agent
