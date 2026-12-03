"""
NeuralLinear contextual bandit (Riquelme, Tucker & Snoek 2018): a neural
reward model whose last hidden layer phi is used as features for Bayesian
linear regression with Thompson sampling (Normal-inverse-gamma posterior, see
tensor_optix.bandits.agent.LinearArmStats).

Discrete arms (n_arms=K): the network maps a context to one reward per arm and
is trained on the taken arm's output; each arm has its own posterior over
[phi(x), 1].

Continuous actions (action_low / action_high, finite): the network maps
[x, a] to a reward; one posterior over [phi(x, a), 1]. An action is chosen by
maximising the sampled (act) or mean (act_greedy) reward over candidates:
n_candidates uniform in the action box, then cem_iters rounds of the
cross-entropy method around the best tenth. act_greedy uses a fixed candidate
seed, so it is a deterministic function of the agent's state.

Every refit_every new decisions the network is retrained (train_steps
minibatches) on the replay of all decisions -- bandit data is i.i.d., so old
decisions stay valid -- and the posterior is rebuilt exactly from the replay
with the new features. Between refits new decisions update the posterior
directly.
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Sequence

import numpy as np

from tensor_optix.bandits.agent import (
    ContextualBanditAgent, LinearArmStats, argmax_ties_random, one_hot_argmax,
)

NET_FILE = "neural_linear.pt"


def _mlp(in_dim: int, hidden: Sequence[int]):
    import torch.nn as nn
    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, int(h)), nn.ReLU()]
        prev = int(h)
    return nn.Sequential(*layers), prev


class TorchNeuralLinearAgent(ContextualBanditAgent):
    default_param_bounds = {"v": (0.05, 5.0), "lambda": (1e-3, 100.0), "learning_rate": (1e-4, 1e-2)}
    default_log_params = ["v", "lambda", "learning_rate"]

    def __init__(self, context_dim: int, n_arms: Optional[int] = None,
                 action_low=None, action_high=None, hidden_sizes: Sequence[int] = (64, 64),
                 v: float = 1.0, lam: float = 1.0, a0: float = 1.0, b0: float = 1.0,
                 learning_rate: float = 1e-3, refit_every: int = 64, train_steps: int = 100,
                 batch_size: int = 64, replay_capacity: int = 50_000, n_candidates: int = 256,
                 cem_iters: int = 2, device: str = "cpu", seed: Optional[int] = None):
        import torch
        import torch.nn as nn
        super().__init__(context_dim, {"v": float(v), "lambda": float(lam),
                                       "learning_rate": float(learning_rate)}, seed)
        if (n_arms is None) == (action_low is None or action_high is None):
            raise ValueError("give n_arms (discrete arms) or action_low and action_high (continuous)")
        if not hidden_sizes:
            raise ValueError("hidden_sizes must have at least one layer (its output is the feature map)")
        if v <= 0 or a0 <= 0 or b0 <= 0 or lam <= 0:
            raise ValueError("v, lam, a0 and b0 must be > 0")
        self.discrete = n_arms is not None
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else ("cpu" if device == "auto" else device))
        torch_seed = int(self._rng.integers(0, 2 ** 31 - 1))
        self._torch_gen = torch.Generator().manual_seed(torch_seed)
        if self.discrete:
            self.n_arms = int(n_arms)
            if self.n_arms < 2:
                raise ValueError("a contextual bandit needs at least 2 arms")
            self.action_dim = 1
            in_dim, out_dim, n_post = self.context_dim, self.n_arms, self.n_arms
        else:
            low = np.asarray(action_low, dtype=np.float64).reshape(-1)
            high = np.asarray(action_high, dtype=np.float64).reshape(-1)
            if low.shape != high.shape or not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
                raise ValueError("continuous actions need finite action_low / action_high of equal shape")
            if np.any(high <= low):
                raise ValueError("action_high must exceed action_low")
            self.low, self.high = low, high
            self.action_dim = int(low.size)
            in_dim, out_dim, n_post = self.context_dim + self.action_dim, 1, 1
        with torch.random.fork_rng(devices=[]):            # seeded init, global torch RNG untouched
            torch.manual_seed(torch_seed)
            body, feat = _mlp(in_dim, hidden_sizes)
            head = nn.Linear(feat, out_dim)
        self.body = body.to(self.device)
        self.head = head.to(self.device)
        self.feature_dim = feat
        self.optimizer = torch.optim.Adam(list(self.body.parameters()) + list(self.head.parameters()),
                                          lr=float(learning_rate))
        self.stats = LinearArmStats(n_post, feat + 1, lam=float(lam))
        self.a0, self.b0 = float(a0), float(b0)
        self.refit_every, self.train_steps = int(refit_every), int(train_steps)
        self.batch_size, self.replay_capacity = int(batch_size), int(replay_capacity)
        self.n_candidates, self.cem_iters = int(n_candidates), int(cem_iters)
        self._X = np.zeros((0, self.context_dim))
        self._A = np.zeros((0,), dtype=np.int64) if self.discrete else np.zeros((0, self.action_dim))
        self._R = np.zeros((0,))
        self._since_refit = 0
        self.refits = 0

    # ------------------------------------------------------------------
    # features
    # ------------------------------------------------------------------
    def _phi(self, inputs: np.ndarray) -> np.ndarray:
        """[n, F+1] features [phi, 1] for network inputs (contexts or [x, a])."""
        import torch
        with torch.no_grad():
            t = torch.as_tensor(np.asarray(inputs, dtype=np.float32), device=self.device)
            f = self.body(t).cpu().numpy().astype(np.float64)
        return np.hstack([f, np.ones((f.shape[0], 1))])

    def _xa(self, X: np.ndarray, A: np.ndarray) -> np.ndarray:
        return np.hstack([np.asarray(X, dtype=np.float64), np.asarray(A, dtype=np.float64).reshape(len(X), -1)])

    # ------------------------------------------------------------------
    # learning
    # ------------------------------------------------------------------
    def _check_logged(self, data) -> None:
        if self.discrete and int(data.n_actions) > self.n_arms:
            raise ValueError(f"logged data has {data.n_actions} arms, agent has {self.n_arms}")
        if not self.discrete and data.action_dim != self.action_dim:
            raise ValueError(f"logged actions have {data.action_dim} dimensions, agent expects {self.action_dim}")

    def _observe(self, X, A, R) -> None:
        X = np.asarray(X, dtype=np.float64)
        R = np.asarray(R, dtype=np.float64).reshape(-1)
        if self.discrete:
            A = np.asarray(A).reshape(-1)
            if np.any(A < 0) or np.any(A >= self.n_arms) or not np.all(np.equal(np.mod(A, 1), 0)):
                raise ValueError(f"actions must be integer arms in [0, {self.n_arms})")
            A = A.astype(np.int64)
        else:
            A = np.asarray(A, dtype=np.float64).reshape(len(X), self.action_dim)
        self._X = np.vstack([self._X, X])[-self.replay_capacity:]
        self._A = (np.concatenate([self._A, A]) if self.discrete else np.vstack([self._A, A]))[-self.replay_capacity:]
        self._R = np.concatenate([self._R, R])[-self.replay_capacity:]
        self._since_refit += len(R)
        if self._since_refit >= self.refit_every and len(self._R) >= self.batch_size:
            self._refit()
        elif self.discrete:
            self.stats.update(self._phi(X), A, R)
        else:
            self.stats.update(self._phi(self._xa(X, A)), np.zeros(len(R), dtype=np.int64), R)

    def _refit(self) -> None:
        import torch
        n = len(self._R)
        X = torch.as_tensor(self._X, dtype=torch.float32, device=self.device)
        R = torch.as_tensor(self._R, dtype=torch.float32, device=self.device)
        if self.discrete:
            A = torch.as_tensor(self._A, dtype=torch.long, device=self.device)
            inputs = X
        else:
            inputs = torch.cat([X, torch.as_tensor(self._A, dtype=torch.float32, device=self.device)], dim=1)
        self.body.train()
        for _ in range(self.train_steps):
            idx = torch.randint(0, n, (min(self.batch_size, n),), generator=self._torch_gen).to(self.device)
            out = self.head(self.body(inputs[idx]))
            pred = out.gather(1, A[idx].unsqueeze(1)).squeeze(1) if self.discrete else out.squeeze(1)
            loss = torch.mean((pred - R[idx]) ** 2)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        self.body.eval()
        # Rebuild the posterior exactly with the new features.
        self.stats.reset_counts()
        if self.discrete:
            self.stats.update(self._phi(self._X), self._A, self._R)
        else:
            self.stats.update(self._phi(self._xa(self._X, self._A)), np.zeros(n, dtype=np.int64), self._R)
        self._since_refit = 0
        self.refits += 1

    def _apply_hyperparams(self, params) -> None:
        if float(params["v"]) <= 0 or float(params["learning_rate"]) <= 0:
            raise ValueError("v and learning_rate must be > 0")
        self.stats.set_lambda(float(params["lambda"]))
        for g in self.optimizer.param_groups:
            g["lr"] = float(params["learning_rate"])

    # ------------------------------------------------------------------
    # acting
    # ------------------------------------------------------------------
    def _thetas(self, rng, n_samples: int) -> np.ndarray:
        return self.stats.sample_thetas(rng, n_samples, self.a0, self.b0, float(self._hyperparams.params["v"]))

    def predict_rewards(self, X, A=None) -> np.ndarray:
        """Discrete: [n, K] posterior-mean reward per arm. Continuous: [n] for actions A."""
        X = self._contexts(X)
        if self.discrete:
            return self.stats.mean_scores(self._phi(X))
        if A is None:
            raise ValueError("continuous predict_rewards needs the actions A")
        return self.stats.mean_scores(self._phi(self._xa(X, A)))[:, 0]

    def _search(self, X: np.ndarray, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """[n, k] argmax over actions of theta . [phi(x, a), 1] per context row
        (theta: [d] shared, or [n, d] one per row)."""
        n, k, C = X.shape[0], self.action_dim, self.n_candidates
        theta = np.broadcast_to(np.asarray(theta, dtype=np.float64), (n, self.feature_dim + 1))
        span = self.high - self.low
        cand = self.low + rng.random((n, C, k)) * span
        best_a = np.zeros((n, k))
        best_v = np.full(n, -np.inf)
        for it in range(self.cem_iters + 1):
            inputs = np.hstack([np.repeat(X, C, axis=0), cand.reshape(n * C, k)])
            vals = np.einsum("ncd,nd->nc", self._phi(inputs).reshape(n, C, -1), theta)
            top = np.argmax(vals, axis=1)
            improve = vals[np.arange(n), top] > best_v
            best_v = np.where(improve, vals[np.arange(n), top], best_v)
            best_a[improve] = cand[np.arange(n), top][improve]
            if it == self.cem_iters:
                break
            n_elite = max(2, C // 10)
            elite = np.take_along_axis(cand, np.argsort(-vals, axis=1)[:, :n_elite, None], axis=1)
            mu, sd = elite.mean(axis=1), elite.std(axis=1) + 1e-3 * span
            cand = np.clip(mu[:, None, :] + sd[:, None, :] * rng.standard_normal((n, C, k)), self.low, self.high)
        return best_a

    def act(self, observation):
        x = self._one(observation)
        theta = self._thetas(self._rng, 1)[0]                         # [K or 1, F+1]
        if self.discrete:
            return int(argmax_ties_random(self._phi(x) @ theta.T, self._rng)[0])
        return self._search(x, theta[0], self._rng)[0].astype(np.float32)

    def greedy_actions(self, X) -> np.ndarray:
        """Greedy (posterior-mean) action for every row: [n] arms or [n, k]."""
        X = self._contexts(X)
        if self.discrete:
            return np.argmax(self.predict_rewards(X), axis=1)
        out = np.zeros((X.shape[0], self.action_dim))
        for s in range(0, X.shape[0], 256):
            out[s:s + 256] = self._search(X[s:s + 256], self.stats.theta[0], np.random.default_rng(0))
        return out

    def act_greedy(self, observation):
        a = self.greedy_actions(self._one(observation))[0]
        return int(a) if self.discrete else a.astype(np.float32)

    def action_probs(self, X, greedy: bool = True, n_samples: int = 1000, seed: Optional[int] = 0) -> np.ndarray:
        """Discrete only. [n, K]: greedy policy (one-hot), or the Thompson policy's
        arm probabilities from n_samples posterior draws."""
        if not self.discrete:
            raise ValueError("action_probs is for discrete arms; use policy_sample for continuous actions")
        P = self._phi(self._contexts(X))
        if greedy:
            return one_hot_argmax(self.stats.mean_scores(P))
        thetas = self._thetas(np.random.default_rng(seed), int(n_samples))
        counts = np.zeros((P.shape[0], self.n_arms))
        for s in range(0, P.shape[0], 2048):
            best = np.argmax(np.einsum("nd,skd->nsk", P[s:s + 2048], thetas), axis=2)
            for k in range(self.n_arms):
                counts[s:s + 2048, k] = (best == k).sum(axis=1)
        return counts / float(n_samples)

    def policy_sample(self, X, n_samples: int = 1, greedy: bool = True, seed: Optional[int] = 0) -> np.ndarray:
        """Continuous only. [n, m, k] actions: the greedy action (m=1) or m
        Thompson draws per context (each with its own posterior sample)."""
        if self.discrete:
            raise ValueError("policy_sample is for continuous actions; use action_probs for discrete arms")
        X = self._contexts(X)
        if greedy:
            return self.greedy_actions(X)[:, None, :]
        rng = np.random.default_rng(seed)
        out = np.zeros((X.shape[0], int(n_samples), self.action_dim))
        for j in range(int(n_samples)):
            thetas = self._thetas(rng, X.shape[0])[:, 0, :]           # one posterior draw per row
            out[:, j] = self._search(X, thetas, rng)
        return out

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def _state(self) -> Dict[str, np.ndarray]:
        return {f"stats_{k}": v for k, v in self.stats.state().items()}

    def _load_state(self, st) -> None:
        self.stats.load_state({k[len("stats_"):]: v for k, v in st.items() if k.startswith("stats_")})

    def save_weights(self, path: str) -> None:
        import torch
        super().save_weights(path)
        torch.save({"body": self.body.state_dict(), "head": self.head.state_dict()}, os.path.join(path, NET_FILE))

    def load_weights(self, path: str) -> None:
        import torch
        nets = torch.load(os.path.join(path, NET_FILE), map_location=self.device, weights_only=True)
        self.body.load_state_dict(nets["body"])
        self.head.load_state_dict(nets["head"])
        super().load_weights(path)

    @property
    def resumable_components(self) -> frozenset:
        return frozenset({"statistics", "rng", "optimizer", "replay"})

    def save_full_state(self, path: str) -> None:
        import torch
        super().save_full_state(path)
        torch.save({"optimizer": self.optimizer.state_dict(), "torch_gen": self._torch_gen.get_state()},
                   os.path.join(path, "neural_linear_opt.pt"))
        np.savez(os.path.join(path, "neural_linear_replay.npz"), X=self._X, A=self._A, R=self._R,
                 since=np.array(self._since_refit), refits=np.array(self.refits))

    def load_full_state(self, path: str) -> None:
        import torch
        super().load_full_state(path)
        opt_path = os.path.join(path, "neural_linear_opt.pt")
        if os.path.exists(opt_path):
            st = torch.load(opt_path, map_location=self.device, weights_only=False)
            self.optimizer.load_state_dict(st["optimizer"])
            self._torch_gen.set_state(st["torch_gen"])
        rep = os.path.join(path, "neural_linear_replay.npz")
        if os.path.exists(rep):
            with np.load(rep) as z:
                self._X, self._A, self._R = z["X"], z["A"], z["R"]
                self._since_refit, self.refits = int(z["since"]), int(z["refits"])

    def export_onnx(self, path: str) -> None:
        """Discrete only: exports context -> [K] posterior-mean rewards (argmax to act).
        The continuous greedy action is a search, not a single graph."""
        if not self.discrete:
            raise NotImplementedError("continuous NeuralLinear acts by searching over actions; "
                                      "export the reward model and search at deployment instead")
        import torch
        import torch.nn as nn
        theta = torch.as_tensor(self.stats.theta, dtype=torch.float32)

        class _Greedy(nn.Module):
            def __init__(self, body, theta):
                super().__init__()
                self.body = body
                self.register_buffer("theta", theta)

            def forward(self, x):
                f = self.body(x)
                f = torch.cat([f, torch.ones(f.shape[0], 1, dtype=f.dtype)], dim=1)
                return f @ self.theta.T

        model = _Greedy(self.body.cpu(), theta).eval()
        torch.onnx.export(model, torch.zeros(1, self.context_dim), path,
                          input_names=["context"], output_names=["expected_reward"],
                          dynamic_axes={"context": {0: "batch"}, "expected_reward": {0: "batch"}},
                          opset_version=17)
        self.body.to(self.device)
