"""
Guided genetic-programming search over typed expressions.

* **Initial population** is biased by what discovery already measured
  (``Hints``): a time order with persistence favours temporal operators,
  changing variance favours ``rstd`` / ``diff``, non-linear signal favours
  unary non-linear operators, interactions favour ``mul`` / ``div`` -- and the
  strongest single features are drawn more often as leaves. A share of the
  population is unbiased (exploration).
* **Variation**: subtree replacement, operator swap (same arity), parameter
  change, wrapping in / unwrapping a unary operator, and crossover (a subtree
  of one parent grafted into the other).
* **Every child** is canonicalised, type- and leakage-checked by the grammar,
  deduplicated by canonical hash, evaluated, rejected when degenerate, and
  rejected when it duplicates a raw feature or a better-or-simpler pool member
  numerically (``near_duplicate`` on fingerprints; monotone equivalence counts
  for tree probes and single-column expressions).
* **Operator-family bandit**: each generation allocates new random subtrees to
  operator families in proportion to a softmax of the family's best screening
  scores so far (deterministic given the seed).

Fitness is the residual screening score only (``screening.screen``) -- a
ranking device; nothing here decides acceptance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .canonical import canonicalize, tree_hash
from .evaluate import EvalCache, evaluate, is_degenerate
from .grammar import OPS, Context, GrammarError, Info, Node, check, family_of
from .screening import Projector, raw_matrix, screen

DUP_COS = 0.999          # |cosine| of standardised fingerprints at or above this = same information
TIE = 0.005              # screening scores closer than this are ties: the simpler expression ranks first


def unit_fingerprint(v: np.ndarray, ref: np.ndarray, monotone: bool = False) -> np.ndarray:
    """Standardised values on the reference rows (ranks when ``monotone``), NaN -> 0, unit length."""
    x = np.asarray(v, dtype=np.float64)[ref]
    ok = np.isfinite(x)
    out = np.zeros(len(x))
    if ok.sum() >= 2:
        z = x[ok]
        if monotone:
            z = np.argsort(np.argsort(z, kind="stable"), kind="stable").astype(np.float64)
        sd = z.std()
        if sd > 0:
            out[ok] = (z - z.mean()) / sd
    nrm = np.linalg.norm(out)
    return out / nrm if nrm > 0 else out


def core_of(n: Node) -> Node:
    """Strip outer non-temporal unary wrappers (tanh(sqrt(e)) -> e): the idea of an expression."""
    while n.op in OPS and OPS[n.op].arity == 1 and not OPS[n.op].temporal:
        n = n.args[0]
    return n

FAMILY_OPS = {
    "arith": ("add", "sub", "mul", "div"),
    "minmax": ("min", "max"),
    "nonlinear": ("log1p", "sqrt", "tanh", "square", "abs"),
    "temporal": ("lag", "diff", "rmean", "rstd", "rmin", "rmax"),
}


@dataclass
class Hints:
    temporal: bool = False            # rows have a time order and features are persistent
    variance: bool = False            # changing variance / volatility clustering detected
    nonlinear: bool = False           # landmarks or trials showed non-linear structure
    interactions: bool = False        # depth-3 tree beat a stump
    top_columns: Sequence[str] = ()   # strongest single features first


@dataclass
class Candidate:
    node: Node
    hash: str
    family: str
    info: Info
    score: float
    parts: Dict[str, float]
    fp: np.ndarray = field(repr=False)                 # unit fingerprint (values)
    core: str = ""                                      # hash of the expression without outer unary wrappers

    @property
    def text(self) -> str:
        return str(self.node)


@dataclass
class SearchStats:
    generated: int = 0
    invalid: int = 0
    duplicate_tree: int = 0
    degenerate: int = 0
    duplicate_value: int = 0
    evaluated: int = 0
    family_best: Dict[str, float] = field(default_factory=dict)


class ExpressionSearch:
    def __init__(self, ctx: Context, cache: EvalCache, R: np.ndarray, ref_rows: np.ndarray, rng: np.random.Generator,
                 hints: Hints, raw_columns: Sequence[str], monotone_probe: bool = False,
                 rows: Optional[np.ndarray] = None):
        """``rows``: the rows of ``cache.table`` that form the search partition (all rows when None).
        ``R`` and ``ref_rows`` are indexed within those rows. Expressions are evaluated on the whole table
        (features only, past-only operators) and then restricted to ``rows``."""
        self.ctx, self.cache, self.R, self.ref, self.rng, self.hints = ctx, cache, R, ref_rows, rng, hints
        self.rows = rows
        self.monotone_probe = monotone_probe
        self.leaves = [c for c in ctx.columns]
        top = [c for c in hints.top_columns if c in ctx.columns]
        self.leaf_w = np.array([3.0 if c in top[:5] else 1.0 for c in self.leaves])
        self.leaf_w /= self.leaf_w.sum()
        raw = [c for c in raw_columns if c in ctx.columns]
        self.raw_fp_rank = {c: unit_fingerprint(self.values(Node.col(c)), ref_rows, monotone=True) for c in raw}
        Z = raw_matrix(cache.table, raw)
        self.projector = Projector(Z if rows is None else Z[rows])
        self.pool: Dict[str, Candidate] = {}
        self._fp_mat = np.zeros((0, len(ref_rows)))
        self._fp_keys: List[str] = []
        self.stats = SearchStats()
        self.family_scores: Dict[str, List[float]] = {f: [] for f in FAMILY_OPS}

    def values(self, node: Node) -> np.ndarray:
        v = evaluate(node, self.cache)
        return v if self.rows is None else v[self.rows]

    # ------------------------------------------------------------------ random trees
    def _op_weights(self, bias: bool) -> Tuple[List[str], np.ndarray]:
        ops = [o for o in OPS if self.ctx.temporal or not OPS[o].temporal]
        w = np.ones(len(ops))
        if bias:
            h = self.hints
            for i, o in enumerate(ops):
                fam = OPS[o].family
                if fam == "temporal" and h.temporal:
                    w[i] *= 3.0
                if o in ("rstd", "diff") and h.variance:
                    w[i] *= 3.0
                if fam == "nonlinear" and h.nonlinear:
                    w[i] *= 2.0
                if o in ("mul", "div") and (h.interactions or h.nonlinear):
                    w[i] *= 3.0
                w[i] *= self._bandit(fam)
        return ops, w / w.sum()

    def _bandit(self, fam: str) -> float:
        scores = {f: (max(s) if s else None) for f, s in self.family_scores.items()}
        known = [v for v in scores.values() if v is not None]
        if not known or scores.get(fam) is None:
            return 1.0
        spread = (max(known) - min(known)) or 1.0
        return float(math.exp(2.0 * (scores[fam] - max(known)) / spread)) + 0.25      # floor keeps exploring

    def random_tree(self, max_depth: int, bias: bool = True) -> Node:
        if max_depth <= 1 or self.rng.random() < 0.25:
            return Node.col(self.leaves[int(self.rng.choice(len(self.leaves), p=self.leaf_w))])
        ops, w = self._op_weights(bias)
        o = ops[int(self.rng.choice(len(ops), p=w))]
        spec = OPS[o]
        args = tuple(self.random_tree(max_depth - 1, bias) for _ in range(spec.arity))
        param = int(self.rng.choice(spec.params)) if spec.temporal else None
        return Node(o, args, param)

    # ------------------------------------------------------------------ variation
    @staticmethod
    def _paths(n: Node, prefix=()) -> List[Tuple[int, ...]]:
        out = [prefix]
        for i, a in enumerate(n.args):
            out += ExpressionSearch._paths(a, prefix + (i,))
        return out

    @staticmethod
    def _get(n: Node, path) -> Node:
        for i in path:
            n = n.args[i]
        return n

    @staticmethod
    def _set(n: Node, path, sub: Node) -> Node:
        if not path:
            return sub
        i = path[0]
        args = list(n.args)
        args[i] = ExpressionSearch._set(args[i], path[1:], sub)
        return Node(n.op, tuple(args), n.param)

    def mutate(self, n: Node) -> Node:
        paths = self._paths(n)
        p = paths[int(self.rng.integers(len(paths)))]
        target = self._get(n, p)
        kind = self.rng.random()
        if kind < 0.35:                                           # replace a subtree
            return self._set(n, p, self.random_tree(int(self.rng.integers(1, 3))))
        if kind < 0.55 and target.op in OPS:                      # swap operator, same arity
            spec = OPS[target.op]
            same = [o for o, s in OPS.items() if s.arity == spec.arity and o != target.op
                    and (self.ctx.temporal or not s.temporal)]
            if same:
                o = same[int(self.rng.integers(len(same)))]
                param = int(self.rng.choice(OPS[o].params)) if OPS[o].temporal else None
                return self._set(n, p, Node(o, target.args, param))
        if kind < 0.7 and target.op in OPS and OPS[target.op].temporal:
            return self._set(n, p, Node(target.op, target.args, int(self.rng.choice(OPS[target.op].params))))
        if kind < 0.85:                                           # wrap in a unary operator
            ops = [o for o, s in OPS.items() if s.arity == 1 and (self.ctx.temporal or not s.temporal)]
            o = ops[int(self.rng.integers(len(ops)))]
            param = int(self.rng.choice(OPS[o].params)) if OPS[o].temporal else None
            return self._set(n, p, Node(o, (target,), param))
        if target.op in OPS and OPS[target.op].arity == 1:        # unwrap
            return self._set(n, p, target.args[0])
        return self._set(n, p, self.random_tree(2))

    def crossover(self, a: Node, b: Node) -> Node:
        pa = self._paths(a)
        pb = self._paths(b)
        return self._set(a, pa[int(self.rng.integers(len(pa)))], self._get(b, pb[int(self.rng.integers(len(pb)))]))

    # ------------------------------------------------------------------ evaluation
    def consider(self, raw: Node) -> Optional[Candidate]:
        self.stats.generated += 1
        node = canonicalize(raw)
        if node.op in ("col", "const"):
            self.stats.invalid += 1
            return None
        try:
            info = check(node, self.ctx)
        except GrammarError:
            self.stats.invalid += 1
            return None
        h = tree_hash(node)
        if h in self.pool:
            self.stats.duplicate_tree += 1
            return None
        v = self.values(node)
        if is_degenerate(v):
            self.stats.degenerate += 1
            return None
        # information the raw features do not already carry: a linear combination of raw columns
        # (x + x, 2*x, x0 - x1) residualises to nothing; e + x3 collapses onto e
        rv = self.projector.residualise(v)
        if is_degenerate(rv):
            self.stats.duplicate_value += 1
            return None
        fp = unit_fingerprint(rv, self.ref)
        if self.monotone_probe and len(info.deps) == 1:
            c = info.deps[0]                                   # tree probes: a monotone transform of a column
            if abs(float(unit_fingerprint(v, self.ref, monotone=True) @ self.raw_fp_rank[c])) >= DUP_COS:
                self.stats.duplicate_value += 1
                return None
        score, parts = screen(rv, self.R)
        if len(self._fp_keys):
            sims = np.abs(self._fp_mat @ fp)
            dups = [self.pool[self._fp_keys[j]] for j in np.flatnonzero(sims >= DUP_COS)]
            if dups:                                          # same information as pool member(s)
                if all((info.complexity, -score) < (o.info.complexity, -o.score) for o in dups):
                    for o in dups:                            # simpler (then better) than all: replace them
                        self._remove(o.hash)
                else:
                    self.stats.duplicate_value += 1
                    return None
        cand = Candidate(node, h, family_of(node), info, score, parts, fp, tree_hash(core_of(node)))
        self.pool[h] = cand
        self._fp_mat = np.vstack([self._fp_mat, fp[None, :]])
        self._fp_keys.append(h)
        self.stats.evaluated += 1
        root = "temporal" if any(n.op in OPS and OPS[n.op].temporal for n in node.walk()) else (
            OPS[node.op].family)
        self.family_scores.setdefault(root, []).append(score)
        self.stats.family_best[root] = max(self.stats.family_best.get(root, 0.0), score)
        return cand

    def _remove(self, h: str) -> None:
        i = self._fp_keys.index(h)
        self._fp_mat = np.delete(self._fp_mat, i, axis=0)
        del self._fp_keys[i]
        del self.pool[h]

    def ranked(self, diverse: bool = True) -> List[Candidate]:
        """Best first; near-equal scores (within TIE) rank the simpler first; with ``diverse`` only the best
        member of each core idea (outer unary wrappers stripped) is kept."""
        out = sorted(self.pool.values(), key=lambda c: (-round(c.score / TIE), c.info.complexity, c.hash))
        if not diverse:
            return out
        seen, keep = set(), []
        for c in out:
            if c.core in seen:
                continue
            seen.add(c.core)
            keep.append(c)
        return keep

    def seed(self, nodes: Sequence[Node]) -> None:
        for n in nodes:
            self.consider(n)

    def run(self, *, population: int = 200, generations: int = 10, offspring: int = 200,
            explore_share: float = 0.25, max_evaluations: Optional[int] = None) -> List[Candidate]:
        budget = max_evaluations or (population + generations * offspring)
        tries = 0
        while len(self.pool) < population and tries < 20 * population:
            tries += 1
            self.consider(self.random_tree(int(self.rng.integers(2, self.ctx.max_depth + 1)),
                                           bias=self.rng.random() > explore_share))
        for _ in range(generations):
            if self.stats.generated >= budget * 3 or self.stats.evaluated >= budget:
                break
            parents = self.ranked(diverse=True)[: max(10, population // 4)]
            made = 0
            attempts = 0
            while made < offspring and attempts < 10 * offspring:
                attempts += 1
                r = self.rng.random()
                a = parents[int(self.rng.integers(len(parents)))].node
                if r < 0.45:
                    child = self.mutate(a)
                elif r < 0.85:
                    b = parents[int(self.rng.integers(len(parents)))].node
                    child = self.crossover(a, b)
                else:
                    child = self.random_tree(int(self.rng.integers(2, self.ctx.max_depth + 1)),
                                             bias=self.rng.random() > explore_share)
                if self.consider(child) is not None:
                    made += 1
        self.simplify(top=60)
        return self.ranked(diverse=True)

    def simplify(self, top: int = 60) -> None:
        """Score every proper sub-expression of the best candidates: GP grows trees, and a simpler piece that
        explains as much should win the tie (ranking prefers lower complexity within ``TIE``)."""
        for c in self.ranked(diverse=True)[:top]:
            for p in self._paths(c.node)[1:]:
                sub = self._get(c.node, p)
                if sub.op not in ("col", "const"):
                    self.consider(sub)
