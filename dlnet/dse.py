"""Design space exploration at library scale (v2.14.0): learned predictors choose what to train.

Everything here is behind `--dse` (default: off). Parts:

  predictor  BANANAS (White, Neiswanger, Savani, AAAI 2021, arXiv:1910.11858): an ensemble of
             feed-forward networks over a PATH ENCODING of the architecture predicts the score;
             independent Thompson sampling (ITS, eq. 5.5) picks the next candidates.
  bohb       BOHB (Falkner, Klein, Hutter, ICML 2018, arXiv:1807.01774): two kernel density
             estimators, of the best 15 % and of the rest, rank configurations by l(x) / g(x).
  bohb       model-based Hyperband (see above): with `--scheduler hyperband`.
  lc         learning-curve features (Domhan, Springenberg, Hutter, IJCAI 2015: the pow3 curve
             c - a x^-alpha) and a ridge model of the final score, trained on stored curves.
  qd         quality-diversity archive: one elite per cell (family, size, cost).
  motifs     see dlnet/zoo/motifs.py.

Sources (ref/optimazeDL/OFFICIAL_CODE.md; licences in THIRD_PARTY.md):
  naszilla/bananas e2c12ade (Apache-2.0): acquisition_functions.py `its`, meta_neural_net.py
      (dense network, Adam, lr 0.01, epochs 200, batch 32).
  automl/HpBandSter 0ec0ce23 (BSD-3-Clause): config_generators/bohb.py (top_n_percent = 15,
      random_fraction = 1/3, min_points_in_model = dim + 1, min_bandwidth = 1e-3, good/bad split,
      the l / g criterion). Its KDE is statsmodels' KDEMultivariate (d8aa0ff5, BSD-3-Clause):
      product kernel, Gaussian for continuous and Aitchison-Aitken for unordered variables,
      bandwidth = the "normal reference" rule 1.06 s n^(-1/(4 + k)).

What is DLNet's own (not in the papers; marked "adaptation" where used):
  * The path encoding of a zoo spec tree (the papers' cells are small DAGs): one cell per element
    of the top-level sequence; a route is the tuple of op names through the cell; a residual
    wrapper adds the empty (skip) route; branches add their routes. Parameters are not encoded;
    log size and the training recipe are appended as numeric features. Vocabulary: the most
    frequent routes, truncated (the paper truncates by path length).
  * The finite pool: BANANAS mutates the best architectures to make candidates and BOHB samples
    from the KDE; DLNet scores a finite, already costed pool with the same acquisition values.
  * Targets are normalised per dataset and fidelity (min-max), so records of different datasets
    can be pooled; loss is MAE (the paper's final algorithm uses MAPE with a global bound).
  * Ensemble size 5 and layer count / width 10 x 20 follow the paper's text; epochs and batch
    follow the official default and are reduced in the benchmark (`scripts/bench_search_scale.py`).

NOT cross-checked: the numbers of initial observations (MIN_OBSERVATIONS = 10 is the number of
architectures BANANAS trains per iteration, Sec. 5; its t0 is not given in the text).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

FLAGS = ("motifs", "predictor", "bohb", "qd", "lc")
MAX_ROUTES = 64  # routes kept per cell (cross products of many branches explode)
MAX_LEN = 8  # longest route kept
MIN_OBSERVATIONS = 10  # BANANAS trains 10 architectures per iteration (Sec. 5)
TOP_N_PERCENT = 15  # HpBandSter bohb.py: top_n_percent
RANDOM_FRACTION = 1 / 3  # HpBandSter bohb.py: random_fraction
MIN_BANDWIDTH = 1e-3  # HpBandSter bohb.py: min_bandwidth


class LeakError(RuntimeError):
    """A prediction would have used the score of the candidate it predicts."""


def parse_flags(text: str | None) -> frozenset:
    """`--dse` value: "", "off", "all" or a comma list of FLAGS."""
    t = (text or "").strip().lower()
    if t in ("", "off"):
        return frozenset()
    if t == "all":
        return frozenset(FLAGS)
    got = [x.strip() for x in t.split(",") if x.strip()]
    bad = [x for x in got if x not in FLAGS]
    if bad:
        raise ValueError(
            f"unknown --dse part {bad[0]!r} (use off, all or any of {', '.join(FLAGS)})"
        )
    return frozenset(got)


def spearman(a, b) -> float:
    """Spearman rank correlation; 0.0 when undefined (fewer than 2 points, a constant)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2:
        return 0.0
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):  # ties share the mean rank
        m = x == v
        r[m] = r[m].mean()
    return r


# ---------------------------------------------------------------------------- encoding


def routes(node) -> list[tuple[str, ...]]:
    """Routes (tuples of op names) through a spec node. A residual wrapper adds the skip route ()."""
    if isinstance(node, list):
        return _seq([routes(c) for c in node])
    op = node.get("op")
    if op == "seq":
        return _seq([routes(c) for c in node["body"]])
    if op == "res":
        return _cap(routes(node["body"]) + [()])
    if op == "par":
        return _cap([r for b in node["branches"] for r in routes(b)])
    if op == "moe":
        e = node["experts"]
        if isinstance(e, dict):
            return routes(e["body"])
        return _cap([r for x in e for r in routes(x)])  # a list of experts: alternatives
    if op == "rep":
        return routes(node["body"])
    if op == "encdec":
        return _cap([(*_flat(routes(node["stages"])), node.get("dec", "unet"))])
    if op == "graph":
        merge = {"add", "cat", "concat", "mul"}
        names = tuple(n["op"] for n in node["nodes"] if n.get("op") not in merge)
        return [names[:MAX_LEN]]
    return [(op,)]


def _flat(rs):
    return rs[0] if rs else ()


def _cap(rs):
    return [r[:MAX_LEN] for r in rs[:MAX_ROUTES]]


def _seq(parts):
    out = [()]
    for p in parts:
        out = [a + b for a in out for b in p][:MAX_ROUTES]
    return _cap(out)


def cfg_paths(cfg: dict) -> set[tuple[str, ...]]:
    """The set of routes of every cell of a candidate (its path encoding, before the vocabulary)."""
    spec = cfg.get("spec")
    if spec is None:
        return {(f"family:{cfg.get('family', '?')}",)}
    cells = spec["body"] if spec.get("op") == "seq" else [spec]
    return {r for c in cells for r in routes(c) if r}


def numeric(cfg: dict) -> list[float]:
    """log10 params, log10 lr, log10 wd, log2 batch, log10(1 + leaf ops)."""
    from .zoo import leaf_ops

    spec = cfg.get("spec")
    n_ops = len(leaf_ops(spec)) if spec else 0
    return [
        math.log10(max(float(cfg.get("params") or 1), 1.0)),
        math.log10(max(float(cfg.get("lr") or 1e-3), 1e-12)),
        math.log10(max(float(cfg.get("wd") or 1e-4), 1e-12)),
        math.log2(max(float(cfg.get("batch") or 32), 1.0)),
        math.log10(1 + n_ops),
    ]


class Encoder:
    """Binary path features over a vocabulary, then the numeric features."""

    def __init__(self, size: int = 128):
        self.size = size
        self.vocab: list[tuple[str, ...]] = []

    def fit(self, cfgs) -> Encoder:
        from collections import Counter

        c = Counter(p for cfg in cfgs for p in cfg_paths(cfg))
        self.vocab = [p for p, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))][: self.size]
        self._index = {p: i for i, p in enumerate(self.vocab)}
        return self

    def encode(self, cfgs) -> np.ndarray:
        X = np.zeros((len(cfgs), len(self.vocab) + 5))
        for i, cfg in enumerate(cfgs):
            for p in cfg_paths(cfg):
                j = self._index.get(p)
                if j is not None:
                    X[i, j] = 1.0
            X[i, len(self.vocab) :] = numeric(cfg)
        return X


# ------------------------------------------------------------------------ BANANAS ensemble


class PathEnsemble:
    """Ensemble of feed-forward networks over the path encoding (BANANAS, Sec. 5).

    Paper: 10 layers of width 20, Adam with lr 0.01, MAE loss, an ensemble of 5 trained from
    different random initialisations and sample orders. Targets are scores in [0, 1] (higher is
    better); the network regresses the error 1 - score."""

    def __init__(self, members=5, layers=10, width=20, epochs=200, batch=32, lr=0.01, seed=0,
                 vocab=128):  # fmt: skip
        self.members, self.layers, self.width = members, layers, width
        self.epochs, self.batch, self.lr, self.seed, self.vocab = epochs, batch, lr, seed, vocab
        self.nets: list = []

    def fit(self, cfgs, y) -> PathEnsemble:
        import torch

        from . import core

        y = np.asarray(y, float)
        if len(cfgs) < 2:
            raise ValueError("a predictor needs at least 2 observations")
        self.enc = Encoder(self.vocab).fit(cfgs)
        X = self.enc.encode(cfgs)
        self.mu, self.sd = X.mean(0), core.spread(X)
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor(1.0 - y, dtype=torch.float32)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # tiny networks: thread start-up costs more than the maths
        try:
            self.nets = [self._train(Xt, yt, self.seed + m) for m in range(self.members)]
        finally:
            torch.set_num_threads(threads)
        return self

    def _train(self, Xt, yt, seed):
        import torch

        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        dims = [Xt.shape[1]] + [self.width] * self.layers
        mods = []
        for a, b in itertools.pairwise(dims):
            mods += [torch.nn.Linear(a, b), torch.nn.ReLU()]
        net = torch.nn.Sequential(*mods, torch.nn.Linear(self.width, 1))
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, betas=(0.9, 0.99))  # official betas
        n = len(Xt)
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g)  # a different sample order per member
            for i in range(0, n, self.batch):
                idx = perm[i : i + self.batch]
                loss = (net(Xt[idx]).squeeze(-1) - yt[idx]).abs().mean()  # MAE
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    def predict(self, cfgs) -> tuple[np.ndarray, np.ndarray]:
        """(mean score, std over the ensemble) per candidate; higher score = better."""
        import torch

        Xt = torch.tensor((self.enc.encode(cfgs) - self.mu) / self.sd, dtype=torch.float32)
        with torch.no_grad():
            p = np.stack([1.0 - n(Xt).squeeze(-1).numpy() for n in self.nets])
        return p.mean(0), (p.std(0, ddof=1) if len(p) > 1 else np.zeros(p.shape[1]))


def its(mean, std, rng) -> np.ndarray:
    """Independent Thompson sampling (BANANAS eq. 5.5; official acquisition_functions.py 'its'):
    one draw from N(mean, std^2) per candidate; the caller takes the best draws."""
    return rng.normal(np.asarray(mean, float), np.asarray(std, float))


def propose(mean, std, k: int, rng) -> np.ndarray:
    """Indices of the `k` candidates with the best ITS draws, best first."""
    s = its(mean, std, rng)
    return np.argsort(-s, kind="stable")[: max(int(k), 0)]


# ----------------------------------------------------------------------------- BOHB density


def normal_reference_bw(X: np.ndarray, min_bw: float = MIN_BANDWIDTH) -> np.ndarray:
    """statsmodels' "normal_reference" bandwidth 1.06 s n^(-1/(4 + k)), floored (HpBandSter)."""
    n, k = X.shape
    return np.maximum(1.06 * X.std(axis=0) * n ** (-1.0 / (4 + k)), min_bw)


class Kde:
    """Product-kernel density (statsmodels KDEMultivariate.pdf): Gaussian for 'c' variables,
    Aitchison-Aitken for 'u' (unordered discrete: levels coded 0..L-1, `levels[j]` = L)."""

    def __init__(self, data, var_type: str, bw=None, levels=None):
        self.data = np.asarray(data, float)
        self.var_type = var_type
        self.bw = normal_reference_bw(self.data) if bw is None else np.asarray(bw, float)
        self.levels = levels if levels is not None else np.array(
            [len(np.unique(self.data[:, j])) for j in range(len(var_type))])  # fmt: skip

    def pdf(self, x) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, float))
        out = np.empty(len(x))
        cont = np.array([t == "c" for t in self.var_type])
        for i, xi in enumerate(x):
            k = np.ones(len(self.data))
            for j, t in enumerate(self.var_type):
                h = self.bw[j]
                if t == "c":
                    k *= np.exp(-((self.data[:, j] - xi[j]) ** 2) / (2 * h * h)) / math.sqrt(
                        2 * math.pi
                    )
                elif self.levels[j] <= 1:
                    k *= (self.data[:, j] == xi[j]).astype(float)
                else:
                    same = self.data[:, j] == xi[j]
                    k *= np.where(same, 1 - h, h / (self.levels[j] - 1))
            out[i] = k.sum() / len(self.data) / np.prod(self.bw[cont])
        return out


@dataclass
class BohbModel:
    """l(x) = KDE of the best N %, g(x) = KDE of the rest (HpBandSter new_result)."""

    good: Kde
    bad: Kde
    n_good: int
    n_bad: int

    @staticmethod
    def needed(dim: int) -> int:
        """Observations at one budget before `fit` returns a model: dim + 1 in the good KDE and
        dim + 1 in the bad one (tested against `fit` itself)."""
        return 2 * (dim + 1)

    @classmethod
    def fit(cls, X, loss, var_type: str, top_n_percent: int = TOP_N_PERCENT):
        """None until each KDE has more than `dim` points: min_points_in_model = dim + 1 for the
        good set (HpBandSter), and the bad set is what remains, so `needed(dim)` = 2 (dim + 1)."""
        X, loss = np.asarray(X, float), np.asarray(loss, float)
        dim = X.shape[1]
        min_pts = dim + 1
        if len(X) <= min_pts - 1:
            return None
        n_good = max(min_pts, (top_n_percent * len(X)) // 100)
        n_bad = max(min_pts, ((100 - top_n_percent) * len(X)) // 100)
        idx = np.argsort(loss, kind="stable")
        good, bad = X[idx[:n_good]], X[idx[n_good : n_good + n_bad]]
        if len(good) <= dim or len(bad) <= dim:
            return None
        levels = np.array([len(np.unique(X[:, j])) for j in range(dim)])
        return cls(Kde(good, var_type, levels=levels), Kde(bad, var_type, levels=levels),
                   n_good, n_bad)  # fmt: skip

    def ei(self, x) -> np.ndarray:
        """l(x) / g(x): the expected-improvement criterion of BOHB is monotone in it (larger = better)."""
        return np.maximum(self.good.pdf(x), 1e-32) / np.maximum(self.bad.pdf(x), 1e-32)


def bohb_vector(cfg: dict) -> tuple[np.ndarray, str]:
    """BOHB's configuration vector of a candidate and its variable types: the architecture traits
    (unordered, 0/1) first, then log size, log FLOPs, log leaf count, log lr, log wd, log2 batch
    (continuous). Dimension 17 on the present traits, so a model needs 2 x (17 + 1) = 36 observations (`BohbModel.needed`)."""
    from .surrogate import config_vector

    x = config_vector(cfg)
    n_trait = len(x) - 3
    rec = [math.log10(max(float(cfg.get("lr") or 1e-3), 1e-12)),
           math.log10(max(float(cfg.get("wd") or 1e-4), 1e-12)),
           math.log2(max(float(cfg.get("batch") or 32), 1.0))]  # fmt: skip
    return np.array([*x, *rec], float), "u" * n_trait + "c" * (len(x) - n_trait + len(rec))


def bohb_order(model, pool_X, rng, random_fraction: float = RANDOM_FRACTION, picks=None):
    """Indices of a finite pool, best first by l / g; each slot is a random pick with probability
    `random_fraction` (HpBandSter get_config). No model: a random order (the Hyperband default).
    `picks` (a list, optional) receives True for each slot taken from the model, else False."""
    n = len(pool_X)
    if model is None:
        return rng.permutation(n)
    guided = list(np.argsort(-model.ei(pool_X), kind="stable"))
    random_left = list(rng.permutation(n))
    taken, out = set(), []
    for _ in range(n):
        random_pick = rng.random() < random_fraction
        i = next(j for j in (random_left if random_pick else guided) if j not in taken)
        taken.add(i)
        out.append(int(i))
        if picks is not None:
            picks.append(not random_pick)
    return np.array(out)


# --------------------------------------------------------------------------- learning curves


def fit_pow3(x, y) -> tuple[float, float, float]:
    """Least-squares pow3 learning curve y = c - a x^-alpha (Domhan et al. 2015, Table 1).
    One model by least squares, not the paper's MCMC over eleven curves (adaptation)."""
    import warnings

    from scipy.optimize import OptimizeWarning, curve_fit

    x, y = np.asarray(x, float), np.asarray(y, float)
    f = lambda t, c, a, al: c - a * t ** (-al)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)  # a flat curve has no covariance
        p, _ = curve_fit(f, x, y, p0=(y[-1] + 0.1, max(y[-1] - y[0], 0.1) + 0.1, 0.7),
                         bounds=([-np.inf, 0.0, 0.01], [np.inf, np.inf, 5.0]), maxfev=2000)  # fmt: skip
    return float(p[0]), float(p[1]), float(p[2])


def extrapolate(x, y, horizon: float) -> float:
    """Predicted score at `horizon` epochs; the last value when the curve cannot be fitted
    (fewer than 3 points, no rise, a failed fit) or the fit predicts a fall."""
    y = np.asarray(y, float)
    last = float(y[-1])
    if len(y) < 3 or y[-1] <= y[0] or np.ptp(y) < 1e-12:
        return last
    try:
        c, a, al = fit_pow3(x, y)
    except (RuntimeError, ValueError):
        return last
    return float(max(c - a * float(horizon) ** (-al), last))


def curve_features(
    val_last: float, loss, log_params: float, horizon: float | None = None
) -> list[float]:
    """Features of a partial run, all known at the end of a rung: the score then, TSE (the sum of
    the training losses, Ru et al. 2021), the last loss, the fall of the loss between the first and
    second half of the run, the loss extrapolated to `horizon` epochs with the pow3 curve of Domhan
    et al. 2015 (fitted to -loss, which rises), and log size. Zero-cost proxies join in `design`."""
    loss = np.asarray(loss, float)
    half = max(len(loss) // 2, 1)
    far = extrapolate(np.arange(1, len(loss) + 1), -loss, horizon or len(loss))
    return [float(val_last), float(loss.sum()), float(loss[-1]),
            float(loss[:half].mean() - loss[half:].mean() if len(loss) > half else 0.0),
            float(-far), float(log_params)]  # fmt: skip


class CurveModel:
    """Ridge regression of the final score on the curve features of a partial run."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y) -> CurveModel:
        X, y = np.asarray(X, float), np.asarray(y, float)
        if len(X) < 3:
            raise ValueError("a curve model needs at least 3 runs")
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.b0 = y.mean()
        self.w = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(Z.shape[1]), Z.T @ (y - self.b0))
        return self

    def predict(self, X) -> np.ndarray:
        return self.b0 + ((np.asarray(X, float) - self.mu) / self.sd) @ self.w


# ----------------------------------------------------------------------- quality-diversity


def cell_of(cfg: dict) -> tuple[str, int, int]:
    """Cell of a candidate: (family, size bin, cost bin); bins are half-decades of log10.

    family = the architecture traits of the spec that tell families apart (global / local
    attention, convolution, position awareness; `seeds.TRAITS`); a candidate without a spec
    (a classic family) is its own family."""
    from .seeds import traits

    if cfg.get("spec") is None:
        fam = str(cfg.get("family", "?"))
    else:
        key = traits(cfg) & {"global_attention", "local_attention", "local_conv", "position_aware"}
        fam = "+".join(sorted(key)) or "other"
    p = math.log10(max(float(cfg.get("params") or 1), 1.0))
    f = math.log10(max(float(cfg.get("flops") or 1), 1.0))
    return (fam, int(p * 2), int(f * 2))


class Archive:
    """MAP-Elites style archive (Mouret and Clune 2015, arXiv:1504.04909; not cross-checked):
    one elite, the best score, per cell. `select` draws round-robin over families, so that one
    family with many good members cannot fill the whole selection."""

    def __init__(self):
        self.cells: dict[tuple, tuple[dict, float]] = {}

    def add(self, cfg: dict, score: float) -> None:
        cell = cell_of(cfg)
        old = self.cells.get(cell)
        if old is None or score > old[1]:
            self.cells[cell] = (cfg, float(score))

    def select(self, n: int, rng) -> list[tuple[dict, float]]:
        by_family: dict[str, list] = {}
        for cell, (cfg, s) in sorted(self.cells.items(), key=lambda kv: -kv[1][1]):
            by_family.setdefault(cell[0], []).append((cfg, s))
        fams = [by_family[f] for f in sorted(by_family)]
        order = [int(i) for i in rng.permutation(len(fams))]
        out: list = []
        while len(out) < n and any(fams):
            for i in order:
                if fams[i] and len(out) < n:
                    out.append(fams[i].pop(0))
        return out

    def coverage(self, pool) -> float:
        """Share of the cells of `pool` (candidates) that hold an elite."""
        cells = {cell_of(c) for c in pool}
        return len(cells & set(self.cells)) / len(cells) if cells else 0.0


# ---------------------------------------------------------------------------- coverage


def coverage(cands, kind: str | None, ops: dict | None = None) -> dict:
    """Share of the registered ops, tags and input kinds that the candidates sampled.

    Registered = ops that accept the input kind `kind`. Sampled = ops that appear in the spec of
    some candidate. Reported in `leaderboard.json` (search_coverage.library)."""
    from .zoo import OPS, leaf_ops

    ops = OPS if ops is None else ops
    reg = {n for n, o in ops.items() if kind is not None and kind in o.kin}
    got = {n for c in cands if c.get("spec") for n in leaf_ops(c["spec"]) if n in reg}

    rep = {}
    ops_share = len(got) / len(reg) if reg else 0.0
    rep["ops"] = {"registered": len(reg), "sampled": len(got), "share": ops_share,
                  "missing": sorted(reg - got)}  # fmt: skip
    t_reg = {t for n in reg for t in ops[n].tags}
    t_got = {t for n in got for t in ops[n].tags}
    rep["tags"] = {"registered": len(t_reg), "sampled": len(t_got),
                   "share": len(t_got) / len(t_reg) if t_reg else 0.0}  # fmt: skip
    k_reg = {k for n in reg for k in ops[n].kin}
    k_got = {k for n in got for k in ops[n].kin}
    rep["kinds"] = {"registered": len(k_reg), "sampled": len(k_got),
                    "share": len(k_got) / len(k_reg) if k_reg else 0.0}  # fmt: skip
    # the map of the library (the Results page): per tag and per tensor kind, how many registered
    # ops there are and how many of them some candidate used; a cell with 0 sampled is empty
    rep["by_tag"] = {t: {"registered": sum(t in ops[n].tags for n in reg),
                         "sampled": sum(t in ops[n].tags for n in got)} for t in sorted(t_reg)}  # fmt: skip
    rep["by_kind"] = {k: {"registered": sum(k in ops[n].kin for n in reg),
                          "sampled": sum(k in ops[n].kin for n in got)} for k in sorted(k_reg)}  # fmt: skip
    return rep


# ------------------------------------------------------------- results store and the guide


@dataclass
class Obs:
    """One measured score of one candidate on one dataset at one fidelity (epochs).
    There is no test field: test scores never enter the store model."""

    cfg: dict
    dataset: str
    fidelity: int
    score: float
    loss: tuple = ()  # per-epoch training losses up to `fidelity` (learning-curve features)


_SLIM = ("spec", "family", "params", "lr", "wd", "batch")


def make_observations(pairs, fidelity: int, losses=None) -> list[dict]:
    """Store entries for [(candidate cfg, validation score)] measured after `fidelity` epochs.
    `losses`: optional {id(cfg): per-epoch training losses}."""
    out = []
    for c, v in pairs:
        if math.isfinite(v):
            o = {
                "cfg": {k: c[k] for k in _SLIM if k in c},
                "fidelity": int(fidelity),
                "val": float(v),
            }
            if losses and id(c) in losses:
                o["loss"] = [round(float(x), 5) for x in losses[id(c)]]
            out.append(o)
    return out


def observations_from_records(records, exclude: str | None = None) -> list[Obs]:
    """Observations of the meta-store records that carry them, without the dataset `exclude`."""
    out = []
    for r in records:
        if r.get("name") == exclude:
            continue
        for o in r.get("dse", []):
            out.append(Obs(o["cfg"], r.get("name", ""), int(o["fidelity"]), float(o["val"]),
                           tuple(o.get("loss", ()))))  # fmt: skip
    return out


def _key(cfg: dict) -> str:
    from .zoo import signature

    if cfg.get("spec") is not None:
        return signature(cfg["spec"])
    return f"{cfg.get('family')}|{cfg.get('params')}|{cfg.get('lr')}|{cfg.get('wd')}|{cfg.get('batch')}"


def _label(cfg: dict) -> str:
    return f"{cfg.get('family', '?')} ({cfg.get('origin', 'family')})"


def _minmax(v) -> np.ndarray:
    v = np.asarray(v, float)
    span = v.max() - v.min() if len(v) else 0.0
    return np.full(len(v), 0.5) if span < 1e-12 else (v - v.min()) / span


@dataclass
class SearchReport:
    """What the guided search did: proposals, predictions against measurements, budget."""

    flags: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    proposals: list = field(default_factory=list)
    fidelity_epochs: dict = field(default_factory=dict)
    guidance: dict = field(default_factory=dict)

    def guided(self, kind: str, slots: int, guided: int, have: int, need: int) -> None:
        """`guided` of `slots` proposals came from the model `kind`; `have` observations at the
        best fidelity against `need` for a model. Summed over calls, so 0 guided says so plainly."""
        g = self.guidance.setdefault(kind, {"slots": 0, "guided": 0, "have": 0, "need": need})
        g["slots"] += int(slots)
        g["guided"] += int(guided)
        g["have"] = max(g["have"], int(have))

    def predicted(self, cfg, fidelity, mean, std, stage="order") -> None:
        self.proposals.append({"stage": stage, "candidate": _label(cfg), "key": _key(cfg),
                               "fidelity": int(fidelity), "predicted": float(mean),
                               "std": float(std), "measured": None})  # fmt: skip

    def measured(self, cfg, fidelity, score) -> None:
        k = _key(cfg)
        for p in self.proposals:
            if p["key"] == k and p["fidelity"] == int(fidelity) and p["measured"] is None:
                p["measured"] = float(score)
                return

    def spent(self, fidelity, epochs) -> None:
        self.fidelity_epochs[int(fidelity)] = self.fidelity_epochs.get(int(fidelity), 0) + epochs

    def to_json(self) -> dict:
        done = [p for p in self.proposals if p["measured"] is not None]
        mae = rho = None
        if len(done) >= 2:
            norm = _minmax([p["measured"] for p in done])
            pred = np.array([p["predicted"] for p in done])
            mae = float(np.abs(pred - norm).mean())
            rho = spearman(pred, [p["measured"] for p in done])
        return {
            "flags": list(self.flags),
            "notes": list(self.notes),
            "proposals": [{k: v for k, v in p.items() if k != "key"} for p in self.proposals],
            "measured": len(done),
            "mae": mae,
            "spearman": rho,
            "budget_per_fidelity": {str(k): v for k, v in sorted(self.fidelity_epochs.items())},
            "guidance": {k: dict(v) for k, v in self.guidance.items()},
        }


class Guide:
    """Predictor state of one search: the store of OTHER datasets plus this run's observations.

    Leave-one-dataset-out by construction: store observations of `dataset` are dropped on entry.
    A candidate is never predicted from its own score at the same fidelity (LeakError); its score
    at a lower fidelity is a legal input of later predictions."""

    def __init__(self, store, dataset: str, seed: int = 0, members=5, layers=10, width=20,
                 epochs=200, batch=32, vocab=128):  # fmt: skip
        self.store = [o for o in store if o.dataset != dataset]
        self.dataset, self.seed = dataset, seed
        self.kw = {"members": members, "layers": layers, "width": width, "epochs": epochs,
                   "batch": batch, "vocab": vocab}  # fmt: skip
        self.observations: list[Obs] = []
        self.report = SearchReport()
        self._models: dict = {}

    def observe(self, cfg: dict, fidelity: int, score: float) -> None:
        self.observations.append(Obs(cfg, self.dataset, int(fidelity), float(score)))
        self.report.measured(cfg, fidelity, score)

    def _rows(self, fidelity: int):
        cfgs, y = [], []
        by_ds: dict[str, list[Obs]] = {}
        for o in self.store:
            if o.fidelity == fidelity:
                by_ds.setdefault(o.dataset, []).append(o)
        groups = [by_ds[k] for k in sorted(by_ds)]
        groups.append([o for o in self.observations if o.fidelity == fidelity])
        for g in groups:
            if g:
                cfgs += [o.cfg for o in g]
                y += list(_minmax([o.score for o in g]))
        return cfgs, np.array(y)

    def ready(self, fidelity: int) -> bool:
        return len(self._rows(fidelity)[0]) >= MIN_OBSERVATIONS

    def predict(self, cands, fidelity: int):
        own = {_key(o.cfg) for o in self.observations if o.fidelity == int(fidelity)}
        if any(_key(c) in own for c in cands):
            raise LeakError("a candidate cannot be predicted from its own score at this fidelity")
        cfgs, y = self._rows(fidelity)
        tag = (fidelity, len(cfgs))
        if tag not in self._models:
            self._models[tag] = PathEnsemble(seed=self.seed, **self.kw).fit(cfgs, y)
        return self._models[tag].predict(cands)

    def curve_pairs(self, fidelity: int):
        """(features, final z-score) of stored runs measured at `fidelity` with a loss curve and
        measured again at a higher fidelity (the target = the highest one), per dataset."""
        feats, targets = [], []
        by: dict = {}
        for o in self.store:
            by.setdefault((o.dataset, _key(o.cfg)), []).append(o)
        per_ds: dict = {}
        for (ds, _), obs in by.items():
            at = [o for o in obs if o.fidelity == fidelity and o.loss]
            top = max(obs, key=lambda o: o.fidelity)
            if at and top.fidelity > fidelity:
                per_ds.setdefault(ds, []).append((at[0], top.score))
        horizon = max((o.fidelity for o in self.store), default=fidelity)
        for ds in sorted(per_ds):
            rows = per_ds[ds]
            if len(rows) < 3:
                continue
            X = np.array(
                [
                    curve_features(
                        o.score,
                        o.loss,
                        math.log10(max(float(o.cfg.get("params") or 1), 1.0)),
                        horizon,
                    )
                    for o, _ in rows
                ]
            )
            y = np.array([t for _, t in rows])
            feats.append((X - X.mean(0)) / (X.std(0) + 1e-9))
            targets.append((y - y.mean()) / (y.std() + 1e-9))
        return (
            (np.vstack(feats), np.concatenate(targets), horizon) if feats else (None, None, horizon)
        )

    def curve_model(self, fidelity: int):
        """CurveModel from the store, or None (and a note) with fewer than MIN_OBSERVATIONS pairs."""
        X, y, horizon = self.curve_pairs(fidelity)
        if X is None or len(X) < MIN_OBSERVATIONS:
            self.report.notes.append(
                f"lc: fewer than {MIN_OBSERVATIONS} stored learning curves at {fidelity} epochs; "
                "fallback to validation-score promotion"
            )
            return None
        return CurveModel().fit(X, y), horizon

    def order(self, pool, fidelity: int, rng, take: int | None = None):
        """Indices of `pool`, best first by ITS draw of the ensemble; None (and a note in the
        report) when there are fewer than MIN_OBSERVATIONS observations: the caller keeps the
        present search. The first `take` (default all) are logged as proposals."""
        have = len(self._rows(fidelity)[0])
        n_slots = len(pool) if take is None else min(take, len(pool))
        if not self.ready(fidelity):
            self.report.guided("predictor", n_slots, 0, have, MIN_OBSERVATIONS)
            self.report.notes.append(
                f"predictor: fewer than {MIN_OBSERVATIONS} observations at {fidelity} epochs; "
                "fallback to the present search order"
            )
            return None
        self.report.guided("predictor", n_slots, n_slots, have, MIN_OBSERVATIONS)
        mean, std = self.predict(pool, fidelity)
        idx = propose(mean, std, len(pool), rng)
        for i in idx[:take]:
            self.report.predicted(pool[i], fidelity, mean[i], std[i])
        return idx
