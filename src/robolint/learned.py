"""--learned: episodes the rest of the dataset disagrees with.

A few small policies (state -> action) are trained on every episode without errors. A demonstration
whose actions contradict what the others do in the same situations (a wrong placement, an
inconsistent strategy, a mislabeled take) stays poorly fit, while ordinary variation is learned.
Each episode's fit error is standardized within each policy and averaged over the policies;
episodes far above the rest (robust score above 6 by default: well beyond ordinary variation, so
false alarms stay rare) get a POLICY_OUTLIER warning.

On robolint's controlled benchmark (planted faults rules cannot see, 6 datasets x 4 training runs),
dropping the episodes this signal ranks worst raised a behavior-cloning policy's task success by
4.6 points with no clean episode dropped; after robolint's errors were dropped first, dropping the
worst 15% of the rest raised it by 8.9 points (of 11.7 possible), again with no clean episode dropped. It reads only the state and action columns, so faults
visible only in camera images are out of its reach.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .dataset import Dataset
from .findings import Finding, Severity

MIN_EPISODES = 20
FRAMES_PER_EPISODE = 400  # frames sampled from each episode, for speed on long recordings
MAX_TRAIN_FRAMES = 200_000


class _MLP:
    def __init__(self, sizes: list[int], rng: np.random.Generator):
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x: np.ndarray):
        hs = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b, strict=True)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)
            hs.append(x)
        return x, hs

    def fit(self, X: np.ndarray, Y: np.ndarray, rng: np.random.Generator, steps: int, batch: int = 256):
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        for t in range(1, steps + 1):
            idx = rng.integers(0, len(X), batch)
            out, hs = self.forward(X[idx])
            g = 2 * (out - Y[idx]) / batch
            gW, gb = [None] * len(self.W), [None] * len(self.b)
            for i in range(len(self.W) - 1, -1, -1):
                gW[i], gb[i] = hs[i].T @ g, g.sum(0)
                if i:
                    g = (g @ self.W[i].T) * (hs[i] > 0)
            for k, (p, gr) in enumerate(zip(params, gW + gb, strict=True)):
                m[k] = 0.9 * m[k] + 0.1 * gr
                v[k] = 0.999 * v[k] + 0.001 * gr * gr
                p -= 1e-3 * (m[k] / (1 - 0.9**t)) / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)


def _episode_xy(ds: Dataset, ep, rng) -> tuple[np.ndarray, np.ndarray] | None:
    fr = ep.frames
    if "action" not in fr or "observation.state" not in fr:
        return None
    a = np.asarray(fr["action"], dtype=np.float64)
    s = np.asarray(fr["observation.state"], dtype=np.float64)
    a = a.reshape(len(a), -1)
    s = s.reshape(len(s), -1)
    n = min(len(a), len(s))
    if n < 2:
        return None
    idx = np.arange(n) if n <= FRAMES_PER_EPISODE else np.sort(rng.choice(n, FRAMES_PER_EPISODE, replace=False))
    x, y = s[idx], a[idx]
    ok = np.all(np.isfinite(x), 1) & np.all(np.isfinite(y), 1)
    return (x[ok], y[ok]) if ok.sum() >= 2 else None


def scores(ds: Dataset, skip: set[int], n_models: int = 3, steps: int = 2000, seed: int = 0) -> dict[int, float]:
    """Episode -> standardized fit error averaged over `n_models` policies (higher = more at odds
    with the rest of the data). Episodes in `skip` are left out of training and scoring."""
    rng = np.random.default_rng(seed)
    data = {}
    for ep in ds.episodes:
        if ep.index in skip:
            continue
        xy = _episode_xy(ds, ep, rng)
        if xy is not None:
            data[ep.index] = xy
    if len(data) < MIN_EPISODES:
        return {}
    eps = sorted(data)
    X = np.concatenate([data[e][0] for e in eps])
    Y = np.concatenate([data[e][1] for e in eps])
    owner = np.concatenate([np.full(len(data[e][0]), j) for j, e in enumerate(eps)])
    xm, xs = X.mean(0), X.std(0) + 1e-6
    ym, ys = Y.mean(0), Y.std(0) + 1e-6
    Xn, Yn = (X - xm) / xs, (Y - ym) / ys
    total = np.zeros(len(eps))
    for k in range(n_models):
        r = np.random.default_rng(seed + 1 + k)
        tr = np.arange(len(Xn)) if len(Xn) <= MAX_TRAIN_FRAMES else r.choice(len(Xn), MAX_TRAIN_FRAMES, replace=False)
        net = _MLP([Xn.shape[1], 128, 128, Yn.shape[1]], r)
        net.fit(Xn[tr], Yn[tr], r, steps)
        err = np.empty(len(Xn))
        for s in range(0, len(Xn), 65536):
            out, _ = net.forward(Xn[s : s + 65536])
            err[s : s + 65536] = ((out - Yn[s : s + 65536]) ** 2).mean(1)
        per = np.bincount(owner, err) / np.bincount(owner)
        med = np.median(per)
        mad = np.median(np.abs(per - med)) * 1.4826 + 1e-12
        total += (per - med) / mad
    return {e: float(v) for e, v in zip(eps, total / n_models, strict=True)}


def check(ds: Dataset, skip: set[int], threshold: float = 6.0, top: float = 0.0) -> Iterator[Finding]:
    """Flag episodes scoring above `threshold`, and also the worst `top` share of them (0.15 = 15%):
    ranking finds contradicting demos that a fixed cutoff misses once extreme outliers dominate."""
    sc = scores(ds, skip)
    if not sc:
        if len(ds.episodes) - len(skip) < MIN_EPISODES:
            yield Finding(
                "LEARNED_SKIPPED",
                Severity.INFO,
                f"--learned needs at least {MIN_EPISODES} episodes without errors and with state and action",
            )
        return
    vals = np.array(list(sc.values()))
    ranked = sorted(sc, key=sc.get, reverse=True)
    worst = set(ranked[: int(round(top * len(ranked)))])
    for e, v in sorted(sc.items()):
        if v > threshold or e in worst:
            pct = float((vals < v).mean() * 100)
            yield Finding(
                "POLICY_OUTLIER",
                Severity.WARNING,
                f"the rest of the dataset disagrees with this episode's actions: a policy trained on the "
                f"data fits it worse than {pct:.0f}% of episodes (score {v:.1f}); review it, it may show "
                "the task done wrong or inconsistently",
                episode=e,
                details={"score": round(v, 3), "threshold": threshold, "in_worst_share": e in worst},
            )
