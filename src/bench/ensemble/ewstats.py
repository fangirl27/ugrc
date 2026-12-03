"""Statistics for the early-warning analysis (D-041, D-042).

Path-bootstrapped AUROC
    Cells (path, t) carry a score and a label (1 positive, 0 negative). Resampling
    paths with counts c_p turns the Mann-Whitney AUROC into

        AUROC(c) = c' M c / ((c . n1) (c . n0)),

    where M[p, q] counts pairs (positive cell of path p, negative cell of path q) with
    the positive scored higher, ties counting one half, and n1, n0 are the per-path
    numbers of positive and negative cells. M is built once (exactly, with ties), so
    every bootstrap replicate is a quadratic form. With c = 1 this is exactly
    metrics.early_warning.auroc (tested). The same resample matrix is used for every
    score, so differences between signals are paired.

Time-matched (stratified) AUROC (D-073)
    Cells also carry a stratum (the decision step t). Only pairs of a positive and a
    negative cell in the same stratum are compared, so a signal that merely drifts
    with calendar time (expanding windows, warm-ups, refits) cannot score above 0.5.
    With N[p, q] the number of same-stratum (positive of p, negative of q) pairs,

        AUROC(c) = c' M c / c' N c,

    which reduces to the formula above when there is a single stratum.

Logistic regression
    Newton's method on the ridge-penalised log likelihood, predictors standardised by
    the training mean and std (the intercept is not penalised).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg.blas import dgemm


def matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A @ B through SciPy's BLAS. Some NumPy builds have none, which makes the 2000-path
    bootstrap 250 times slower. Pair counts and path counts are integers or halves far
    below 2^53, so both routes are exact and identical (tested)."""
    return dgemm(1.0, np.asarray(A, float).T, np.asarray(B, float).T, trans_a=1, trans_b=1)


# ------------------------------------------------------------------ AUROC
def pair_matrix(score: np.ndarray, label: np.ndarray, path: np.ndarray, n_paths: int) -> np.ndarray:
    """M[p, q] as above. score/label/path are 1-D over cells; label in {0, 1};
    non-finite scores must already be removed."""
    s = np.asarray(score, float)
    y = np.asarray(label)
    pth = np.asarray(path, np.int64)
    if not np.all(np.isfinite(s)):
        raise ValueError("drop non-finite scores first")
    pos = y == 1
    ps, pp = s[pos], pth[pos]
    M = np.zeros((n_paths, n_paths))
    neg_s, neg_p = s[~pos], pth[~pos]
    order = np.lexsort((neg_s, neg_p))                 # by path, then score
    neg_s, neg_p = neg_s[order], neg_p[order]
    bounds = np.searchsorted(neg_p, np.arange(n_paths + 1))
    for q in range(n_paths):
        a, b = bounds[q], bounds[q + 1]
        if a == b:
            continue
        nq = neg_s[a:b]
        lt = np.searchsorted(nq, ps, "left")
        le = np.searchsorted(nq, ps, "right")
        M[:, q] = np.bincount(pp, weights=lt + 0.5 * (le - lt), minlength=n_paths)
    return M


def path_counts(label: np.ndarray, path: np.ndarray, n_paths: int) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(label)
    pth = np.asarray(path, np.int64)
    return (np.bincount(pth[y == 1], minlength=n_paths).astype(float),
            np.bincount(pth[y == 0], minlength=n_paths).astype(float))


def resample_counts(n_paths: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, P) multinomial path counts, one row per bootstrap replicate."""
    rng = np.random.default_rng(seed)
    C = np.empty((n_boot, n_paths))
    for b in range(n_boot):
        C[b] = np.bincount(rng.integers(0, n_paths, n_paths), minlength=n_paths)
    return C


def auroc_from_pairs(M: np.ndarray, n1: np.ndarray, n0: np.ndarray, C: np.ndarray | None = None) -> np.ndarray:
    """AUROC for the full sample (C None) or per replicate row of C."""
    if C is None:
        C = np.ones((1, M.shape[0]))
    num = np.einsum("bp,bp->b", matmul(C, M), C)
    den = (C @ n1) * (C @ n0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


@dataclass(frozen=True)
class AurocBoot:
    estimate: float
    reps: np.ndarray        # (n_boot,)


def auroc_boot(score, label, path, n_paths: int, C: np.ndarray) -> AurocBoot:
    s = np.asarray(score, float)
    keep = np.isfinite(s) & (np.asarray(label) >= 0)
    lab, pth = np.asarray(label)[keep], np.asarray(path)[keep]
    M = pair_matrix(s[keep], lab, pth, n_paths)
    n1, n0 = path_counts(lab, pth, n_paths)
    return AurocBoot(float(auroc_from_pairs(M, n1, n0)[0]), auroc_from_pairs(M, n1, n0, C))


def stratified_pair_matrices(score, label, stratum, path, n_paths: int) -> tuple[np.ndarray, np.ndarray]:
    """(M, N) for the stratified AUROC; inputs 1-D over cells with finite scores and
    labels in {0, 1}. When each path holds at most one positive and one negative
    cell per stratum (true for (path, t) cells, and for a shock scenario paired with
    its control) a fast block update is used; otherwise pairs are accumulated one by one."""
    s = np.asarray(score, float)
    y = np.asarray(label)
    st = np.asarray(stratum, np.int64)
    pth = np.asarray(path, np.int64)
    if not np.all(np.isfinite(s)):
        raise ValueError("drop non-finite scores first")
    M = np.zeros((n_paths, n_paths))
    N = np.zeros((n_paths, n_paths))
    order = np.argsort(st, kind="stable")
    s, y, st, pth = s[order], y[order], st[order], pth[order]
    cuts = np.flatnonzero(np.diff(st)) + 1
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(st)]):
        yy = y[a:b]
        pos, neg = yy == 1, yy == 0
        if not pos.any() or not neg.any():
            continue
        ps, pp = s[a:b][pos], pth[a:b][pos]
        ns, nq = s[a:b][neg], pth[a:b][neg]
        g = (ps[:, None] > ns[None, :]) + 0.5 * (ps[:, None] == ns[None, :])
        if len(np.unique(pp)) == len(pp) and len(np.unique(nq)) == len(nq):
            ix = np.ix_(pp, nq)                        # fast path: one cell per path and class
            M[ix] += g
            N[ix] += 1.0
        else:
            np.add.at(M, (pp[:, None], nq[None, :]), g)
            np.add.at(N, (pp[:, None], nq[None, :]), 1.0)
    return M, N


def auroc_boot_stratified(score, label, stratum, path, n_paths: int, C: np.ndarray,
                          cross_path_only: bool = False) -> AurocBoot:
    """Path-bootstrapped AUROC comparing only cells in the same stratum (D-073).

    cross_path_only drops pairs whose positive and negative share a path index. Use it
    when negatives come from a control on the same paths: a shock path against its own
    counterfactual is a near-deterministic pair, and a resampled path enters c_p^2
    times (E = 2 rather than 1), so keeping those pairs biases the bootstrap upward."""
    s = np.asarray(score, float)
    keep = np.isfinite(s) & (np.asarray(label) >= 0)
    M, N = stratified_pair_matrices(s[keep], np.asarray(label)[keep], np.asarray(stratum)[keep],
                                    np.asarray(path)[keep], n_paths)
    if cross_path_only:
        np.fill_diagonal(M, 0.0)
        np.fill_diagonal(N, 0.0)

    def q(Cm):
        num = np.einsum("bp,bp->b", matmul(Cm, M), Cm)
        den = np.einsum("bp,bp->b", matmul(Cm, N), Cm)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    return AurocBoot(float(q(np.ones((1, n_paths)))[0]), q(C))


def ci(reps: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    r = np.asarray(reps, float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan"), float("nan")
    q = (1 - level) / 2
    return (float(np.quantile(r, q, method="inverted_cdf")), float(np.quantile(r, 1 - q, method="inverted_cdf")))


# ------------------------------------------------------------------ alarm thresholds
def alarm_threshold(neg_scores, rate: float) -> tuple[float | None, float, float]:
    """(threshold or None, realised false-alarm rate, raw quantile) from negative-cell
    scores (D-041, D-070). The threshold is the (1 - rate) quantile; alarms need
    s > threshold. If no negative exceeds it (the quantile sits on the maximum or on
    an atom holding more than `rate` of the mass) it could never fire, and None is
    returned instead of a threshold."""
    v = np.asarray(neg_scores, float)
    v = v[np.isfinite(v)]
    q = float(np.quantile(v, 1 - rate, method="inverted_cdf"))
    realised = float((v > q).mean())
    return (q if realised > 0 else None), realised, q


# ------------------------------------------------------------------ logistic regression
@dataclass(frozen=True)
class Logit:
    features: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray        # (k + 1,), intercept first, on standardised features
    n_iter: int

    def score(self, X: np.ndarray) -> np.ndarray:
        """Linear predictor (monotone in the probability, so enough for AUROC)."""
        Z = (np.asarray(X, float) - self.mean) / self.std
        return self.coef[0] + Z @ self.coef[1:]

    def to_dict(self) -> dict:
        return {"features": list(self.features), "mean": self.mean.tolist(), "std": self.std.tolist(),
                "coef": self.coef.tolist(), "n_iter": self.n_iter}

    @classmethod
    def from_dict(cls, d: dict) -> "Logit":
        return cls(tuple(d["features"]), np.array(d["mean"]), np.array(d["std"]), np.array(d["coef"]),
                   int(d["n_iter"]))


def fit_logit(X: np.ndarray, y: np.ndarray, features, ridge: float, max_iter: int = 100,
              tol: float = 1e-10) -> Logit:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if not np.all(np.isfinite(X)):
        raise ValueError("non-finite predictors")
    mean, std = X.mean(axis=0), X.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    Z = np.column_stack([np.ones(len(X)), (X - mean) / std])
    k = Z.shape[1]
    pen = np.full(k, ridge)
    pen[0] = 0.0
    b = np.zeros(k)
    b[0] = np.log(y.mean() / (1 - y.mean()))

    def objective(beta):
        eta = Z @ beta
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * np.sum(pen * beta * beta))

    f = objective(b)
    for it in range(1, max_iter + 1):
        eta = Z @ b
        p = 0.5 * (1.0 + np.tanh(0.5 * eta))               # stable logistic
        g = Z.T @ (y - p) - pen * b
        H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(pen)
        step = np.linalg.solve(H, g)
        a = 1.0
        while True:                                        # backtracking: never decrease the objective
            f_new = objective(b + a * step)
            if f_new >= f - 1e-12 or a < 1e-8:
                break
            a *= 0.5
        b, f = b + a * step, f_new
        if np.max(np.abs(a * step)) < tol:
            break
    return Logit(tuple(features), mean, std, b, it)
