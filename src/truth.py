"""True coefficients — used ONLY for scoring (never imported by the estimators
or the pipeline)."""
import numpy as np


def _vec(E, terms):
    """terms: {exponent tuple: coefficient} -> coefficient vector over rows of E."""
    v = np.zeros(len(E))
    idx = {tuple(int(t) for t in e): i for i, e in enumerate(E)}
    for e, c in terms.items():
        v[idx[e]] = c
    return v


def true_drift(name, E):
    """(k, d) matrix, columns = components alpha^i, over dictionary E."""
    if name == "double_well":
        return _vec(E, {(1,): 0.5, (3,): -1.0})[:, None]
    if name == "vdp":
        return np.stack([_vec(E, {(0, 1): 1.0}),
                         _vec(E, {(0, 1): 1.0, (2, 1): -1.0, (1, 0): -1.0})], axis=1)
    if name == "lorenz":
        return np.stack([_vec(E, {(0, 1, 0): 10.0, (1, 0, 0): -10.0}),
                         _vec(E, {(1, 0, 0): 28.0, (1, 0, 1): -1.0, (0, 1, 0): -1.0}),
                         _vec(E, {(1, 1, 0): 1.0, (0, 0, 1): -8.0 / 3.0})], axis=1)
    if name in ("ou", "ou_sel"):
        return _vec(E, {(1,): -1.0})[:, None]
    raise KeyError(name)


def true_diffusion(name, E, pairs):
    """(k, P) matrix of Sigma = sigma sigma^T / 2 coefficients, columns ordered as `pairs` (i >= j)."""
    cols = {}
    if name == "double_well":
        # sigma = 1 + x^2/4 -> Sigma = (1 + x^2/2 + x^4/16)/2
        cols[(0, 0)] = {(0,): 0.5, (2,): 0.25, (4,): 1.0 / 32}
    elif name == "vdp":
        # sigma = 1/2 diag(1 + 0.3 x2, 0.5 + 0.2 x1)
        cols[(0, 0)] = {(0, 0): 0.125, (0, 1): 0.075, (0, 2): 0.01125}
        cols[(1, 1)] = {(0, 0): 0.03125, (1, 0): 0.025, (2, 0): 0.005}
    elif name == "lorenz":
        # monomials in s_k = sin(x_k); sigma = [[1+s2,0,s1],[0,1+s3,0],[s1,0,1-s2]]
        cols[(0, 0)] = {(0, 0, 0): 0.5, (0, 1, 0): 1.0, (0, 2, 0): 0.5, (2, 0, 0): 0.5}
        cols[(1, 1)] = {(0, 0, 0): 0.5, (0, 0, 1): 1.0, (0, 0, 2): 0.5}
        cols[(2, 0)] = {(1, 0, 0): 1.0}
        cols[(2, 2)] = {(0, 0, 0): 0.5, (0, 1, 0): -1.0, (2, 0, 0): 0.5, (0, 2, 0): 0.5}
    elif name in ("ou", "ou_sel"):
        cols[(0, 0)] = {(0,): 0.125}
    else:
        raise KeyError(name)
    return np.stack([_vec(E, cols.get(p, {})) for p in pairs], axis=1)
