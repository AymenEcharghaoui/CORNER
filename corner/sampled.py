"""
CORNER and CORNER-Full with sums over sampled states instead of the 2^K states.

Nodes are 0..K-1. Models are 0..L, with 0 = m_0 (least capable) and L = m_L (most capable).
"""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit


def contexts(K: int, perms) -> dict:
    """
    {(k, S): w} from permutations of the nodes, S as a 0/1 tuple over the nodes.
    """
    out: dict = {}
    for pi in perms:
        for pos, k in enumerate(pi):
            key = (int(k), tuple(int(j in pi[:pos]) for j in range(K)))
            out[key] = out.get(key, 0) + 1
    return {key: c / len(perms) for key, c in out.items()}


def all_contexts(K: int) -> dict:
    """
    {(k, S): w} for every node k and every set S of other nodes, w = |S|! (K - |S| - 1)! / K! (Shapley weights).
    """
    out = {}
    for k in range(K):
        for b in range(2 ** K):
            S = tuple((b >> j) & 1 for j in range(K))
            if not S[k]:
                out[(k, S)] = math.factorial(sum(S)) * math.factorial(K - sum(S) - 1) / math.factorial(K)
    return out


def path_assignments(ctx: dict, L: int) -> set:
    """
    The assignments to run for these contexts: a^S with each model m_0, ..., m_L on node k.
    """
    out = set()
    for k, S in ctx:
        a = [L * s for s in S]
        out.update(tuple(a[:k] + [l] + a[k + 1:]) for l in range(L + 1))
    return out


def terms(ctx: dict, mean, K: int, L: int):
    """
    The terms (k, l, c, w, dl, dL) of the fit as arrays, and phi. 
    mean(a) is the mean score of assignment a.
    """
    rows, phi = [], np.zeros(K)
    for (k, S), w in ctx.items():
        a = [L * s for s in S]
        base = mean(tuple(a))
        dL = mean(tuple(a[:k] + [L] + a[k + 1:])) - base
        phi[k] += w * dL
        rows += [(k, l, S, w, mean(tuple(a[:k] + [l] + a[k + 1:])) - base, dL) for l in range(1, L)]
    kk, ll, C, w, dl, dL = zip(*rows)
    return (np.array(kk), np.array(ll), np.array(C, dtype=float), np.array(w), np.array(dl), np.array(dL)), phi


class Corner:
    """
    K nodes, models 0..L, E the (j, k) pairs of the workflow DAG with j < k.
    """

    def __init__(self, K: int, L: int, E: tuple):
        self.K, self.L, self.E = K, L, tuple(E)
        if any(j >= k for j, k in self.E):
            raise ValueError("number the stages so that every edge (j, k) has j < k")
        # L = 2: a one-hot feature of the single intermediate model is constant, so it would duplicate the intercept alpha_k.
        # x_1 = 0 gives the same model, up to the small ridge penalty.
        self.X = np.zeros((L + 1, 1)) if L == 2 else np.r_[np.zeros((1, L - 1)), np.eye(L - 1), np.zeros((1, L - 1))]
        self.p = self.X.shape[1]
        self.dim = K + K * self.p + len(self.E)
        self.parents = [[(j, e) for e, (j, h) in enumerate(self.E) if h == k] for k in range(K)]

    def unpack(self, theta):
        K, p = self.K, self.p
        return theta[:K], theta[K:K + K * p].reshape(K, p), theta[K + K * p:]

    def design(self, kk, ll, C) -> np.ndarray:
        T, rows = len(kk), np.arange(len(kk))
        D = np.zeros((T, self.dim))
        D[rows, kk] = 1.0
        for q in range(self.p):
            D[rows, self.K + kk * self.p + q] = self.X[ll, q]
        for e, (j, h) in enumerate(self.E):
            D[:, self.K + self.K * self.p + e] = (kk == h) * C[:, j]
        return D

    def fit(self, data, tau: float = 1e-6, starts: int = 4, seed: int = 0):
        """
        theta-hat of the best start.
        """
        kk, ll, C, w, dl, dL = data
        D, sw, st = self.design(kk, ll, C), np.sqrt(w), np.sqrt(tau)
        ridge = st * np.eye(self.dim)

        def residual(theta):
            return np.r_[sw * (dl - expit(D @ theta) * dL), st * theta]

        def jacobian(theta):
            p = expit(D @ theta)
            return np.r_[-(sw * dL * p * (1 - p))[:, None] * D, ridge]

        rng = np.random.default_rng(seed)
        runs = []
        for i in range(starts):
            x0 = np.zeros(self.dim) if i == 0 else rng.normal(0, 1, self.dim)
            try:
                runs.append(least_squares(residual, x0, jac=jacobian, method="trf", ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=5000))
            except np.linalg.LinAlgError:
                pass
        return min(runs, key=lambda r: r.cost).x if runs else None

    def sample(self, theta, a, U):
        """
        Draws of B under assignment a from the uniform draws U (N x K), and P(B_k = 1 | a) for every node k.
        """
        alpha, beta, rho = self.unpack(theta)
        B, m = np.zeros(U.shape), np.zeros(self.K)
        for k, l in enumerate(a):
            if l == self.L:
                B[:, k], m[k] = 1.0, 1.0
            elif l > 0:
                p = expit(alpha[k] + beta[k] @ self.X[l] + sum(rho[e] * B[:, j] for j, e in self.parents[k]))
                m[k] = np.mean(p)
                B[:, k] = U[:, k] < p
        return B, m

    def corner_gain(self, theta, assignments, phi, U) -> np.ndarray:
        """
        CORNER: the predicted gain of each assignment.
        """
        return np.array([self.sample(theta, tuple(a), U)[1] @ phi for a in assignments])

    def full_gain(self, theta, assignments, v, U) -> np.ndarray:
        """
        CORNER-Full: the predicted gain of each assignment, with v[sum_{k in S} 2^k] the measured gain of a^S.
        """
        bits = 1 << np.arange(self.K)
        return np.array([v[(self.sample(theta, tuple(a), U)[0] @ bits).astype(int)].mean() for a in assignments])
