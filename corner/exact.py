"""
CORNER and CORNER-Full with exact sums over the 2^K states.

Nodes are 0..K-1. Models are 0..L, with 0 = m_0 (least capable) and L = m_L (most capable).
"""
from __future__ import annotations
import itertools
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit


class Model:
    """
    P(B_k = 1 | B_pa(k) = c, a_k = l) = sigmoid(alpha_k + beta_k^T x_l + sum_{j in pa(k)} rho_jk c_j) for 0 < l < L.
    B_k = 0 under m_0 and B_k = 1 under m_L.
    x: {l: feature vector in R^p} for every intermediate model l in 1..L-1.
    edges: the (j, k) pairs of the workflow DAG.
    """

    def __init__(self, K, L, x, edges=()):
        self.K, self.L, self.edges = K, L, tuple(edges)
        self.x = {l: np.asarray(v, dtype=float) for l, v in x.items()}
        self.p = len(next(iter(self.x.values())))
        self.states = np.array(list(itertools.product((0, 1), repeat=K)))
        self.dim = K + K * self.p + len(self.edges)

    def unpack(self, theta):
        K, p = self.K, self.p
        return theta[:K], theta[K:K + K * p].reshape(K, p), theta[K + K * p:]

    def prob(self, theta, k, l, c):
        """
        P(B_k = 1 | B_pa(k) = c, a_k = l).
        """
        alpha, beta, rho = self.unpack(theta)
        logit = alpha[k] + beta[k] @ self.x[l]
        for r, (j, h) in zip(rho, self.edges):
            if h == k:
                logit = logit + r * c[..., j]
        return expit(logit)

    def joint(self, theta, a):
        """
        P(B = b | a).
        """
        P = np.ones(len(self.states))
        for k, l in enumerate(a):
            if l == 0:
                on = np.zeros(len(self.states))
            elif l == self.L:
                on = np.ones(len(self.states))
            else:
                on = self.prob(theta, k, l, self.states)
            P *= np.where(self.states[:, k] == 1, on, 1 - on)
        return P

    def gain(self, theta, a, v):
        """
        Predicted gain of assignment a: sum_b P(B = b | a) v(b), with v the corner gains.
        CORNER-Full: v from the measured corners. 
        CORNER: v(b) = sum_k b_k phi_k (first-order approximation).
        """
        return self.joint(theta, a) @ v

    def residuals(self, theta, terms):
        """
        sqrt(w) [dl - P(B_k = 1 | c, l) dL].
        """
        return np.array([np.sqrt(w) * (dl - self.prob(theta, k, l, c) * dL) for k, l, c, w, dl, dL in terms])

    def fit(self, terms, tau, starts=32, seed=0):
        """
        Weighted least-squares estimate of theta, with a small ridge penalty.
        terms: (k, l, c, w, dl, dL) for a node k, an intermediate model l and a set S of other nodes at m_L, with c = (1{j in S})_j, w the weight of S, dl the gain of moving node k from m_0 to m_l under the corner a^S, and dL the gain of moving it from m_0 to m_L.
        tau: penalties (tau_alpha, tau_beta, tau_rho).
        """
        t_alpha, t_beta, t_rho = tau

        def residual(theta):
            alpha, beta, rho = self.unpack(theta)
            return np.r_[self.residuals(theta, terms), np.sqrt(t_alpha) * alpha, np.sqrt(t_beta) * beta.ravel(), np.sqrt(t_rho) * rho]

        rng = np.random.default_rng(seed)
        runs = [least_squares(residual, np.zeros(self.dim) if i == 0 else rng.normal(0, 1, self.dim), ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=5000) for i in range(starts)]
        return min(runs, key=lambda r: r.cost).x
