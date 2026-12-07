r"""Regresión logística multinomial con elastic net resuelta como problema convexo.

Problema interno (para hiperparámetros fijos :math:`\lambda \ge 0`, :math:`\alpha \in [0,1]`):

.. math::

    \min_{W, b}\; F(W,b) = \underbrace{\frac1n \sum_{i=1}^n \Big[\log \sum_k e^{z_{ik}} - z_{i y_i}\Big]
    + \frac{\lambda(1-\alpha)}{2}\lVert W\rVert_F^2}_{g(W,b)\ \text{suave}}
    + \underbrace{\lambda\alpha \lVert W\rVert_1}_{h(W)\ \text{no suave}},
    \qquad Z = XW + \mathbf 1 b^\top.

``g`` es convexa y diferenciable con gradiente Lipschitz; ``h`` es convexa con
operador proximal cerrado (umbral suave). Por eso se resuelve con descenso de
gradiente proximal (ISTA) y su versión acelerada (FISTA). El intercepto no se
penaliza.
"""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.special import log_softmax, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


# ---------------------------------------------------------------------------
# Piezas de la función objetivo
# ---------------------------------------------------------------------------

def one_hot(y_idx: np.ndarray, n_classes: int) -> np.ndarray:
    Y = np.zeros((len(y_idx), n_classes))
    Y[np.arange(len(y_idx)), y_idx] = 1.0
    return Y


def cross_entropy(X, Y, W, b) -> float:
    """Pérdida logística multinomial promedio (convexa en ``W, b``)."""
    Z = X @ W + b
    return float(-(Y * log_softmax(Z, axis=1)).sum() / X.shape[0])


def smooth_grad(X, Y, W, b, lam, alpha):
    """Gradiente de la parte suave ``g``: pérdida + término ridge."""
    P = softmax(X @ W + b, axis=1)
    R = (P - Y) / X.shape[0]
    gW = X.T @ R + lam * (1 - alpha) * W
    gb = R.sum(axis=0)
    return gW, gb


def objective(X, Y, W, b, lam, alpha) -> float:
    """Valor de la función objetivo completa ``F = g + h``."""
    return (cross_entropy(X, Y, W, b)
            + 0.5 * lam * (1 - alpha) * float((W ** 2).sum())
            + lam * alpha * float(np.abs(W).sum()))


def soft_threshold(V: np.ndarray, tau: float) -> np.ndarray:
    r"""Operador proximal de :math:`\tau\lVert\cdot\rVert_1`."""
    return np.sign(V) * np.maximum(np.abs(V) - tau, 0.0)


def lipschitz_constant(X, lam, alpha) -> float:
    r"""Cota de la constante de Lipschitz de :math:`\nabla g`.

    El hessiano de la log-suma-exp respecto a ``z_i`` es
    :math:`\operatorname{diag}(p)-pp^\top \preceq \tfrac12 I`, de modo que
    :math:`L \le \sigma_{\max}([X\;\mathbf 1])^2/(2n) + \lambda(1-\alpha)`.
    """
    Xa = np.hstack([X, np.ones((X.shape[0], 1))])
    sigma = np.linalg.norm(Xa, 2)
    return sigma ** 2 / (2 * X.shape[0]) + lam * (1 - alpha)


def kkt_violation(X, Y, W, b, lam, alpha) -> float:
    r"""Máxima violación de la condición de optimalidad :math:`0 \in \partial F(W,b)`.

    Para cada coeficiente :math:`w_{jk}` con gradiente suave :math:`G_{jk}`:

    * si :math:`w_{jk}\neq0`: :math:`G_{jk} + \lambda\alpha\,\operatorname{sign}(w_{jk}) = 0`;
    * si :math:`w_{jk}=0`: :math:`|G_{jk}| \le \lambda\alpha`;
    * para el intercepto: :math:`\nabla_b g = 0`.
    """
    gW, gb = smooth_grad(X, Y, W, b, lam, alpha)
    t = lam * alpha
    nz = W != 0
    viol = np.where(nz, np.abs(gW + t * np.sign(W)), np.maximum(np.abs(gW) - t, 0.0))
    return float(max(viol.max(initial=0.0), np.abs(gb).max()))


def lambda_max(X, y_idx, n_classes: int, alpha: float = 1.0) -> float:
    r"""Menor :math:`\lambda` para el que :math:`W^\star = 0` (derivado de KKT).

    Con :math:`W=0` el intercepto óptimo es el logaritmo de las proporciones de
    clase y el gradiente es :math:`G_0 = X^\top(\mathbf 1\pi^\top - Y)/n`. Por la
    condición de subgradiente, :math:`W=0` es óptimo si y sólo si
    :math:`\lVert G_0\rVert_\infty \le \lambda\alpha`.
    """
    Y = one_hot(y_idx, n_classes)
    prior = Y.mean(axis=0)
    G0 = X.T @ (prior - Y) / X.shape[0]
    return float(np.abs(G0).max() / alpha)


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------

@dataclass
class SolverResult:
    W: np.ndarray
    b: np.ndarray
    n_iter: int
    converged: bool
    seconds: float
    history: list = field(default_factory=list)


def proximal_gradient(X, Y, lam, alpha, *, accelerated=True, restart=True,
                      max_iter=3000, tol=1e-6, W0=None, b0=None,
                      track=False) -> SolverResult:
    r"""ISTA (``accelerated=False``) o FISTA con reinicio adaptativo.

    Paso fijo :math:`t = 1/L`. Con :math:`\alpha=0` el término no suave
    desaparece e ISTA coincide con descenso de gradiente clásico.
    Criterio de paro: cambio relativo de los parámetros menor que ``tol``.
    """
    start = perf_counter()
    n, p = X.shape
    K = Y.shape[1]
    W = np.zeros((p, K)) if W0 is None else W0.copy()
    b = np.log(Y.mean(axis=0) + 1e-12) if b0 is None else b0.copy()
    step = 1.0 / lipschitz_constant(X, lam, alpha)
    thr = step * lam * alpha
    VW, Vb = W.copy(), b.copy()     # punto de extrapolación (FISTA)
    theta = 1.0
    history = [objective(X, Y, W, b, lam, alpha)] if track else []
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        gW, gb = smooth_grad(X, Y, VW, Vb, lam, alpha)
        W_new = soft_threshold(VW - step * gW, thr)
        b_new = Vb - step * gb
        if accelerated:
            # Reinicio por gradiente (O'Donoghue y Candès, 2015).
            if restart and (np.sum((VW - W_new) * (W_new - W)) + np.sum((Vb - b_new) * (b_new - b))) > 0:
                theta = 1.0
            theta_new = 0.5 * (1 + np.sqrt(1 + 4 * theta ** 2))
            mom = (theta - 1) / theta_new
            VW = W_new + mom * (W_new - W)
            Vb = b_new + mom * (b_new - b)
            theta = theta_new
        else:
            VW, Vb = W_new, b_new
        delta = np.sqrt(np.sum((W_new - W) ** 2) + np.sum((b_new - b) ** 2))
        scale = max(1.0, np.sqrt(np.sum(W_new ** 2) + np.sum(b_new ** 2)))
        W, b = W_new, b_new
        if track:
            history.append(objective(X, Y, W, b, lam, alpha))
        if delta / scale < tol:
            converged = True
            break
    return SolverResult(W, b, it, converged, perf_counter() - start, history)


def solve_cvxpy(X, Y, lam, alpha, solver=None):
    """Resuelve el mismo problema con CVXPY (referencia de un solver de cono)."""
    import cvxpy as cp

    n, p = X.shape
    K = Y.shape[1]
    W = cp.Variable((p, K))
    b = cp.Variable(K)
    Z = X @ W + np.ones((n, 1)) @ cp.reshape(b, (1, K), order="C")
    loss = (cp.sum(cp.log_sum_exp(Z, axis=1)) - cp.sum(cp.multiply(Y, Z))) / n
    reg = lam * (alpha * cp.norm1(W) + 0.5 * (1 - alpha) * cp.sum_squares(W))
    problem = cp.Problem(cp.Minimize(loss + reg))
    start = perf_counter()
    problem.solve(solver=solver)
    return W.value, b.value, problem, perf_counter() - start


# ---------------------------------------------------------------------------
# Estimador compatible con scikit-learn
# ---------------------------------------------------------------------------

class ElasticNetSoftmax(ClassifierMixin, BaseEstimator):
    """Clasificador multinomial con elastic net resuelto por FISTA/ISTA propios.

    Parameters
    ----------
    lam : fuerza total de regularización :math:`\\lambda`.
    alpha : mezcla L1/L2 (0 = ridge, 1 = lasso).
    accelerated : FISTA si es ``True``; ISTA si es ``False``.
    """

    def __init__(self, lam=1e-2, alpha=0.5, accelerated=True, max_iter=3000, tol=1e-6):
        self.lam = lam
        self.alpha = alpha
        self.accelerated = accelerated
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        Y = one_hot(y_idx, len(self.classes_))
        res = proximal_gradient(X, Y, self.lam, self.alpha, accelerated=self.accelerated,
                                max_iter=self.max_iter, tol=self.tol)
        self.coef_, self.intercept_ = res.W, res.b
        self.n_iter_, self.converged_, self.fit_seconds_ = res.n_iter, res.converged, res.seconds
        self.n_features_in_ = X.shape[1]
        return self

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        return softmax(self.decision_function(X), axis=1)

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]
