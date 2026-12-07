r"""Problema externo: selección de hiperparámetros por validación cruzada.

.. math::

    \theta^\star \in \arg\max_{\theta \in \Lambda}\;
    \frac15\sum_{f=1}^5 \mathrm{F1}_{\text{macro}}\big(y^{(f)}_{\text{val}},
    \hat y(W^\star_f(\theta))\big),
    \qquad
    W^\star_f(\theta) = \arg\min_{W,b} F_f(W,b;\lambda,\alpha).

:math:`\Lambda = \{1,2\} \times [10^{-4}, 10^{0}] \times [0,1]` (grado, λ, α).
Para cada grado, la parte continua es una caja: un conjunto convexo. El objetivo
externo no es convexo ni diferenciable (F1 depende de un argmax), por eso se
usa búsqueda en malla, aleatoria y TPE con el mismo presupuesto.
"""

from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import f1_score, log_loss

from .datos import SEED, build_preprocessor, encode_target
from .modelo import one_hot, proximal_gradient
from scipy.special import softmax

LOG_LAMBDA_BOUNDS = (-4.0, 0.0)
ALPHA_BOUNDS = (0.0, 1.0)
DEGREES = (1, 2)
N_CLASSES = 7


class FoldCache:
    """Preprocesa una vez cada fold y grado.

    El preprocesamiento se ajusta sólo con el entrenamiento de cada fold y no
    depende de λ ni de α, así que puede reutilizarse en todas las evaluaciones.
    """

    def __init__(self, X, y, folds, degrees=DEGREES):
        self.folds = folds
        self.data = {}
        y_idx = encode_target(y)
        for d in degrees:
            parts = []
            for tr, va in folds:
                prep = build_preprocessor(d).fit(X.iloc[tr])
                parts.append((prep.transform(X.iloc[tr]), y_idx[tr],
                              prep.transform(X.iloc[va]), y_idx[va]))
            self.data[d] = parts


def evaluate(cache: FoldCache, degree: int, lam: float, alpha: float,
             max_iter: int = 3000, tol: float = 1e-6) -> dict:
    """Resuelve el problema interno en cada fold y devuelve las métricas de validación."""
    start = perf_counter()
    f1s, losses, nnz, iters, conv = [], [], [], [], []
    for Ztr, ytr, Zva, yva in cache.data[degree]:
        res = proximal_gradient(Ztr, one_hot(ytr, N_CLASSES), lam, alpha,
                                max_iter=max_iter, tol=tol)
        P = softmax(Zva @ res.W + res.b, axis=1)
        f1s.append(f1_score(yva, P.argmax(axis=1), average="macro"))
        losses.append(log_loss(yva, P, labels=range(N_CLASSES)))
        nnz.append(np.count_nonzero(np.any(res.W != 0, axis=1)))
        iters.append(res.n_iter)
        conv.append(res.converged)
    return {
        "grado": degree, "lam": lam, "alpha": alpha,
        "f1_cv": float(np.mean(f1s)), "f1_cv_std": float(np.std(f1s)),
        "logloss_cv": float(np.mean(losses)),
        "features_activas": float(np.mean(nnz)),
        "features_totales": cache.data[degree][0][0].shape[1],
        "iter_medias": float(np.mean(iters)), "convergio": bool(all(conv)),
        "segundos": perf_counter() - start,
    }


def _finish(rows, method):
    df = pd.DataFrame(rows)
    df.insert(0, "metodo", method)
    df.insert(1, "trial", range(len(df)))
    df["mejor_acumulado"] = df["f1_cv"].cummax()
    return df


def grid_search(cache, lambdas=None, alphas=(0.0, 1 / 3, 2 / 3, 1.0), degrees=DEGREES, **kw):
    """Malla cartesiana: 2 grados × 5 valores de λ × 4 valores de α = 40 evaluaciones."""
    lambdas = np.logspace(*LOG_LAMBDA_BOUNDS, 5) if lambdas is None else lambdas
    rows = [evaluate(cache, d, float(l), float(a), **kw)
            for d in degrees for l in lambdas for a in alphas]
    return _finish(rows, "malla")


def random_search(cache, n_trials=40, seed=SEED, **kw):
    """Muestreo uniforme en Λ (λ en escala logarítmica)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_trials):
        d = int(rng.choice(DEGREES))
        lam = float(10 ** rng.uniform(*LOG_LAMBDA_BOUNDS))
        a = float(rng.uniform(*ALPHA_BOUNDS))
        rows.append(evaluate(cache, d, lam, a, **kw))
    return _finish(rows, "aleatoria")


def tpe_search(cache, n_trials=40, seed=SEED, **kw):
    """Optimización bayesiana secuencial con Tree-structured Parzen Estimator (Optuna)."""
    rows = []

    def objective(trial):
        d = trial.suggest_categorical("grado", list(DEGREES))
        lam = trial.suggest_float("lam", 10 ** LOG_LAMBDA_BOUNDS[0], 10 ** LOG_LAMBDA_BOUNDS[1], log=True)
        a = trial.suggest_float("alpha", *ALPHA_BOUNDS)
        r = evaluate(cache, d, lam, a, **kw)
        rows.append(r)
        return r["f1_cv"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=10))
    study.optimize(objective, n_trials=n_trials)
    return _finish(rows, "tpe"), study
