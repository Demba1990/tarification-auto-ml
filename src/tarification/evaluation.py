"""Mesures actuarielles : déviance, Gini, réel/prédit, double lift, concurrence."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_tweedie_deviance

from . import config as c


def deviance(y, pred, w, puissance) -> float:
    """Déviance moyenne pondérée (1 = Poisson, 2 = Gamma, entre les deux = Tweedie)."""
    return float(mean_tweedie_deviance(y, pred, sample_weight=w, power=puissance))


def lorenz(charge, pred, expo):
    """Part cumulée de la charge, contrats classés du moins au plus risqué."""
    ordre = np.argsort(pred, kind="stable")
    x = np.r_[0, np.cumsum(np.asarray(expo)[ordre])]
    y = np.r_[0, np.cumsum(np.asarray(charge)[ordre])]
    return x / x[-1], y / y[-1]


def gini(charge, pred, expo) -> float:
    if np.ptp(pred) == 0:
        return 0.0  # un tarif unique ne classe personne
    x, y = lorenz(charge, pred, expo)
    return float(1 - np.sum(np.diff(x) * (y[1:] + y[:-1])))


def bootstrap_gini(charge, pred_a, pred_b, expo, groupes, n=300) -> dict:
    """Écart de Gini B - A et son IC à 95 %, en rééchantillonnant les profils."""
    rng = np.random.default_rng(c.GRAINE)
    _, g = np.unique(groupes, return_inverse=True)
    nb = g.max() + 1
    charge, expo = np.asarray(charge), np.asarray(expo)
    ecarts = []
    for _ in range(n):
        # Tirer avec remise revient à pondérer chaque profil.
        k = np.bincount(rng.integers(0, nb, nb), minlength=nb)[g]
        ecarts.append(gini(charge * k, pred_b, expo * k) - gini(charge * k, pred_a, expo * k))
    bas, haut = np.percentile(ecarts, [2.5, 97.5])
    return {"ecart": gini(charge, pred_b, expo) - gini(charge, pred_a, expo),
            "ic95_bas": float(bas), "ic95_haut": float(haut)}


def quantiles_ponderes(score, w, n=10) -> np.ndarray:
    """Numéro de tranche (0..n-1), chaque tranche portant la même exposition."""
    ordre = np.argsort(score, kind="stable")
    w = np.asarray(w, float)
    cumul = np.cumsum(w[ordre]) - w[ordre] / 2
    tranche = np.empty(len(w), int)
    tranche[ordre] = np.minimum((n * cumul / w.sum()).astype(int), n - 1)
    return tranche


def table_lift(charge, pred, expo, n=10) -> pd.DataFrame:
    """Réel et prédit par tranche de risque croissant."""
    expo = np.asarray(expo)
    t = pd.DataFrame({"tranche": quantiles_ponderes(pred, expo, n) + 1, "expo": expo,
                      "reel": np.asarray(charge), "predit": pred * expo}).groupby("tranche").sum()
    return t[["reel", "predit"]].div(t.expo, axis=0)


def double_lift(charge, pred_a, pred_b, expo, n=10) -> pd.DataFrame:
    """Compare deux tarifs là où ils sont en désaccord (tri sur B / A)."""
    expo = np.asarray(expo)
    t = pd.DataFrame({"tranche": quantiles_ponderes(pred_b / pred_a, expo, n) + 1, "expo": expo,
                      "reel": np.asarray(charge), "a": pred_a * expo, "b": pred_b * expo})
    t = t.groupby("tranche").sum()
    return t[["reel", "a", "b"]].div(t.expo, axis=0)


def concurrence(charge, pred_a, pred_b, expo, chargement) -> dict:
    """Marché fictif à deux assureurs : chaque client choisit le moins cher.

    Les deux tarifs sont ramenés au même niveau moyen : seule la qualité de la
    segmentation les distingue.
    """
    charge, expo = np.asarray(charge), np.asarray(expo)
    a = pred_a * expo / (1 - chargement)
    b = pred_b * expo / (1 - chargement)
    b = b * a.sum() / b.sum()
    choix_b = b < a
    return {
        "part_a": float(expo[~choix_b].sum() / expo.sum()),
        "part_b": float(expo[choix_b].sum() / expo.sum()),
        "sp_a": float(charge[~choix_b].sum() / a[~choix_b].sum()),
        "sp_b": float(charge[choix_b].sum() / b[choix_b].sum()),
        "sp_si_seul": float(charge.sum() / a.sum()),
    }
