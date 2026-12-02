"""Graphiques du rapport."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as c
from .evaluation import lorenz

FOND, ENCRE, GRIS, GRILLE = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
BLEU, ORANGE = "#2a78d6", "#eb6834"  # ML = bleu, GLM = orange, partout
plt.rcParams.update({
    "figure.facecolor": FOND, "axes.facecolor": FOND, "savefig.facecolor": FOND,
    "font.size": 10, "text.color": ENCRE, "axes.labelcolor": GRIS,
    "xtick.color": GRIS, "ytick.color": GRIS, "axes.edgecolor": "#c3c2b7",
    "axes.grid": True, "grid.color": GRILLE, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 11,
    "legend.frameon": False, "lines.linewidth": 2,
})


def _sauver(fig, nom):
    c.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(c.FIGURES / f"{nom}.png", dpi=150)
    plt.close(fig)


def anomalie_donnees(df):
    """Fréquence déclarée contre fréquence indemnisée, par dixième d'identifiants."""
    d = df.assign(dixieme=pd.qcut(df["IDpol"], 10, labels=False) + 1)
    t = d.groupby("dixieme")[["NbDeclare", "NbBrut", "Exposure"]].sum()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(t.index - 0.2, 100 * t.NbDeclare / t.Exposure, 0.37, color=GRIS, label="Sinistres déclarés")
    ax.bar(t.index + 0.2, 100 * t.NbBrut / t.Exposure, 0.37, color=BLEU, label="Sinistres avec montant")
    ax.set(title="Des sinistres sans montant, concentrés au début du fichier",
           xlabel="Dixième d'identifiants de police", ylabel="Fréquence annuelle (%)", xticks=t.index)
    ax.grid(axis="x", visible=False)
    ax.legend()
    _sauver(fig, "01_anomalie_donnees")


def effets(test, pred_glm, pred_ml):
    """Fréquence observée et prédite selon les principales variables."""
    tranches = {
        "Âge du conducteur": ("DrivAge", [18, 21, 24, 27, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 101]),
        "Bonus-malus": ("BonusMalus", [50, 51, 55, 60, 65, 70, 76, 81, 86, 91, 96, 101, 111, 231]),
        "Âge du véhicule (ans)": ("VehAge", [0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 101]),
        "Densité (hab./km², échelle log)": ("Density", [1, 20, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 27001]),
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (titre, (var, bornes)) in zip(axes.flat, tranches.items()):
        t = pd.DataFrame({"k": pd.cut(test[var], bornes, right=False, labels=False),
                          "x": test[var] * test["Exposure"], "e": test["Exposure"], "nb": test["Nb"],
                          "glm": pred_glm * test["Exposure"], "ml": pred_ml * test["Exposure"]})
        t = t.groupby("k").sum()
        x = t.x / t.e
        ax.errorbar(x, 100 * t.nb / t.e, yerr=196 * np.sqrt(t.nb) / t.e, fmt="o", ms=5, color=GRIS,
                    elinewidth=1, label="Observé (IC 95 %)")
        ax.plot(x, 100 * t.glm / t.e, color=ORANGE, label="GLM")
        ax.plot(x, 100 * t.ml / t.e, color=BLEU, label="ML retenu")
        ax.set(title=titre, ylabel="Fréquence (%)")
        ax.set_ylim(0, None)
        if var == "Density":
            ax.set_xscale("log")
    axes[0, 0].legend()
    _sauver(fig, "02_effets_frequence")


def importance_shap(contributions):
    s = contributions.abs().mean().sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.barh(s.index, s, color=BLEU, height=0.6)
    for i, v in enumerate(s):
        ax.text(v + s.max() * 0.01, i, f"{v:.3f}".replace(".", ","), va="center", color=GRIS)
    ax.set(title="Ce qui détermine la fréquence (LightGBM, valeurs de SHAP)",
           xlabel="Effet moyen absolu sur le log de la fréquence")
    ax.grid(axis="y", visible=False)
    _sauver(fig, "03_importance_shap")


def courbes_lorenz(charge, pred_glm, pred_ml, expo, g_glm, g_ml):
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    for p, coul, nom, g in ((pred_glm, ORANGE, "GLM × GLM", g_glm), (pred_ml, BLEU, "ML retenu", g_ml)):
        ax.plot(*lorenz(charge, p, expo), color=coul, label=f"{nom} (Gini {g:.3f})".replace(".", ","))
    ax.plot([0, 1], [0, 1], color=GRIS, lw=1, ls="--", label="Tarif unique")
    ax.set(title="Courbe de Lorenz de la charge (test)", xlabel="Part de l'exposition, risque croissant",
           ylabel="Part de la charge écrêtée")
    ax.legend(loc="upper left")
    _sauver(fig, "04_lorenz")


def lift(t_glm, t_ml):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, t, coul, nom in ((axes[0], t_glm, ORANGE, "GLM × GLM"), (axes[1], t_ml, BLEU, "ML retenu")):
        ax.plot(t.index, t.reel, "o", color=GRIS, ms=7, label="Réel")
        ax.plot(t.index, t.predit, color=coul, label="Prédit")
        ax.set(title=nom, xlabel="Dixième de risque prédit croissant", xticks=t.index)
        ax.legend()
    axes[0].set_ylim(0, None)
    axes[0].set_ylabel("Prime pure écrêtée (€/an)")
    _sauver(fig, "05_lift")


def graph_double_lift(t):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(t.index, t.reel, "o", color=GRIS, ms=7, label="Réel")
    ax.plot(t.index, t.a, color=ORANGE, label="GLM × GLM")
    ax.plot(t.index, t.b, color=BLEU, label="ML retenu")
    ax.set(title="Double lift : qui a raison quand les deux tarifs divergent ?",
           xlabel="Dixième du ratio ML / GLM (à droite : le ML est plus cher)",
           ylabel="Prime pure écrêtée (€/an)", xticks=t.index)
    ax.set_ylim(0, None)
    ax.legend()
    _sauver(fig, "06_double_lift")
