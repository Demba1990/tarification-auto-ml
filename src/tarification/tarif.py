"""Du risque au prix : graves, prime pure et prime commerciale."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from . import config as c


def analyser_graves(montants, seuil: float = c.SEUIL_GRAVE) -> dict:
    """Poids des graves et ajustement d'une loi de Pareto généralisée à la queue."""
    montants = np.asarray(montants, float)
    exces = montants[montants > seuil] - seuil
    ecrete = np.minimum(montants, seuil).sum()
    xi, _, sigma = stats.genpareto.fit(exces, floc=0)
    return {
        "nb_graves": int(len(exces)),
        "part_nombre": float(len(exces) / len(montants)),
        "taux_graves": float(exces.sum() / ecrete),
        "taux_graves_sans_le_plus_gros": float((exces.sum() - exces.max()) / ecrete),
        "gpd_xi": float(xi),
        "gpd_sigma": float(sigma),
    }


@dataclass
class Tarif:
    """Tarif complet : fréquence × coût moyen écrêté × graves × chargements."""

    frequence: object
    cout: object
    taux_graves: float
    frais: float = c.TAUX_FRAIS
    marge: float = c.TAUX_MARGE

    def devis(self, df: pd.DataFrame) -> pd.DataFrame:
        freq, cout = self.frequence.predict(df), self.cout.predict(df)
        pure = freq * cout * (1 + self.taux_graves)
        return pd.DataFrame({
            "frequence": freq,
            "cout_moyen": cout,
            "charge_graves": freq * cout * self.taux_graves,
            "prime_pure": pure,
            "prime_commerciale_ht": pure / (1 - self.frais - self.marge),
        }, index=df.index)


def part_baisses_malus(tarif: Tarif, profils: pd.DataFrame) -> float:
    """Part des profils dont la prime finale baisse quelque part quand le malus monte."""
    grille = np.arange(50.0, 151.0)
    varie = profils.loc[profils.index.repeat(len(grille))].copy()
    varie["BonusMalus"] = np.tile(grille, len(profils))
    primes = tarif.devis(varie)["prime_pure"].to_numpy().reshape(len(profils), -1)
    return float((np.diff(primes, axis=1) < -1e-9).any(axis=1).mean())
