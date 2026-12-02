"""Simulateur de devis : streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tarification import config as c  # noqa: E402

REGIONS = {
    "R11": "Île-de-France", "R21": "Champagne-Ardenne", "R22": "Picardie", "R23": "Haute-Normandie",
    "R24": "Centre", "R25": "Basse-Normandie", "R26": "Bourgogne", "R31": "Nord-Pas-de-Calais",
    "R41": "Lorraine", "R42": "Alsace", "R43": "Franche-Comté", "R52": "Pays de la Loire",
    "R53": "Bretagne", "R54": "Poitou-Charentes", "R72": "Aquitaine", "R73": "Midi-Pyrénées",
    "R74": "Limousin", "R82": "Rhône-Alpes", "R83": "Auvergne", "R91": "Languedoc-Roussillon",
    "R93": "Provence-Alpes-Côte d'Azur", "R94": "Corse",
}
MARQUES = ["B1", "B2", "B3", "B4", "B5", "B6", "B10", "B11", "B12", "B13", "B14"]


def euros(x: float) -> str:
    return f"{x:,.0f} €".replace(",", " ")


@st.cache_resource
def charger_tarifs():
    return joblib.load(c.MODELES / "tarifs.joblib")


st.set_page_config(page_title="Simulateur de tarif auto", layout="wide")
st.title("Simulateur de tarif automobile")
st.caption("Responsabilité civile, données freMTPL2. Projet pédagogique : chargements illustratifs, hors taxes.")

if not (c.MODELES / "tarifs.joblib").exists():
    st.error("Modèles absents : lancez d'abord `python -m tarification.entrainer`.")
    st.stop()
tarifs = charger_tarifs()

with st.sidebar:
    st.header("Profil")
    age = st.slider("Âge du conducteur", 18, 90, 40)
    bm = st.slider("Bonus-malus (50 = bonus maximal)", 50, 150, 50)
    region = st.selectbox("Région", list(REGIONS), index=list(REGIONS).index("R24"), format_func=REGIONS.get)
    densite = st.select_slider("Densité de la commune (hab./km²)",
                               [10, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 27000], value=500)
    st.header("Véhicule")
    marque = st.selectbox("Marque (codes anonymisés)", MARQUES)
    carburant = st.radio("Carburant", ["Regular", "Diesel"], horizontal=True,
                         format_func={"Regular": "Essence", "Diesel": "Diesel"}.get)
    age_veh = st.slider("Âge du véhicule (ans)", 0, 25, 5)
    puissance = st.slider("Puissance (classe)", 4, 15, 6)

# Le bonus part de 100 et baisse au mieux de 5 % par an.
if bm < max(50, 100 * 0.95 ** (age - 18)) - 3:
    st.warning("Ce bonus est peu plausible à cet âge : le modèle extrapole.")

profil = pd.DataFrame([{
    "BonusMalus": bm, "DrivAge": age, "VehAge": age_veh, "VehPower": puissance,
    "Density": densite, "VehBrand": marque, "VehGas": carburant, "Region": region,
}])
ml, glm = (tarifs[k].devis(profil).iloc[0] for k in ("ml", "glm"))

a, b, d, e = st.columns(4)
a.metric("Prime annuelle HT", euros(ml.prime_commerciale_ht))
b.metric("Prime pure", euros(ml.prime_pure))
d.metric("Fréquence annuelle", f"{100 * ml.frequence:.1f} %".replace(".", ","))
e.metric("Coût moyen écrêté", euros(ml.cout_moyen))

gauche, droite = st.columns(2)
with gauche:
    st.subheader("Composition de la prime")
    st.table(pd.DataFrame({
        "Montant": [euros(v) for v in (
            ml.frequence * ml.cout_moyen, ml.charge_graves,
            tarifs["ml"].frais * ml.prime_commerciale_ht,
            tarifs["ml"].marge * ml.prime_commerciale_ht, ml.prime_commerciale_ht)],
    }, index=["Sinistres courants", "Mutualisation des graves", "Frais", "Marge", "Total HT"]))
    st.write(f"Le GLM de référence donnerait **{euros(glm.prime_commerciale_ht)}**.")
with droite:
    st.subheader("Prime selon le bonus-malus")
    grille = np.arange(50, 151, 2)
    varie = pd.concat([profil] * len(grille), ignore_index=True).assign(BonusMalus=grille)
    st.line_chart(pd.DataFrame({
        "GLM": tarifs["glm"].devis(varie).prime_commerciale_ht.to_numpy(),
        "ML retenu": tarifs["ml"].devis(varie).prime_commerciale_ht.to_numpy(),
    }, index=pd.Index(grille, name="Bonus-malus")),
        color=["#eb6834", "#2a78d6"], x_label="Bonus-malus", y_label="Prime HT (€)")
