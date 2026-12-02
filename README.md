# Tarification automobile : GLM actuariels et machine learning

Construction complète d'un tarif de responsabilité civile automobile sur **678 013 contrats français réels** (base publique freMTPL2) : nettoyage, fréquence, coût moyen, sinistres graves, prime commerciale et simulateur de devis.

La question posée : **le machine learning fait-il mieux qu'un GLM, et à quelles conditions peut-on en faire un vrai tarif ?**

## Résultats

Mesurés sur 135 643 contrats de test, non utilisés pour ajuster les modèles. La charge est écrêtée à 20 000 € par sinistre.

| Prime pure | Déviance Tweedie ↓ | Gini ↑ | Réel / prédit |
|---|---:|---:|---:|
| Tarif unique | 70,82 | 0 | 0,995 |
| GLM Poisson × GLM Gamma | 67,42 | 0,309 | 0,993 |
| LightGBM Tweedie (prime directe) | 66,89 | 0,325 | 0,994 |
| **LightGBM × LightGBM (retenu)** | **66,75** | **0,331** | 0,994 |

- **Le gain est réel mais modéré** : +0,022 de Gini par rapport au GLM (IC à 95 % par bootstrap : 0,011 à 0,034).
- **Il pèse pourtant lourd en concurrence.** Supposons deux assureurs, de même niveau moyen de prime, et des clients qui choisissent toujours le moins cher. L'assureur au GLM finit à 85 % de S/P (sinistres / primes), celui au ML à 69 %, pour un objectif de 70 %. C'est l'anti-sélection, dans un cas volontairement extrême.
- **Tout se joue sur la fréquence.** Pour le coût moyen, aucun modèle ne bat la simple moyenne sur le test.

![Double lift](reports/figures/06_double_lift.png)

Les contrats sont triés selon le désaccord entre les deux tarifs. Aux deux extrémités, le réel suit nettement le ML.

## Les données cachent trois pièges

1. **Des sinistres sans montant.** 9 116 contrats déclarent un sinistre absent de la table des montants, presque tous au début du fichier. Les garder ferait croire à une fréquence de 33 % sur ce segment, contre environ 9 %. Le nombre de sinistres est donc recalculé depuis les montants.
2. **Des profils répétés.** 149 250 lignes reprennent un profil déjà présent. Un découpage au hasard placerait des jumeaux en apprentissage et en test ; ici, découpage et validation croisée se font par groupes de profils.
3. **Des graves qui dominent.** Un seul sinistre coûte 4,08 M€. Chaque sinistre est écrêté à 20 000 € et l'excédent est mutualisé.

![Anomalie des données](reports/figures/01_anomalie_donnees.png)

## Méthode

```
prime pure       = fréquence × coût moyen écrêté × (1 + taux de graves)
prime HT         = prime pure / (1 − frais − marge)
```

| Étape | Choix |
|---|---|
| Fréquence | GLM Poisson, LightGBM, XGBoost et hybride GLM + LightGBM, pondérés par l'exposition |
| Coût moyen | GLM Gamma et LightGBM Gamma, pondérés par le nombre de sinistres |
| Sélection | Validation croisée à 4 plis par groupes, sur l'apprentissage seul |
| Équilibre | Chaque boosting est recalé pour que le total prédit égale le total observé |
| Graves | Taux de 45 % estimé sur l'apprentissage, loi de Pareto généralisée pour la queue |
| Chargements | 25 % de frais et 5 % de marge, **illustratifs** |

### Fréquence : comparaison des modèles

| Modèle | Déviance CV ↓ | Déviance test ↓ | Gini test ↑ | Malus toujours croissant |
|---|---:|---:|---:|:---:|
| Constante | 0,4773 | 0,4810 | 0 | oui |
| GLM Poisson | 0,4542 | 0,4571 | 0,294 | oui |
| XGBoost | 0,4500 | 0,4523 | 0,315 | oui |
| **LightGBM (retenu)** | **0,4499** | **0,4524** | **0,315** | **oui** |
| GLM + LightGBM libre | 0,4470 | 0,4490 | 0,327 | non garanti |
| LightGBM libre | 0,4467 | 0,4491 | 0,327 | non garanti |

**Le modèle le plus précis n'est pas celui retenu, et c'est voulu.** Un tarif où un malus plus élevé ferait baisser la prime serait indéfendable devant un client. La croissance est donc imposée, sur la fréquence *et* sur le coût moyen. Elle coûte 0,012 de Gini sur la fréquence. Sur 2 000 profils de test, aucun ne voit sa prime finale baisser quand son malus augmente.

![Effets sur la fréquence](reports/figures/02_effets_frequence.png)

![Importance des variables](reports/figures/03_importance_shap.png)

Les coefficients du GLM, avec intervalles de confiance, sont dans [`relativites_frequence.csv`](reports/relativites_frequence.csv) et [`relativites_cout_moyen.csv`](reports/relativites_cout_moyen.csv). Attention à leur lecture : à bonus-malus égal, un conducteur de 26-30 ans a un coefficient de 0,59 par rapport aux 51-70 ans. Cela ne veut pas dire que les jeunes sont moins risqués ; leur risque est déjà porté par un bonus-malus plus élevé.

## Limites

- **Les graves restent très incertains.** Le taux de 45 % tombe à 33 % si l'on retire le plus gros sinistre. L'indice de queue estimé (ξ ≈ 0,80) correspond à une variance infinie. Sur le test, la charge totale réelle n'atteint que 86 % de la prime pure, les graves y étant moins lourds. En pratique, ce risque se traite par la réassurance.
- **Le coût moyen est peu prévisible ici.** Le LightGBM a été retenu par la validation croisée, mais sur le test il fait légèrement moins bien que la moyenne (1,031 contre 1,029). La règle de choix, fixée sur l'apprentissage, n'a pas été changée après coup.
- **Le jeu de test n'est pas totalement vierge.** Ses graphiques ont été consultés pendant le développement, ce qui a conduit à renforcer le GLM avec des classes de bonus-malus. La sélection et les réglages, eux, n'utilisent que l'apprentissage.
- **Un score de CV légèrement optimiste pour les boostings** : leur nombre d'arbres est choisi sur les plis de validation.
- **Le GLM n'a pas d'interactions.** Un GLM affiné à la main réduirait l'écart.
- **Des données anciennes**, sans année de survenance : ni inflation, ni développement des sinistres, ni validation dans le temps. Ce tarif n'est pas utilisable en production.
- Le sexe de l'assuré est absent des données ; son usage tarifaire est de toute façon interdit dans l'Union européenne.

## Lancer le projet

Python 3.10 à 3.12.

```bash
git clone https://github.com/Demba1990/tarification-auto-ml.git
cd tarification-auto-ml
pip install -r requirements.txt
pip install -e .

streamlit run app/streamlit_app.py    # simulateur, avec les modèles déjà entraînés
python -m tarification.entrainer      # télécharge les données et refait tout (15 à 25 min)
pytest                                # 17 tests
```

![Simulateur de devis](reports/figures/07_simulateur.jpg)

## Organisation

```
src/tarification/
  config.py        hypothèses (seuil des graves, chargements, graine)
  donnees.py       téléchargement vérifié, nettoyage, découpage
  modeles.py       GLM avec erreurs standards, LightGBM, XGBoost, hybride
  evaluation.py    déviance, Gini, bootstrap, double lift, concurrence
  tarif.py         graves, prime pure, prime commerciale
  graphiques.py    figures du rapport
  entrainer.py     chaîne complète
app/               simulateur de devis Streamlit
tests/             tests sur un portefeuille simulé aux effets connus
reports/           résultats chiffrés, coefficients, figures
models/            tarifs entraînés
```

## Source des données

freMTPL2freq et freMTPL2sev, issues du paquet R **CASdatasets** (C. Dutang, A. Charpentier), téléchargées depuis OpenML (jeux [41214](https://www.openml.org/d/41214) et [41215](https://www.openml.org/d/41215)). Elles ne sont pas redistribuées dans ce dépôt.
