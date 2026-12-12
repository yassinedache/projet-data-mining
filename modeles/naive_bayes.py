"""Naïve Bayes.

Responsable : BOUKHEMKHEM Lina.

Deux variantes :
- GaussianNB    : chaque attribut numérique suit une loi normale par classe (moyenne, variance apprises sur le train).
- CategoricalNB : chaque attribut est vu comme une catégorie. Les attributs avec beaucoup de valeurs
                  (ex. prix, surface) sont d'abord découpés en intervalles (quantiles appris sur le train).
"""

import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB, GaussianNB

NOM = "Naïve Bayes"
DESCRIPTION = "Applique le théorème de Bayes en supposant les attributs indépendants."
RESPONSABLE = "BOUKHEMKHEM Lina"
PARAMETRES = [
    {"nom": "variante", "label": "Variante", "type": "choix", "choix": ["GaussianNB", "CategoricalNB"], "defaut": "GaussianNB"},
    {"nom": "var_smoothing", "label": "Lissage GaussianNB (var_smoothing)", "type": "choix",
     "choix": ["1e-9", "1e-6", "1e-3"], "defaut": "1e-9"},
    {"nom": "alpha", "label": "Lissage CategoricalNB (Laplace alpha)", "type": "choix",
     "choix": ["0.5", "1", "2"], "defaut": "1"},
    {"nom": "n_intervalles", "label": "Intervalles par attribut continu (CategoricalNB)", "type": "entier",
     "min": 2, "max": 10, "pas": 1, "defaut": 5},
]

MAX_CATEGORIES = 10   # au-delà de 10 valeurs différentes, un attribut est considéré continu et découpé en intervalles


class NaiveBayesCategoriel:
    """CategoricalNB + discrétisation apprise sur le train.

    CategoricalNB veut des entiers 0, 1, 2… par colonne. Or après le prétraitement on a des nombres
    réels (normalisés, parfois négatifs) et l'encodage met -1 pour une catégorie inconnue.
    Cette classe transforme chaque colonne en numéro de catégorie avant d'appeler CategoricalNB,
    et refait exactement la même transformation sur le test et sur une nouvelle ligne.
    """

    def __init__(self, alpha=1.0, n_intervalles=5):
        self.alpha = alpha
        self.n_intervalles = n_intervalles

    def _apprendre_colonnes(self, X):
        self.colonnes = list(X.columns)
        self.regles = {}   # colonne -> ("categories", valeurs connues, valeur la plus fréquente) ou ("intervalles", bornes)
        for col in self.colonnes:
            valeurs = X[col]
            if valeurs.nunique() <= MAX_CATEGORIES:
                connues = sorted(valeurs.unique())
                self.regles[col] = ("categories", connues, valeurs.mode()[0])
            else:
                quantiles = np.linspace(0, 1, self.n_intervalles + 1)[1:-1]     # ex. 20 %, 40 %, 60 %, 80 %
                bornes = np.unique(np.quantile(valeurs, quantiles))
                self.regles[col] = ("intervalles", bornes)

    def _transformer(self, X):
        X = pd.DataFrame(X)[self.colonnes]
        sortie = np.zeros(X.shape, dtype=int)
        for j, col in enumerate(self.colonnes):
            regle = self.regles[col]
            if regle[0] == "categories":
                connues, frequente = regle[1], regle[2]
                index = {v: i for i, v in enumerate(connues)}
                # une valeur jamais vue dans le train prend la catégorie la plus fréquente
                sortie[:, j] = [index.get(v, index[frequente]) for v in X[col]]
            else:
                sortie[:, j] = np.searchsorted(regle[1], X[col].to_numpy(dtype=float), side="right")
        return sortie

    def nb_categories(self):
        return [len(r[1]) if r[0] == "categories" else len(r[1]) + 1 for r in self.regles.values()]

    def fit(self, X, y):
        self._apprendre_colonnes(pd.DataFrame(X))
        self.nb = CategoricalNB(alpha=self.alpha, min_categories=self.nb_categories())
        self.nb.fit(self._transformer(X), y)
        self.classes_ = self.nb.classes_
        self.class_count_ = self.nb.class_count_
        return self

    def predict(self, X):
        return self.nb.predict(self._transformer(X))

    def predict_proba(self, X):
        return self.nb.predict_proba(self._transformer(X))


def entrainer(X_train, y_train, **params):
    """Renvoie le modèle entraîné (un objet avec .predict() et .predict_proba())."""
    variante = params.get("variante", "GaussianNB")

    if variante == "CategoricalNB":
        modele = NaiveBayesCategoriel(alpha=float(params.get("alpha", 1)),
                                      n_intervalles=int(params.get("n_intervalles", 5)))
    else:
        modele = GaussianNB(var_smoothing=float(params.get("var_smoothing", 1e-9)))

    modele.fit(X_train, y_train)
    return modele


def details(modele, split):
    """Le tableau des probabilités a priori P(classe), apprises sur le train."""
    effectifs = modele.class_count_
    total = effectifs.sum()
    lignes = [[str(c), round(float(n / total), 4), int(n)]
              for c, n in zip(modele.classes_, effectifs)]

    if isinstance(modele, NaiveBayesCategoriel):
        titre = "Probabilités a priori · CategoricalNB (attributs continus découpés en intervalles)"
    else:
        titre = "Probabilités a priori · GaussianNB (loi normale par attribut et par classe)"

    return {"type": "table", "titre": titre, "colonnes": ["Classe", "P(classe)", "Effectif (train)"], "lignes": lignes}
