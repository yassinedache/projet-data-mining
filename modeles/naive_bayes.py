"""Naïve Bayes.

Responsable : Lina.
"""

NOM = "Naïve Bayes"
DESCRIPTION = "Applique le théorème de Bayes en supposant les attributs indépendants."
RESPONSABLE = "Lina"
PARAMETRES = [
    {"nom": "variante", "label": "Variante", "type": "choix", "choix": ["GaussianNB", "CategoricalNB"], "defaut": "GaussianNB"},
    {"nom": "var_smoothing", "label": "Lissage (var_smoothing)", "type": "choix",
     "choix": ["1e-9", "1e-6", "1e-3"], "defaut": "1e-9"},
]


def entrainer(X_train, y_train, **params):
    """Renvoie le modèle entraîné (un objet avec .predict() et .predict_proba())."""
    raise NotImplementedError("modeles/naive_bayes.py → entrainer() — Lina")


def details(modele, split):
    """Optionnel : les probabilités a priori des classes.

    {"type": "table", "titre": "...", "colonnes": ["Classe", "P(classe)"], "lignes": [["N", 0.31], ["Y", 0.69]]}
    """
    raise NotImplementedError("modeles/naive_bayes.py → details() — Lina")
