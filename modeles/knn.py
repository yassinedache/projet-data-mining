"""K plus proches voisins.

Responsable : Salim.
"""

NOM = "KNN"
DESCRIPTION = "Classe une ligne selon la classe majoritaire de ses k plus proches voisins."
RESPONSABLE = "Salim"
PARAMETRES = [
    {"nom": "n_neighbors", "label": "k (nombre de voisins)", "type": "entier", "min": 1, "max": 30, "pas": 1, "defaut": 5},
    {"nom": "metric", "label": "Distance", "type": "choix", "choix": ["euclidean", "manhattan"], "defaut": "euclidean"},
    {"nom": "weights", "label": "Poids des voisins", "type": "choix", "choix": ["uniform", "distance"], "defaut": "uniform"},
]


def entrainer(X_train, y_train, **params):
    """Renvoie le modèle entraîné (un objet avec .predict() et .predict_proba())."""
    raise NotImplementedError("modeles/knn.py → entrainer() — Salim")


def details(modele, split):
    """Optionnel : la courbe accuracy en fonction de k.

    {"type": "courbe", "titre": "...", "xlabel": "k", "x": [1, 2, ...], "y": [0.71, 0.74, ...]}
    """
    raise NotImplementedError("modeles/knn.py → details() — Salim")
