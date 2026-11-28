"""Arbre de décision CART (indice de Gini, arbre binaire).

Responsable : Maria.
"""

NOM = "CART"
DESCRIPTION = "Arbre binaire qui choisit la coupure avec le plus petit indice de Gini."
RESPONSABLE = "Maria"
PARAMETRES = [
    {"nom": "max_depth", "label": "Profondeur max", "type": "entier", "min": 1, "max": 20, "pas": 1, "defaut": 5},
    {"nom": "min_samples_leaf", "label": "Min. lignes par feuille", "type": "entier", "min": 1, "max": 30, "pas": 1, "defaut": 1},
    {"nom": "ccp_alpha", "label": "Élagage (ccp_alpha)", "type": "choix", "choix": ["0", "0.001", "0.01", "0.05"], "defaut": "0"},
]


def entrainer(X_train, y_train, **params):
    """Renvoie le modèle entraîné (un objet avec .predict() et .predict_proba())."""
    raise NotImplementedError("modeles/cart.py → entrainer() — Maria")


def details(modele, split):
    """Optionnel : l'image de l'arbre (plot_tree) en base64.

    {"type": "image", "titre": "Arbre de décision", "src": "data:image/png;base64,..."}
    """
    raise NotImplementedError("modeles/cart.py → details() — Maria")
