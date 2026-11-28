"""Arbre de décision C4.5 (entropie, gain, SplitInfo, GainRatio).

Responsable : Lina2.
"""

NOM = "C4.5"
DESCRIPTION = "Arbre de décision qui choisit l'attribut avec le meilleur GainRatio."
RESPONSABLE = "Lina2"
PARAMETRES = [
    {"nom": "version", "label": "Version", "type": "choix", "choix": ["à la main (GainRatio)", "sklearn (entropy)"],
     "defaut": "à la main (GainRatio)"},
    {"nom": "max_depth", "label": "Profondeur max", "type": "entier", "min": 1, "max": 20, "pas": 1, "defaut": 5},
    {"nom": "min_samples_split", "label": "Min. lignes pour couper", "type": "entier", "min": 2, "max": 30, "pas": 1, "defaut": 2},
    {"nom": "min_samples_leaf", "label": "Min. lignes par feuille", "type": "entier", "min": 1, "max": 30, "pas": 1, "defaut": 1},
]


def entrainer(X_train, y_train, **params):
    """Renvoie le modèle entraîné (un objet avec .predict() et .predict_proba())."""
    raise NotImplementedError("modeles/c45.py → entrainer() — Lina2")


def details(modele, split):
    """Optionnel : l'image de l'arbre (plot_tree) en base64, ou les règles SI ... ALORS ...

    {"type": "image", "titre": "Arbre de décision", "src": "data:image/png;base64,..."}
    {"type": "texte", "titre": "Règles", "texte": "SI age = jeune ET student = no ALORS no\\n..."}
    """
    raise NotImplementedError("modeles/c45.py → details() — Lina2")
