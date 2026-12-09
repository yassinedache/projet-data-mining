"""Arbre de décision CART (indice de Gini, arbre binaire).

Responsable : Maria.
"""

from sklearn.tree import DecisionTreeClassifier

from utils import dessin_arbre

NOM = "CART"
DESCRIPTION = "Arbre binaire qui choisit la coupure avec le plus petit indice de Gini."
RESPONSABLE = "Maria"
PARAMETRES = [
    {"nom": "max_depth", "label": "Profondeur max", "type": "entier", "min": 1, "max": 20, "pas": 1, "defaut": 5},
    {"nom": "min_samples_leaf", "label": "Min. lignes par feuille", "type": "entier", "min": 1, "max": 30, "pas": 1, "defaut": 1},
    {"nom": "ccp_alpha", "label": "Élagage (ccp_alpha)", "type": "choix", "choix": ["0", "0.001", "0.01", "0.05"], "defaut": "0"},
]

NIVEAUX_DESSINES = 3                  # comme au TP2 : au-dela de 3 niveaux, l'arbre n'est plus lisible
MAX_REGLES = 30                       # nombre de regles affichees dans la page


def entrainer(X_train, y_train, **params):
    """Renvoie le modèle entraîné (un objet avec .predict() et .predict_proba())."""
    max_depth = int(params.get("max_depth", 5))
    min_samples_leaf = int(params.get("min_samples_leaf", 1))
    ccp_alpha = float(params.get("ccp_alpha", 0.0))

    modele = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        ccp_alpha=ccp_alpha,
        random_state=42
    )
    modele.fit(X_train, y_train)
    return modele


def details(modele, split):
    """Le dessin de l'arbre (3 premiers niveaux) + toutes les règles SI … ALORS …

    utils/dessin_arbre.py lit l'arbre entraîné par sklearn (modele.tree_) ; les seuils des colonnes
    normalisées sont écrits en valeurs réelles (split["echelles"]).
    """
    racine = dessin_arbre.depuis_sklearn(modele, list(split["X_train"].columns), "Gini", split.get("echelles"))
    classes = [str(c) for c in modele.classes_]
    return dessin_arbre.details(racine, classes, "Arbre CART (indice de Gini)", NIVEAUX_DESSINES, MAX_REGLES)
