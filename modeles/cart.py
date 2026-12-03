"""Arbre de décision CART (indice de Gini, arbre binaire).

Responsable : Maria.
"""

import io
import base64
import matplotlib
matplotlib.use("Agg")                 # dessin sans fenetre (le serveur Flask n'a pas d'ecran)
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

NOM = "CART"
DESCRIPTION = "Arbre binaire qui choisit la coupure avec le plus petit indice de Gini."
RESPONSABLE = "Maria"
PARAMETRES = [
    {"nom": "max_depth", "label": "Profondeur max", "type": "entier", "min": 1, "max": 20, "pas": 1, "defaut": 5},
    {"nom": "min_samples_leaf", "label": "Min. lignes par feuille", "type": "entier", "min": 1, "max": 30, "pas": 1, "defaut": 1},
    {"nom": "ccp_alpha", "label": "Élagage (ccp_alpha)", "type": "choix", "choix": ["0", "0.001", "0.01", "0.05"], "defaut": "0"},
]

NIVEAUX_DESSINES = 3                  # comme au TP2 : au-dela de 3 niveaux, l'arbre n'est plus lisible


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
    """Génère l'image de l'arbre de décision (plot_tree) en base64."""
    feature_names = list(split["X_train"].columns)      # split = {"X_train", "X_test", "y_train", "y_test"}
    class_names = [str(c) for c in modele.classes_]

    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(
        modele,
        max_depth=NIVEAUX_DESSINES,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax
    )
    ax.set_title("Arbre de décision CART (Critère : Gini)", fontsize=13)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    img_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    titre = f"Arbre de décision CART · profondeur {modele.get_depth()}, {modele.get_n_leaves()} feuilles"
    if modele.get_depth() > NIVEAUX_DESSINES:
        titre += f" (les {NIVEAUX_DESSINES} premiers niveaux sont dessinés)"
    return {
        "type": "image",
        "titre": titre,
        "src": f"data:image/png;base64,{img_base64}"
    }
