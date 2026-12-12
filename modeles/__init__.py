"""Les 5 classifieurs. Chaque fichier expose : NOM, DESCRIPTION, RESPONSABLE, PARAMETRES,
entrainer(X_train, y_train, **params) et details(modele, split).

PARAMETRES construit automatiquement les curseurs et les listes de la page Classification :
  {"nom": "n_neighbors", "label": "k (nombre de voisins)", "type": "entier", "min": 1, "max": 30, "pas": 1, "defaut": 5}
  {"nom": "metric", "label": "Distance", "type": "choix", "choix": ["euclidean", "manhattan"], "defaut": "euclidean"}
"type" vaut "entier", "reel" ou "choix".
"""

from . import c45, cart, knn, naive_bayes, reseau_neurones

MODELES = {"knn": knn, "nb": naive_bayes, "c45": c45, "cart": cart, "rn": reseau_neurones}
