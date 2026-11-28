"""Évaluation commune aux 4 modèles.

Responsable : Salim.
"""


def evaluer(modele, X_train, y_train, X_test, y_test):
    """Renvoie un dict que la page Classification affiche directement :

    {
      "metriques": {"accuracy": 0.82, "precision": 0.80, "rappel": 0.79, "f1": 0.79,
                    "auc": 0.86, "accuracy_train": 0.90},
      "classes": ["N", "Y"],
      "matrice": [[40, 8], [10, 42]],          # lignes = vraies classes, colonnes = prédites
      "roc": [{"classe": "Y", "fpr": [...], "tpr": [...], "auc": 0.86}]   # une courbe par classe si > 2 classes
    }
    """
    raise NotImplementedError("utils/evaluation.py → evaluer() — Salim")
