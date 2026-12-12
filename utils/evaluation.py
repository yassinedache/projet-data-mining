"""Évaluation commune aux 4 modèles.

Responsable : MERAD Salim.

Les métriques (accuracy, précision, rappel, F1, matrice de confusion, courbe ROC),
calculées sur le jeu de TEST, pour pouvoir comparer KNN, Naïve Bayes, C4.5, CART et le réseau de neurones.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)


def _arrondi(x):
    return round(float(x), 4)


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
    classes = [str(c) for c in modele.classes_]       # meme ordre que les colonnes de predict_proba
    y_test = [str(v) for v in y_test]
    y_train = [str(v) for v in y_train]

    # ===========================
    # Prediction sur le test (et sur le train pour voir le surapprentissage)
    # ===========================
    y_pred = [str(v) for v in modele.predict(X_test)]
    y_pred_train = [str(v) for v in modele.predict(X_train)]

    # ===========================
    # Calcul des metriques (moyenne macro : chaque classe compte pareil)
    # ===========================
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    accuracy_train = accuracy_score(y_train, y_pred_train)

    # ===========================
    # Matrice de confusion : lignes = vraies classes, colonnes = classes predites
    # ===========================
    matrice = confusion_matrix(y_test, y_pred, labels=classes)

    # ===========================
    # Courbe ROC : 2 classes -> une seule courbe (la 2e classe = classe positive)
    #              plus de 2 classes -> une courbe par classe (cette classe contre toutes les autres)
    # ===========================
    probas = modele.predict_proba(X_test)
    a_tracer = [1] if len(classes) == 2 else range(len(classes))
    roc = []
    for k in a_tracer:
        vrai = [1 if v == classes[k] else 0 for v in y_test]
        if sum(vrai) == 0 or sum(vrai) == len(vrai):   # classe absente du test : pas de courbe possible
            continue
        fpr, tpr, _ = roc_curve(vrai, probas[:, k])
        roc.append({"classe": classes[k],
                    "fpr": [_arrondi(v) for v in fpr],
                    "tpr": [_arrondi(v) for v in tpr],
                    "auc": _arrondi(auc(fpr, tpr))})
    auc_moyenne = sum(c["auc"] for c in roc) / len(roc) if roc else None

    # courbe moyenne (macro) pour comparer les modeles entre eux dans la page Evaluation :
    # on moyenne les taux de vrais positifs de chaque classe sur les memes taux de faux positifs
    if len(roc) > 1:
        grille = np.linspace(0, 1, 101)
        tpr_moyen = np.mean([np.interp(grille, c["fpr"], c["tpr"]) for c in roc], axis=0)
        tpr_moyen[0] = 0.0
        roc_moyenne = {"classe": "moyenne (macro)", "fpr": [_arrondi(v) for v in grille],
                       "tpr": [_arrondi(v) for v in tpr_moyen], "auc": _arrondi(auc_moyenne)}
    else:
        roc_moyenne = roc[0] if roc else None

    print(f"Accuracy : {accuracy:.2f}, Precision : {precision:.2f}, Recall : {recall:.2f}, F1-Score : {f1:.2f}")

    return {
        "metriques": {
            "accuracy": _arrondi(accuracy),
            "precision": _arrondi(precision),
            "rappel": _arrondi(recall),
            "f1": _arrondi(f1),
            "auc": _arrondi(auc_moyenne) if auc_moyenne is not None else None,
            "accuracy_train": _arrondi(accuracy_train),
        },
        "classes": classes,
        "matrice": matrice.tolist(),
        "roc": roc,
        "roc_moyenne": roc_moyenne,
    }
