"""Résultats d'EXEMPLE affichés tant que les vraies fonctions ne sont pas codées.

Ce ne sont pas de vrais résultats : ils servent seulement à voir le design des pages
Classification, Évaluation et Prédiction. L'interface les signale avec un bandeau jaune.
Quand toutes les fonctions seront codées, ce fichier ne sera plus utilisé.
"""

METRIQUES = {
    "knn": {"accuracy": 0.78, "precision": 0.77, "rappel": 0.76, "f1": 0.76, "auc": 0.84, "accuracy_train": 0.86},
    "nb": {"accuracy": 0.75, "precision": 0.74, "rappel": 0.75, "f1": 0.74, "auc": 0.82, "accuracy_train": 0.77},
    "c45": {"accuracy": 0.80, "precision": 0.79, "rappel": 0.78, "f1": 0.78, "auc": 0.81, "accuracy_train": 0.95},
    "cart": {"accuracy": 0.81, "precision": 0.80, "rappel": 0.80, "f1": 0.80, "auc": 0.83, "accuracy_train": 0.96},
}

ROC = {"fpr": [0, 0.05, 0.12, 0.25, 0.42, 0.65, 1], "tpr": [0, 0.38, 0.6, 0.77, 0.88, 0.95, 1]}


def _classes(classes):
    classes = list(classes)[:4]
    return classes if len(classes) >= 2 else ["Classe A", "Classe B"]


def resultat(modele, classes):
    classes = _classes(classes)
    n = len(classes)
    m = METRIQUES.get(modele, METRIQUES["knn"])
    matrice = [[38 if i == j else 6 for j in range(n)] for i in range(n)]
    courbes = classes[1:] if n == 2 else classes
    roc = [{"classe": c, "fpr": ROC["fpr"], "tpr": ROC["tpr"], "auc": m["auc"]} for c in courbes]
    if modele == "knn":
        details = {"type": "courbe", "titre": "Accuracy en fonction de k (validation croisée)", "xlabel": "k",
                   "x": list(range(1, 21)),
                   "y": [0.70, 0.72, 0.74, 0.75, 0.76, 0.77, 0.77, 0.78, 0.78, 0.78,
                         0.77, 0.77, 0.76, 0.76, 0.76, 0.75, 0.75, 0.74, 0.74, 0.74]}
    elif modele == "nb":
        details = {"type": "table", "titre": "Probabilités a priori des classes",
                   "colonnes": ["Classe", "P(classe)"], "lignes": [[c, round(1 / n, 2)] for c in classes]}
    else:
        details = {"type": "image", "titre": "Arbre de décision", "src": None}
    return {"metriques": dict(m), "classes": classes, "matrice": matrice, "roc": roc, "details": details}


def predictions(classes, n):
    classes = _classes(classes)
    reste = round(0.3 / (len(classes) - 1), 2)
    return [{"classe": classes[i % len(classes)],
             "probas": {c: 0.7 if c == classes[i % len(classes)] else reste for c in classes}} for i in range(n)]


def prediction(classes):
    classes = _classes(classes)
    probas = [0.72] + [round(0.28 / (len(classes) - 1), 2)] * (len(classes) - 1)
    return {"classe": classes[0], "probas": dict(zip(classes, probas))}
