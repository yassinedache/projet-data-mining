
"""K plus proches voisins.

Responsable : Salim.
"""

import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score


NOM = "KNN"
DESCRIPTION = "Classe une ligne selon la classe majoritaire de ses k plus proches voisins."
RESPONSABLE = "Salim"

PARAMETRES = [
    {
        "nom": "n_neighbors",
        "label": "k (nombre de voisins)",
        "type": "entier",
        "min": 1,
        "max": 30,
        "pas": 1,
        "defaut": 5
    },
    {
        "nom": "metric",
        "label": "Distance",
        "type": "choix",
        "choix": ["euclidean", "manhattan"],
        "defaut": "euclidean"
    },
    {
        "nom": "weights",
        "label": "Poids des voisins",
        "type": "choix",
        "choix": ["uniform", "distance"],
        "defaut": "uniform"
    },
]


def entrainer(X_train, y_train, **params):
    """
    Entraîne le modèle KNN et renvoie le modèle entraîné.
    """

    k = params.get("n_neighbors", 5)
    metric = params.get("metric", "euclidean")
    weights = params.get("weights", "uniform")

    print("\n========== DIAGNOSTIC KNN ==========")
    print("Valeur de k :", k)
    print("Taille de X_train :", X_train.shape)
    print("Taille de y_train :", y_train.shape)
    print("====================================\n")

    if k < 1:
        raise ValueError("k doit être supérieur ou égal à 1.")

    if k > len(X_train):
        raise ValueError(
            f"Vous avez choisi k={k}, mais seulement "
            f"{len(X_train)} observations sont disponibles "
            "pour l'entraînement. Réduisez k ou augmentez "
            "la taille du jeu d'entraînement."
        )

    modele = KNeighborsClassifier(
        n_neighbors=k,
        metric=metric,
        weights=weights
    )

    modele.fit(X_train, y_train)

    return modele


def predire(modele, X_test):
    """Effectue les prédictions."""
    return modele.predict(X_test)


def predire_proba(modele, X_test):
    """Retourne les probabilités estimées pour chaque classe."""
    return modele.predict_proba(X_test)


def get_knn_neighbors(modele, X_test):
    """Retourne les distances et les indices des k voisins."""
    distances, indices = modele.kneighbors(X_test)
    return distances, indices

def details(modele, split, k_max=30, n_plis=5, graine=42):
    X_train = split["X_train"]
    y_train = split["y_train"]

    plus_petite_classe = int(y_train.value_counts().min())
    n_plis = min(n_plis, plus_petite_classe)
    if n_plis < 2:
        return None

    taille_pli_train = len(X_train) - int(np.ceil(len(X_train) / n_plis))
    valeurs_k = list(range(1, min(k_max, taille_pli_train) + 1))

    cv = StratifiedKFold(n_splits=n_plis, shuffle=True, random_state=graine)

    accuracies = []
    for k in valeurs_k:
        modele_temp = KNeighborsClassifier(n_neighbors=k, metric=modele.metric, weights=modele.weights)
        scores = cross_val_score(modele_temp, X_train, y_train, cv=cv, scoring="accuracy")
        accuracies.append(round(float(scores.mean()), 4))

    meilleur = valeurs_k[int(np.argmax(accuracies))]
    return {"type": "courbe", "titre": "...", "xlabel": "Nombre de voisins (k)",
            "x": valeurs_k, "y": accuracies, "k_conseille": meilleur}

'''
def details(modele, split):
    """Fonction optionnelle pour les détails du modèle."""
    return None


def details(modele, split):
    """
    Génère la courbe Accuracy en fonction de K.

    On suppose que split est un dictionnaire contenant :
    X_train, y_train, X_val, y_val.
    """

    X_train = split["X_train"]
    y_train = split["y_train"]
    X_val = split["X_val"]
    y_val = split["y_val"]

    valeurs_k = range(1, min(16, len(X_train) + 1))

    accuracies = []

    for k in valeurs_k:

        modele_temp = KNeighborsClassifier(
            n_neighbors=k,
            metric=modele.metric,
            weights=modele.weights
        )

        modele_temp.fit(X_train, y_train)

        predictions = modele_temp.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        accuracies.append(accuracy)

    return {
        "type": "courbe",
        "titre": "Performance du KNN selon le nombre de voisins",
        "xlabel": "Nombre de voisins (K)",
        "x": list(valeurs_k),
        "y": accuracies
    }
'''