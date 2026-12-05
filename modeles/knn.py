
"""K plus proches voisins.

Responsable : Salim.
"""

from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier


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

    if k < 1:
        raise ValueError("k doit être supérieur ou égal à 1.")

    if k > len(X_train):
        raise ValueError(
            "k ne peut pas dépasser le nombre d'observations d'entraînement."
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


def details(modele, split):
    """
    Génère la courbe Accuracy en fonction de K.

    split est le dictionnaire donné par l'appli : X_train, y_train, X_test, y_test.
    Pour choisir k sans regarder le test, on fait une validation croisée à 5 plis
    sur le TRAIN seulement (comme cross_val_score au TP2).
    """

    X_train = split["X_train"]
    y_train = split["y_train"]

    # avec 5 plis, chaque modele apprend sur 4/5 du train : k ne peut pas depasser ce nombre
    k_max = min(20, int(len(X_train) * 4 / 5))
    valeurs_k = range(1, k_max + 1)

    accuracies = []

    for k in valeurs_k:

        modele_temp = KNeighborsClassifier(
            n_neighbors=k,
            metric=modele.metric,
            weights=modele.weights
        )

        scores = cross_val_score(modele_temp, X_train, y_train, cv=5, scoring="accuracy")

        accuracies.append(round(float(scores.mean()), 4))

    meilleur_k = list(valeurs_k)[accuracies.index(max(accuracies))]

    return {
        "type": "courbe",
        "titre": f"Accuracy en fonction de k (validation croisée sur le train) · meilleur k = {meilleur_k}",
        "xlabel": "Nombre de voisins (K)",
        "x": list(valeurs_k),
        "y": accuracies
    }
